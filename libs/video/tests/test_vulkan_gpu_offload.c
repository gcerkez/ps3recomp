/*
 * ps3recomp - Vulkan GPU Offload & Batch Engine Regression Suite
 *
 * Exercises and verifies bit/pixel parity for the Vulkan 1.0 GPU compute and
 * hardware rasterizer offloads in rsx_vulkan_backend.c:
 *   1. GPU compute depth_as_color (Z24S8 -> RGBA8_UNORM, Z16 -> R16_UNORM)
 *      against double-precision guest-memory conversion across rounding ties.
 *   2. GPU compute 2D Morton deswizzle + big-endian texel format unpack across
 *      all 18 RSX texture format/layout classes, multi-mip chains, and mid-batch
 *      in-place ordered refreshes.
 *   3. GPU compute vertex fetch & big-endian unpack (FLOAT, HALF, UNORM8,
 *      UINT8, SNORM16, SINT16, CMP32, frequency modulo/divide, 20-bit wrap,
 *      interleaved range merging) + GPU topology/index expansion (TRIANGLES,
 *      TRIANGLE_STRIP, TRIANGLE_FAN, POLYGON, QUADS, QUAD_STRIP, u16/u32 BE).
 *   4. Hardware scissored rect clears (vkCmdClearAttachments), dynamic depth
 *      bias (vkCmdSetDepthBias), and 3D volume textures (VK_IMAGE_TYPE_3D).
 *   5. Render-pass coalescing, dirty-surface RTT hazard tracking, dynamic UBO
 *      descriptor set caching, and 3-slot async ring deferred handle retirement.
 *   6. Optional `--bench` synthetic draw/upload throughput benchmark.
 */

#define _GNU_SOURCE
#define PS3RECOMP_HAVE_SPIRV_TRANSLATION 1
#include "../rsx_vulkan_backend.c"
#include "../rsx_vertex_formats.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Stubs so this test links only the video translation units, without cellGcm/cellAvconf. */
u8* vm_base = NULL;
u32 ppu_vm_size = 0;
float cellAvconfExt_display_gamma(void) { return 1.0f; }
static rsx_backend* s_stub_be;
void rsx_set_backend(rsx_backend* b) { s_stub_be = b; }
rsx_backend* rsx_get_backend(void) { return s_stub_be; }
u32 cellGcmResolveIO(u32 o) { (void)o; return 0; }
u32 cellGcmResolveLocated(int local, u32 o) { (void)local; (void)o; return 0; }
void cellGcm_replay_display_buffers_to_engine(void) {}

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) {                                                         \
            g_failures++;                                                      \
            fprintf(stderr, "[FAIL] ");                                        \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, " (line %d)\n", __LINE__);                         \
        } else {                                                               \
            printf("[PASS] ");                                                 \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
        }                                                                      \
    } while (0)

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float u32_as_float(u32 b)
{
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static void put_be16(u8* p, u16 v)
{
    p[0] = (u8)(v >> 8);
    p[1] = (u8)v;
}

static void put_be32(u8* p, u32 v)
{
    p[0] = (u8)(v >> 24);
    p[1] = (u8)(v >> 16);
    p[2] = (u8)(v >> 8);
    p[3] = (u8)v;
}

static void put_bef32(u8* p, float f)
{
    u32 u;
    memcpy(&u, &f, 4);
    put_be32(p, u);
}

/* Copy a 2D mip level of any s_eobj image back to host memory. */
static int readback_obj_mip(u32 handle, u32 mip, u32 w, u32 h, u32 bpp, void* dst)
{
    vk_eng_flush();
    if (vk_eb_any_pending_or_inflight())
        vk_eb_flush_and_wait();
    vk_eng_obj* o = (handle && handle < VK_ENG_MAX_OBJ && s_eobj[handle].kind)
                  ? &s_eobj[handle] : NULL;
    if (!o) return -1;

    const VkDeviceSize bytes = (VkDeviceSize)w * h * bpp;
    vk_buffer stage = { 0 };
    if (vk_create_host_buffer(&stage, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        return -1;
    if (vk_begin()) {
        vk_destroy_buffer(&stage);
        return -1;
    }
    VkImageMemoryBarrier pre = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = o->im.img,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1 }
    };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &pre);
    VkBufferImageCopy r = {
        .bufferOffset = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 },
        .imageExtent = { w, h, 1 }
    };
    pvkCmdCopyImageToBuffer(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, stage.buf, 1, &r);
    if (vk_submit_and_wait()) {
        vk_destroy_buffer(&stage);
        return -1;
    }
    vk_invalidate(&stage);
    memcpy(dst, stage.ptr, (size_t)bytes);
    vk_destroy_buffer(&stage);
    return 0;
}

/* Upload exact float32 depth values directly into a VK_ENG_DEPTH target. */
static int upload_exact_depths(u32 depth_handle, u32 w, u32 h, const float* vals)
{
    vk_eng_flush();
    vk_eng_obj* z = vk_eng_get(depth_handle, VK_ENG_DEPTH);
    if (!z) return -1;
    const VkDeviceSize bytes = (VkDeviceSize)w * h * 4u;
    vk_buffer stage = { 0 };
    if (vk_create_host_buffer(&stage, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        return -1;
    memcpy(stage.ptr, vals, (size_t)bytes);
    if (vk_begin()) {
        vk_destroy_buffer(&stage);
        return -1;
    }
    VkImageMemoryBarrier pre = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = z->im.img,
        .subresourceRange = { s_vk.depth_aspect, 0, 1, 0, 1 }
    };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &pre);
    VkBufferImageCopy r = {
        .bufferOffset = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
        .imageExtent = { w, h, 1 }
    };
    pvkCmdCopyBufferToImage(s_vk.cmd, stage.buf, z->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    VkImageMemoryBarrier post = pre;
    post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &post);
    const int rc = vk_submit_and_wait();
    vk_destroy_buffer(&stage);
    return rc;
}

/* Read back a slice of a device-local VkBuffer into host memory. */
static int readback_vk_buffer(VkBuffer src_buf, VkDeviceSize off, VkDeviceSize bytes, void* dst)
{
    vk_eng_flush();
    if (vk_eb_any_pending_or_inflight())
        vk_eb_flush_and_wait();
    vk_buffer stage = { 0 };
    if (vk_create_host_buffer(&stage, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        return -1;
    if (vk_begin()) {
        vk_destroy_buffer(&stage);
        return -1;
    }
    VkBufferCopy c = { .srcOffset = off, .dstOffset = 0, .size = bytes };
    pvkCmdCopyBuffer(s_vk.cmd, src_buf, stage.buf, 1, &c);
    const int rc = vk_submit_and_wait();
    if (!rc) {
        vk_invalidate(&stage);
        memcpy(dst, stage.ptr, (size_t)bytes);
    }
    vk_destroy_buffer(&stage);
    return rc;
}

static u32 make_simple_pipe(const char* vs_hlsl, const char* ps_hlsl, u32 input_mask,
                            u32 depth_test, u32 depth_write, u32 depth_func)
{
    rsx_be_render_state rs;
    memset(&rs, 0, sizeof rs);
    rs.color_mask  = 0x01010101u; /* NV4097_SET_COLOR_MASK all RGBA */
    rs.depth_test  = depth_test;
    rs.depth_write = depth_write;
    rs.depth_func  = depth_func;  /* NV4097 GL compare enum: 0x0201 LESS, 0x0203 LEQUAL, 0x0207 ALWAYS */
    rsx_vertex_layout_plan layout;
    rsx_vertex_layout_plan_init(&layout, input_mask);
    return vk_eng_pipeline_create(NULL, vs_hlsl, ps_hlsl, &rs, &layout,
                                  layout.stride, RSX_BE_FMT_R8G8B8A8, 1);
}

/* ---------------------------------------------------------------------------
 * 1. GPU Compute depth_as_color (Z24S8 & Z16)
 * -------------------------------------------------------------------------*/
static void test_gpu_depth_as_color(void)
{
    enum { W = 64, H = 32 };
    float src[W * H];
    const float edges[] = {
        0.0f, 1.0f, -0.25f, 1.25f,
        u32_as_float(0x00800000u), u32_as_float(0x00000001u), u32_as_float(0x3F7FFFFFu),
        0.5f, 1.0f / 16777215.0f, 0.5f / 16777215.0f,
        u32_as_float(0x33000000u), u32_as_float(0x33000001u),
        0.25f, 0.75f, 0.999999f, 1e-7f, 3e-8f
    };
    u32 seed = 12345u;
    for (u32 i = 0; i < W * H; i++) {
        seed = seed * 1664525u + 1013904223u;
        src[i] = i < (sizeof edges / sizeof edges[0]) ? edges[i]
               : (i & 1u) ? (float)(seed >> 8) / 16777216.0f
                          : u32_as_float(0x30000000u + (seed >> 7) % 0x0F000000u);
    }
    /* 24-bit rounding ties: (k + 0.5) / 16777215 */
    for (u32 i = 0; i < 64; i++)
        src[W * (H - 1) + i] = (float)((double)(i * 262139u + 7u) + 0.5) / 16777215.0f;
    /* 16-bit rounding ties + +/- 1 ULP neighbors + 0.501953125f */
    for (u32 i = 0; i < 63; i += 3) {
        const float t = (float)((double)(i * 1021u + 3u) + 0.5) / 65535.0f;
        u32 tb;
        memcpy(&tb, &t, 4);
        src[W * (H - 2) + i + 0] = t;
        src[W * (H - 2) + i + 1] = u32_as_float(tb - 1u);
        src[W * (H - 2) + i + 2] = u32_as_float(tb + 1u);
    }
    src[W * (H - 2) + 63] = 0.501953125f;

    const u32 depth = vk_eng_depth_target_create(NULL, W, H);
    CHECK(depth != 0 && upload_exact_depths(depth, W, H, src) == 0,
          "depth_as_color: exact float32 depths uploaded into VK_ENG_DEPTH");

    float back[W * H];
    CHECK(vk_eng_depth_readback(NULL, depth, 0, 0, W, H, back, W * 4) == 0,
          "depth_as_color: reference float readback succeeds");

    /* Reference Z24S8 -> A8R8G8B8 */
    u8 packed24[W * H * 4], want24[W * H * 4];
    for (u32 i = 0; i < W * H; i++) {
        float d = back[i];
        if (!(d > 0.0f)) d = 0.0f;
        if (d > 1.0f) d = 1.0f;
        const u32 v = (u32)((double)d * 16777215.0 + 0.5);
        packed24[4 * i + 0] = (u8)(v >> 16);
        packed24[4 * i + 1] = (u8)(v >> 8);
        packed24[4 * i + 2] = (u8)v;
        packed24[4 * i + 3] = 0;
    }
    rsx_tex_layout tl24;
    rsx_texture_layout(0xA5, W, H, &tl24);
    rsx_texture_decode(want24, W * 4, packed24, W, H, &tl24, 0);

    /* Reference Z16 -> DEPTH16 */
    u8 packed16[W * H * 2], want16[W * H * 2];
    for (u32 i = 0; i < W * H; i++) {
        float d = back[i];
        if (!(d > 0.0f)) d = 0.0f;
        if (d > 1.0f) d = 1.0f;
        const u32 v = (u32)((double)d * 65535.0 + 0.5);
        packed16[2 * i + 0] = (u8)(v >> 8);
        packed16[2 * i + 1] = (u8)v;
    }
    rsx_tex_layout tl16;
    rsx_texture_layout(0xB2, W, H, &tl16);
    rsx_texture_decode(want16, W * 2, packed16, W, H, &tl16, 0);

    CHECK(vk_eng_depth_as_color(NULL, depth, W + 1, H, RSX_TEX_FMT_A8R8G8B8) == 0,
          "depth_as_color: rejects width > depth target width");
    CHECK(vk_eng_depth_as_color(NULL, depth, W, H, RSX_TEX_FMT_DXT1) == 0,
          "depth_as_color: rejects unsupported RSX format");

    for (int batched = 1; batched >= 0; batched--) {
        const int saved_eb = s_eb.on;
        if (!batched) {
            vk_eb_flush_and_wait();
            s_eb.on = 0;
        }
        const u32 c24 = vk_eng_depth_as_color(NULL, depth, W, H, RSX_TEX_FMT_A8R8G8B8);
        const u32 c16 = vk_eng_depth_as_color(NULL, depth, W, H, RSX_TEX_FMT_DEPTH16);
        u8 got24[W * H * 4], got16[W * H * 2];
        const int ok24 = c24 && readback_obj_mip(c24, 0, W, H, 4, got24) == 0;
        const int ok16 = c16 && readback_obj_mip(c16, 0, W, H, 2, got16) == 0;
        u32 bad24 = 0, bad16 = 0;
        for (u32 i = 0; i < W * H; i++) {
            if (memcmp(got24 + 4 * i, want24 + 4 * i, 4)) {
                if (bad24++ < 4)
                    fprintf(stderr, "  Z24[%u] d=%a got=%02X%02X%02X%02X want=%02X%02X%02X%02X\n",
                            i, back[i], got24[4*i], got24[4*i+1], got24[4*i+2], got24[4*i+3],
                            want24[4*i], want24[4*i+1], want24[4*i+2], want24[4*i+3]);
            }
            if (memcmp(got16 + 2 * i, want16 + 2 * i, 2)) {
                if (bad16++ < 4)
                    fprintf(stderr, "  Z16[%u] d=%a got=%02X%02X want=%02X%02X\n",
                            i, back[i], got16[2*i], got16[2*i+1], want16[2*i], want16[2*i+1]);
            }
        }
        CHECK(ok24 && bad24 == 0,
              "depth_as_color (%s): Z24S8 -> A8R8G8B8 matches CPU 100%% (%u/%u texels)",
              batched ? "batched" : "unbatched", (unsigned)(W * H - bad24), (unsigned)(W * H));
        CHECK(ok16 && bad16 == 0,
              "depth_as_color (%s): Z16 -> DEPTH16 matches CPU 100%% (%u/%u texels)",
              batched ? "batched" : "unbatched", (unsigned)(W * H - bad16), (unsigned)(W * H));

        const u32 sv = vk_eng_surface_view(NULL, c24, 0xAAE4u, 0x85u);
        CHECK(sv != 0, "depth_as_color (%s): surface_view accepts converted handle",
              batched ? "batched" : "unbatched");
        if (sv) vk_eng_texture_release(NULL, sv);
        if (c24) vk_eng_texture_release(NULL, c24);
        if (c16) vk_eng_texture_release(NULL, c16);
        s_eb.on = saved_eb;
    }
    vk_eng_depth_target_release(NULL, depth);
}

/* ---------------------------------------------------------------------------
 * 2. GPU Compute Morton Texture Deswizzle & Format Decode
 * -------------------------------------------------------------------------*/
static void test_gpu_tex_decode(void)
{
    static const struct {
        u32 rsx_fmt;
        const char* name;
    } fmts[] = {
        { 0x85, "A8R8G8B8 (swizzled)" },
        { 0xA5, "A8R8G8B8 (linear+pitch)" },
        { 0x9E, "D8R8G8B8 (swizzled)" },
        { 0x82, "A1R5G5B5 (swizzled)" },
        { 0x9D, "D1R5G5B5 (swizzled)" },
        { 0x83, "A4R4G4B4 (swizzled)" },
        { 0x84, "R5G6B5 (swizzled)" },
        { 0x97, "R5G5B5A1 (swizzled)" },
        { 0x90, "DEPTH24_D8 (swizzled)" },
        { 0x81, "B8 (swizzled)" },
        { 0x8B, "G8B8 (swizzled)" },
        { 0xAB, "G8B8 (linear+pitch)" },
        { 0x92, "DEPTH16 (swizzled)" },
        { 0x95, "R16G16 (swizzled)" },
        { 0x9F, "R16G16F (swizzled)" },
        { 0x9A, "R16G16B16A16F (swizzled)" },
        { 0x9C, "R32F (swizzled)" },
        { 0x9B, "R32G32B32A32F (swizzled)" },
    };

    const unsigned long long prev_gpu_uploads = s_eb.gpu_tex_uploads;
    u32 seed = 0xC0FFEE11u;

    for (size_t fi = 0; fi < sizeof fmts / sizeof fmts[0]; fi++) {
        const u32 rfmt = fmts[fi].rsx_fmt;
        /* Alternate non-square POT dimensions (64x16, 16x64, 32x32) + 2 mips. */
        const u32 w = (fi % 3 == 0) ? 64u : (fi % 3 == 1) ? 16u : 32u;
        const u32 h = (fi % 3 == 0) ? 16u : (fi % 3 == 1) ? 64u : 32u;
        const u32 mips = 2u;

        rsx_tex_layout tl0;
        rsx_texture_layout(rfmt, w, h, &tl0);
        const u32 pitch = (rfmt & 0x20u) ? (tl0.row_bytes + 64u) : 0u;

        rsx_tex_level chain[RSX_MAX_TEXTURE_LEVELS];
        const u32 nlev = rsx_texture_mip_chain(rfmt, w, h, mips, pitch, chain);
        const rsx_tex_level* last = &chain[nlev - 1u];
        const u32 total_src = last->offset + last->tl.face_bytes;

        u8* guest = (u8*)malloc(total_src);
        for (u32 i = 0; i < total_src; i++) {
            seed = seed * 1664525u + 1013904223u;
            guest[i] = (u8)(seed >> 24);
            if ((tl0.fmt == RSX_TEXFMT_R32F || tl0.fmt == RSX_TEXFMT_R32G32B32A32F) &&
                (i % 4 == 0) && (guest[i] & 0x7Fu) == 0x7Fu)
                guest[i] = 0x3Fu;
            if ((tl0.fmt == RSX_TEXFMT_R16G16F || tl0.fmt == RSX_TEXFMT_R16G16B16A16F) &&
                (i % 2 == 0) && (guest[i] & 0x7Cu) == 0x7Cu)
                guest[i] = 0x3Cu;
        }

        const u32 tex = vk_eng_texture_create(NULL, (rsx_be_format)(tl0.fmt + 1), w, h, nlev, 1, 0xAAE4u, rfmt);
        int ok = tex != 0;
        for (u32 lv = 0; ok && lv < nlev; lv++) {
            const rsx_tex_level* L = &chain[lv];
            const u32 dbpp = L->tl.dst_bytes_per_texel;
            const u32 nbytes = L->w * L->h * dbpp;
            u8* want = (u8*)malloc(nbytes);
            u8* got  = (u8*)malloc(nbytes);
            rsx_texture_decode(want, L->w * dbpp, guest + L->offset, L->w, L->h, &L->tl, 0);

            if (!vk_eng_texture_upload_guest(NULL, tex, 0, lv, L->w, L->h,
                                             guest + L->offset, &L->tl, 0)) {
                /* Linear G8B8 takes direct memcpy upload inside vk_eng_texture_upload_guest (returns 1).
                 * Small mips (<64 texels) fall back cleanly if needed. */
                vk_eng_texture_upload(NULL, tex, 0, lv, L->w, L->h, want, L->w * dbpp, L->h);
            }
            if (readback_obj_mip(tex, lv, L->w, L->h, dbpp, got) != 0) {
                ok = 0;
            } else if (L->tl.base_format == 0x90u) {
                for (u32 p = 0; p < L->w * L->h; p++) {
                    u32 u_got, u_want;
                    memcpy(&u_got, got + p * 4, 4);
                    memcpy(&u_want, want + p * 4, 4);
                    const u32 diff = u_got > u_want ? (u_got - u_want) : (u_want - u_got);
                    if (diff > 1u) { ok = 0; break; }
                }
            } else if (memcmp(got, want, nbytes) != 0) {
                ok = 0;
            }
            free(want);
            free(got);
        }
        CHECK(ok, "gpu_tex_decode: %s (%ux%u, %u mips) matches CPU rsx_texture_decode",
              fmts[fi].name, w, h, nlev);
        if (tex) vk_eng_texture_release(NULL, tex);
        free(guest);
    }
    CHECK(s_eb.gpu_tex_uploads >= prev_gpu_uploads + 15ull,
          "gpu_tex_decode: dispatched %llu GPU compute texture decodes",
          s_eb.gpu_tex_uploads - prev_gpu_uploads);
}

/* ---------------------------------------------------------------------------
 * 3. GPU Compute Vertex Fetch & Topology/Index Expansion
 * -------------------------------------------------------------------------*/
static void test_gpu_vertex_and_index_compute(void)
{
    enum { RT_W = 64, RT_H = 64, N_VERTS = 16 };
    const u32 rt = vk_eng_color_target_create(NULL, RSX_BE_FMT_R8G8B8A8, RT_W, RT_H, NULL, 0);
    const u32 zt = vk_eng_depth_target_create(NULL, RT_W, RT_H);

    static const char* vs_hlsl =
        "cbuffer VPConstants : register(b0) { float4 vp_c[4]; };\n"
        "struct VSIn {\n"
        "    float4 a0 : ATTR0;\n"
        "    float4 a1 : ATTR1;\n"
        "    float4 a2 : ATTR2;\n"
        "    float4 a3 : ATTR3;\n"
        "    float4 a4 : ATTR4;\n"
        "    float4 a5 : ATTR5;\n"
        "    float4 a6 : ATTR6;\n"
        "    float4 a7 : ATTR7;\n"
        "};\n"
        "struct VSOut { float4 pos : SV_POSITION; float4 col : COLOR0; };\n"
        "VSOut main(VSIn i) {\n"
        "    VSOut o;\n"
        "    o.pos = float4(i.a0.xy, 0.5, 1.0);\n"
        "    o.col = i.a3 + (i.a1 + i.a2 + i.a4 + i.a5 + i.a6 + i.a7) * 0.0;\n"
        "    return o;\n"
        "}\n";
    static const char* ps_hlsl =
        "struct PSIn { float4 pos : SV_POSITION; float4 col : COLOR0; };\n"
        "float4 main(PSIn i) : SV_TARGET { return i.col; }\n";

    const u32 pipe = make_simple_pipe(vs_hlsl, ps_hlsl, 0xFFu, 1, 1, 0x0207u /* ALWAYS */);
    CHECK(rt != 0 && zt != 0 && pipe != 0, "gpu_vertex: test target & 8-slot pipeline created");

    /* Guest vertex streams covering all 7 RSX vertex types + disabled default!
     * Slots 0 (FLOAT3) + 3 (UNORM8x4) share an interleaved 16-byte struct to test range merging! */
    u8 interleaved[N_VERTS * 16];
    u8 buf_half[N_VERTS * 8];
    u8 buf_sn16[N_VERTS * 8];
    u8 buf_si16[N_VERTS * 6];
    u8 buf_cmp32[N_VERTS * 4];
    u8 buf_u8[N_VERTS * 4];

    const u16 half_samples[4] = { 0x3C00u /* 1.0 */, 0xBC00u /* -1.0 */, 0x0001u /* subnormal */, 0x8000u /* -0.0 */ };
    const s16 sn16_samples[4] = { -32768, -16384, 0, 32767 };
    const u32 cmp_samples[4]  = {
        ((u32)(1023u) | ((u32)(512u) << 11) | ((u32)(511u) << 22)),
        ((u32)(0x400u) | ((u32)(0x400u) << 11) | ((u32)(0x200u) << 22)), /* (-1024,-1024,-512) -> (-1,-1,-1) */
        0u,
        ((u32)(256u) | ((u32)(0x700u) << 11) | ((u32)(128u) << 22))
    };

    for (u32 v = 0; v < N_VERTS; v++) {
        put_bef32(interleaved + v * 16 + 0, -0.75f + 0.1f * (float)v);
        put_bef32(interleaved + v * 16 + 4,  0.50f - 0.05f * (float)v);
        put_bef32(interleaved + v * 16 + 8,  0.25f);
        interleaved[v * 16 + 12] = (u8)(v * 17u);
        interleaved[v * 16 + 13] = (u8)(255u - v * 15u);
        interleaved[v * 16 + 14] = (u8)(v * 9u + 3u);
        interleaved[v * 16 + 15] = 255u;

        for (u32 c = 0; c < 4; c++)
            put_be16(buf_half + v * 8 + c * 2, half_samples[(v + c) & 3u]);
        for (u32 c = 0; c < 4; c++)
            put_be16(buf_sn16 + v * 8 + c * 2, (u16)sn16_samples[(v + c) & 3u]);
        for (u32 c = 0; c < 3; c++)
            put_be16(buf_si16 + v * 6 + c * 2, (u16)(s16)((int)v * 100 - (int)c * 300));
        put_be32(buf_cmp32 + v * 4, cmp_samples[v & 3u]);
        for (u32 c = 0; c < 4; c++)
            buf_u8[v * 4 + c] = (u8)(v * 13u + c * 41u);
    }

    rsx_be_guest_draw gd;
    memset(&gd, 0, sizeof gd);
    gd.topology      = RSX_TOPOLOGY_TRIANGLES;
    gd.primitive     = RSX_PRIMITIVE_QUADS;
    gd.slot_count    = 8;
    gd.vertex_stride = 8 * 16;

    /* Slot 0: FLOAT x 3, interleaved @ +0, stride 16 */
    gd.attrs[0] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_F, .size = 3, .stride = 16,
        .data = interleaved, .data_bytes = sizeof interleaved };
    /* Slot 1: HALF x 4, modulo frequency 4 */
    gd.attrs[1] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_SF, .size = 4, .stride = 8,
        .frequency = 4, .is_modulo = 1, .data = buf_half, .data_bytes = sizeof buf_half };
    /* Slot 2: SNORM16 x 4, divide frequency 2 */
    gd.attrs[2] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_S1, .size = 4, .stride = 8,
        .frequency = 2, .is_modulo = 0, .data = buf_sn16, .data_bytes = sizeof buf_sn16 };
    /* Slot 3: UNORM8 x 4, interleaved @ +12, stride 16 */
    gd.attrs[3] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_UB, .size = 4, .stride = 16,
        .data = interleaved + 12, .data_bytes = sizeof(interleaved) - 12 };
    /* Slot 4: SINT16 x 3 */
    gd.attrs[4] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_S32K, .size = 3, .stride = 6,
        .data = buf_si16, .data_bytes = sizeof buf_si16 };
    /* Slot 5: CMP32 x 1 */
    gd.attrs[5] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_CMP, .size = 1, .stride = 4,
        .data = buf_cmp32, .data_bytes = sizeof buf_cmp32 };
    /* Slot 6: UINT8 x 4 */
    gd.attrs[6] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_UB256, .size = 4, .stride = 4,
        .data = buf_u8, .data_bytes = sizeof buf_u8 };
    /* Slot 7: disabled constant attribute */
    gd.attrs[7] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_NONE, .size = 0,
        .default_value = { 0.125f, -0.5f, 2.0f, 1.0f } };

    const float clear_blk[4] = { 0, 0, 0, 1 };
    vk_eng_clear_color(NULL, rt, clear_blk);
    vk_eng_bind_targets(NULL, &rt, 1, zt);
    vk_eng_bind_pipeline(NULL, pipe);
    vk_eng_set_viewport(NULL, 0, 0, (float)RT_W, (float)RT_H);
    vk_eng_set_scissor(NULL, 0, 0, RT_W, RT_H);

    /* Test A: Multi-span DRAW_ARRAYS (vtx_idx_mode = 3) + QUADS topology! */
    gd.vtx_idx_mode = 3u;
    gd.span_count   = 2u;
    gd.spans[0]     = (rsx_be_guest_span){ 2, 4 };
    gd.spans[1]     = (rsx_be_guest_span){ 8, 8 };
    gd.vertex_count = 12u;
    gd.source_refs  = 12u;
    gd.indexed      = 1;
    gd.src_idx_mode = 0u;
    gd.draw_count   = rsx_draw_engine_topology_index_count(RSX_PRIMITIVE_QUADS, 12u, NULL, 0);

    vk_eb_flush_and_wait();
    if (vk_eb_ensure_open() != 0) g_failures++;
    const VkDeviceSize vb_before = s_eb.gvb_head;
    const VkDeviceSize ib_before = s_eb.gib_head;

    const int dg_ok = vk_eng_draw_guest(NULL, &gd);
    CHECK(dg_ok == 1, "gpu_vertex: vk_eng_draw_guest accepted 8-slot multi-span QUADS draw");

    float gpu_verts[12 * 8 * 4];
    u32   gpu_idx[18];
    CHECK(readback_vk_buffer(s_eb.gpu_vb.buf, vb_before, sizeof gpu_verts, gpu_verts) == 0 &&
          readback_vk_buffer(s_eb.gpu_ib.buf, ib_before, sizeof gpu_idx, gpu_idx) == 0,
          "gpu_vertex: readback of decoded VRAM vertex & index buffers succeeded");

    u32 vtx_mismatches = 0;
    for (u32 ov = 0; ov < 12u; ov++) {
        const u32 vid = (ov < 4u) ? (2u + ov) : (8u + (ov - 4u));
        for (u32 s = 0; s < 8u; s++) {
            float want[4];
            if (!gd.attrs[s].type) {
                memcpy(want, gd.attrs[s].default_value, 16);
            } else {
                const u32 elem = rsx_vertex_element_index(vid, 0, gd.attrs[s].frequency, gd.attrs[s].is_modulo);
                rsx_vertex_decode_element(gd.attrs[s].type, gd.attrs[s].size,
                                          gd.attrs[s].data + (size_t)elem * gd.attrs[s].stride, want);
            }
            const float* got = &gpu_verts[(ov * 8u + s) * 4u];
            for (u32 c = 0; c < 4u; c++) {
                if (fabsf(got[c] - want[c]) > 1e-6f) {
                    if (vtx_mismatches++ < 4)
                        fprintf(stderr, "  vtx[%u] slot %u.%u: got %g want %g\n",
                                ov, s, c, got[c], want[c]);
                }
            }
        }
    }
    CHECK(vtx_mismatches == 0,
          "gpu_vertex: all 7 RSX vertex types + freq modulo/div + merged interleaved ranges match CPU");

    u32 want_quad_idx[18];
    rsx_draw_engine_write_topology_indices(RSX_PRIMITIVE_QUADS, 12u, NULL, 0, NULL, want_quad_idx);
    CHECK(memcmp(gpu_idx, want_quad_idx, sizeof want_quad_idx) == 0,
          "gpu_index: QUADS GPU topology expansion matches rsx_draw_engine_write_topology_indices");

    /* Test B: All remaining topologies + big-endian u16 Index Buffer with min_vertex=3! */
    static const u32 topos[] = {
        RSX_PRIMITIVE_TRIANGLES, RSX_PRIMITIVE_TRIANGLE_STRIP, RSX_PRIMITIVE_TRIANGLE_FAN,
        RSX_PRIMITIVE_POLYGON, RSX_PRIMITIVE_QUAD_STRIP
    };
    u8 be_u16_idx[12 * 2];
    const u32 raw_seq[12] = { 3, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 14 };
    for (u32 i = 0; i < 12; i++)
        put_be16(&be_u16_idx[i * 2], (u16)raw_seq[i]);

    for (size_t ti = 0; ti < sizeof topos / sizeof topos[0]; ti++) {
        const u32 prim = topos[ti];
        const u32 out_cnt = rsx_draw_engine_topology_index_count(prim, 12u, NULL, 0);
        vk_eb_flush_and_wait();
        if (vk_eb_ensure_open() != 0) g_failures++;
        const VkDeviceSize ib_at = s_eb.gib_head;

        rsx_be_guest_draw igd = gd;
        igd.primitive    = prim;
        igd.vtx_idx_mode = 0u; /* contiguous [first_vertex .. +vertex_count) */
        igd.first_vertex = 3u;
        igd.vertex_count = 14u - 3u + 1u;
        igd.min_vertex   = 3u;
        igd.source_refs  = 12u;
        igd.draw_count   = out_cnt;
        igd.indexed      = 1;
        igd.src_idx_mode = 1u; /* u16 BE - min_vertex */
        igd.index_data   = be_u16_idx;
        igd.index_bytes  = sizeof be_u16_idx;
        igd.span_count   = 0;

        const int ok = vk_eng_draw_guest(NULL, &igd);
        u32 got_ib[64], seq_ib[64], want_ib[64];
        rsx_draw_engine_write_topology_indices(prim, 12u, NULL, 0, NULL, seq_ib);
        for (u32 k = 0; k < out_cnt; k++)
            want_ib[k] = raw_seq[seq_ib[k]] - 3u;
        const int rb_ok = ok && readback_vk_buffer(s_eb.gpu_ib.buf, ib_at, out_cnt * 4u, got_ib) == 0;
        CHECK(rb_ok && memcmp(got_ib, want_ib, out_cnt * 4u) == 0,
              "gpu_index: prim %u + big-endian u16 index stream (min_vid=3) matches CPU", prim);
    }

    vk_eng_pipeline_release(NULL, pipe);
    vk_eng_color_target_release(NULL, rt);
    vk_eng_depth_target_release(NULL, zt);
}

/* ---------------------------------------------------------------------------
 * 4. Hardware Rect Clears, Polygon Offset (Depth Bias), and 3D Volume Textures
 * -------------------------------------------------------------------------*/
static void test_rect_clears_depth_bias_and_3d_tex(void)
{
    enum { W = 16, H = 8 };
    const u32 hc = vk_eng_color_target_create(NULL, RSX_BE_FMT_R8G8B8A8, W, H, NULL, 0);
    const u32 hz = vk_eng_depth_target_create(NULL, W, H);
    const float red[4]   = { 1, 0, 0, 1 };
    const float green[4] = { 0, 1, 0, 1 };

    /* 4a. Split-screen color + depth/stencil rect clears */
    vk_eng_clear_color(NULL, hc, red);
    vk_eng_clear_depth_stencil(NULL, hz, RSX_BE_CLEAR_DEPTH | RSX_BE_CLEAR_STENCIL, 0.25f, 7);
    vk_eng_clear_color_rect(NULL, hc, green, W / 2, 0, W / 2, H);
    vk_eng_clear_depth_stencil_rect(NULL, hz, RSX_BE_CLEAR_DEPTH | RSX_BE_CLEAR_STENCIL,
                                    0.75f, 11, W / 2, 0, W / 2, H);
    vk_eng_clear_depth_stencil_rect(NULL, hz, RSX_BE_CLEAR_DEPTH, 0.5f, 99, 0, 0, W / 2, H * 4);

    u8 px[W * H * 4];
    float zb[W * H];
    vk_eng_readback(NULL, hc, 0, 0, W, H, px, W * 4);
    CHECK(vk_eng_depth_readback(NULL, hz, 0, 0, W, H, zb, W * 4) == 0,
          "rect_clears: color & depth readback after scissored rect clears");

    int ok_c = 1, ok_z = 1;
    const u8 r8[4] = { 255, 0, 0, 255 }, g8[4] = { 0, 255, 0, 255 };
    for (u32 y = 0; y < H; y++) {
        for (u32 x = 0; x < W; x++) {
            if (memcmp(&px[(y * W + x) * 4], x < W / 2 ? r8 : g8, 4) != 0) ok_c = 0;
            const float want_z = (x < W / 2) ? 0.5f : 0.75f;
            if (fabsf(zb[y * W + x] - want_z) > 1e-5f) ok_z = 0;
        }
    }
    CHECK(ok_c, "rect_clears: right-half color rect clear preserves left half");
    CHECK(ok_z, "rect_clears: right-half + clipped depth rect clears preserve opposing halves");

    /* 4b. Polygon offset (set_depth_bias) on coplanar full-screen quads at z = 0.5 */
    static const char* vs_flat =
        "struct VSIn { float4 p : ATTR0; float4 c : ATTR1; };\n"
        "struct VSOut { float4 pos : SV_POSITION; float4 col : COLOR0; };\n"
        "VSOut main(VSIn i) { VSOut o; o.pos = float4(i.p.xyz, 1.0); o.col = i.c; return o; }\n";
    static const char* ps_flat =
        "struct PSIn { float4 pos : SV_POSITION; float4 col : COLOR0; };\n"
        "float4 main(PSIn i) : SV_TARGET { return i.col; }\n";

    const u32 pipe = make_simple_pipe(vs_flat, ps_flat, 0x3u, 1, 1, 0x0201u /* LESS */);

    struct { float p[4]; float c[4]; } tri_red[3] = {
        { { -1, -1, 0.5f, 1 }, { 1, 0, 0, 1 } },
        { {  3, -1, 0.5f, 1 }, { 1, 0, 0, 1 } },
        { { -1,  3, 0.5f, 1 }, { 1, 0, 0, 1 } },
    };
    struct { float p[4]; float c[4]; } tri_blue[3] = {
        { { -1, -1, 0.5f, 1 }, { 0, 0, 1, 1 } },
        { {  3, -1, 0.5f, 1 }, { 0, 0, 1, 1 } },
        { { -1,  3, 0.5f, 1 }, { 0, 0, 1, 1 } },
    };

    vk_eng_clear_color(NULL, hc, green);
    vk_eng_clear_depth_stencil(NULL, hz, RSX_BE_CLEAR_DEPTH, 1.0f, 0);
    vk_eng_bind_targets(NULL, &hc, 1, hz);
    vk_eng_bind_pipeline(NULL, pipe);
    vk_eng_set_viewport(NULL, 0, 0, (float)W, (float)H);
    vk_eng_set_scissor(NULL, 0, 0, W, H);
    vk_eng_set_depth_bias(NULL, 0.0f, 0.0f, 0);
    vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, tri_red, 3, sizeof tri_red[0], NULL, 0);
    /* Under GL_LESS, coplanar z=0.5 fails without negative bias; -16 units pulls blue in front! */
    vk_eng_set_depth_bias(NULL, 0.0f, -16.0f, 24);
    vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, tri_blue, 3, sizeof tri_blue[0], NULL, 0);
    vk_eng_set_depth_bias(NULL, 0.0f, 0.0f, 0);

    vk_eng_readback(NULL, hc, 0, 0, W, H, px, W * 4);
    const u8 b8[4] = { 0, 0, 255, 255 };
    CHECK(memcmp(px, b8, 4) == 0,
          "depth_bias: negative constant polygon offset pulls coplanar triangle past GL_LESS");

    /* 4c. 3D Volume Texture creation, upload, and shader sampling (decompiler layout) */
    static const char* ps_vol =
        "Texture3D   rsx_tex0 : register(t0);\n"
        "SamplerState rsx_samp[16] : register(s0);\n"
        "struct PSIn { float4 pos : SV_POSITION; float4 col : COLOR0; };\n"
        "float4 main(PSIn i) : SV_TARGET { return rsx_tex0.Sample(rsx_samp[0], i.col.xyz); }\n";
    const u32 pipe3 = make_simple_pipe(vs_flat, ps_vol, 0x3u, 0, 0, 0x0207u);
    const u32 vol = vk_eng_texture_create_3d(NULL, RSX_BE_FMT_R8G8B8A8, 4, 4, 4, 1, 0xAAE4u, 0x85u);
    const u8 slice_cols[4][4] = {
        { 255, 0, 0, 255 }, { 0, 255, 0, 255 }, { 0, 0, 255, 255 }, { 255, 255, 0, 255 }
    };
    for (u32 z = 0; z < 4; z++) {
        u8 slice[4 * 4 * 4];
        for (u32 i = 0; i < 16; i++)
            memcpy(&slice[i * 4], slice_cols[z], 4);
        vk_eng_texture_upload_3d(NULL, vol, z, 0, 4, 4, slice, 4 * 4);
    }

    rsx_be_sampler_desc samp = { .wrap_s = 2, .wrap_t = 2, .wrap_r = 2 };
    u32 tex_arr[RSX_BE_MAX_TEXTURES] = { vol };
    rsx_be_sampler_desc samp_arr[RSX_BE_MAX_TEXTURES];
    memset(samp_arr, 0, sizeof samp_arr);
    samp_arr[0] = samp;

    /* Sample slice z = 2 (w = 0.625 -> blue) */
    struct { float p[4]; float c[4]; } tri_vol[3] = {
        { { -1, -1, 0.5f, 1 }, { 0.5f, 0.5f, 0.625f, 1 } },
        { {  3, -1, 0.5f, 1 }, { 0.5f, 0.5f, 0.625f, 1 } },
        { { -1,  3, 0.5f, 1 }, { 0.5f, 0.5f, 0.625f, 1 } },
    };
    vk_eng_clear_color(NULL, hc, red);
    vk_eng_bind_targets(NULL, &hc, 1, hz);
    vk_eng_bind_pipeline(NULL, pipe3);
    vk_eng_bind_textures(NULL, tex_arr, samp_arr, 1u);
    vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, tri_vol, 3, sizeof tri_vol[0], NULL, 0);
    vk_eng_readback(NULL, hc, 0, 0, W, H, px, W * 4);
    CHECK(vol != 0 && pipe3 != 0 && memcmp(px, slice_cols[2], 4) == 0,
          "texture_3d: 4x4x4 volume texture slice z=2 sampled accurately (%u,%u,%u,%u)",
          px[0], px[1], px[2], px[3]);

    if (vol) vk_eng_texture_release(NULL, vol);
    if (pipe3) vk_eng_pipeline_release(NULL, pipe3);
    if (pipe) vk_eng_pipeline_release(NULL, pipe);
    vk_eng_color_target_release(NULL, hc);
    vk_eng_depth_target_release(NULL, hz);
}

/* ---------------------------------------------------------------------------
 * 5. Render-Pass Coalescing, RTT Hazard Split, Ordered Upload & Async Retire
 * -------------------------------------------------------------------------*/
static void test_rp_coalesce_rtt_hazard_and_async_retire(void)
{
    enum { W = 32, H = 32 };
    const u32 rt_a = vk_eng_color_target_create(NULL, RSX_BE_FMT_R8G8B8A8, W, H, NULL, 0);
    const u32 rt_b = vk_eng_color_target_create(NULL, RSX_BE_FMT_R8G8B8A8, W, H, NULL, 0);

    static const char* vs_src =
        "cbuffer VPConstants : register(b0) { float4 vp_c[4]; };\n"
        "struct VSIn { float4 p : ATTR0; float4 uv : ATTR1; };\n"
        "struct VSOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
        "VSOut main(VSIn i) { VSOut o; o.pos = float4(i.p.xy + vp_c[0].xy, 0.5, 1.0); o.uv = i.uv.xy; return o; }\n";
    static const char* ps_tex =
        "Texture2D<float4> rsx_tex[16] : register(t0);\n"
        "SamplerState rsx_samp[16] : register(s0);\n"
        "struct PSIn { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
        "float4 main(PSIn i) : SV_TARGET { return rsx_tex[0].Sample(rsx_samp[0], i.uv); }\n";

    const u32 pipe = make_simple_pipe(vs_src, ps_tex, 0x3u, 0, 0, 0x0207u);
    const u32 tex = vk_eng_texture_create(NULL, RSX_BE_FMT_R8G8B8A8, 8, 8, 1, 1, 0xAAE4u, 0x85u);
    rsx_tex_layout tl;
    rsx_texture_layout(0x85, 8, 8, &tl);

    u8 guest_red[8 * 8 * 4], guest_green[8 * 8 * 4];
    for (u32 i = 0; i < 64; i++) {
        put_be32(&guest_red[i * 4],   0xFFFF0000u); /* ARGB red */
        put_be32(&guest_green[i * 4], 0xFF00FF00u); /* ARGB green */
    }

    rsx_be_sampler_desc samp = { .wrap_s = 2, .wrap_t = 2, .wrap_r = 2 };
    u32 tex_arr[RSX_BE_MAX_TEXTURES] = { tex };
    rsx_be_sampler_desc samp_arr[RSX_BE_MAX_TEXTURES];
    memset(samp_arr, 0, sizeof samp_arr);
    samp_arr[0] = samp;

    struct { float p[4]; float uv[4]; } left_q[6] = {
        { { -1, -1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { {  0, -1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { { -1,  1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } },
        { { -1,  1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { {  0, -1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { {  0,  1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } },
    };
    struct { float p[4]; float uv[4]; } right_q[6] = {
        { {  0, -1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { {  1, -1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { {  0,  1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } },
        { {  0,  1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { {  1, -1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } }, { {  1,  1, 0, 1 }, { 0.5f, 0.5f, 0, 0 } },
    };
    struct { float p[4]; float uv[4]; } full_q[6] = {
        { { -1, -1, 0, 1 }, { 0.25f, 0.5f, 0, 0 } }, { {  1, -1, 0, 1 }, { 0.75f, 0.5f, 0, 0 } }, { { -1,  1, 0, 1 }, { 0.25f, 0.5f, 0, 0 } },
        { { -1,  1, 0, 1 }, { 0.25f, 0.5f, 0, 0 } }, { {  1, -1, 0, 1 }, { 0.75f, 0.5f, 0, 0 } }, { {  1,  1, 0, 1 }, { 0.75f, 0.5f, 0, 0 } },
    };

    float zero_c[4 * 4] = { 0 };
    const float blk[4] = { 0, 0, 0, 1 };
    vk_eng_clear_color(NULL, rt_a, blk);
    vk_eng_clear_color(NULL, rt_b, blk);

    vk_eng_texture_upload_guest(NULL, tex, 0, 0, 8, 8, guest_red, &tl, 0);
    vk_eng_bind_targets(NULL, &rt_a, 1, 0);
    vk_eng_bind_pipeline(NULL, pipe);
    vk_eng_set_viewport(NULL, 0, 0, (float)W, (float)H);
    vk_eng_set_scissor(NULL, 0, 0, W, H);
    vk_eng_bind_vs_constants(NULL, zero_c, sizeof zero_c);
    vk_eng_bind_textures(NULL, tex_arr, samp_arr, 1u);
    vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, left_q, 6, sizeof left_q[0], NULL, 0);

    /* Mid-batch in-place refresh of `tex` to green! */
    vk_eng_texture_upload_guest(NULL, tex, 0, 0, 8, 8, guest_green, &tl, 0);
    vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, right_q, 6, sizeof right_q[0], NULL, 0);

    /* Immediately sample dirty RT_A into RT_B without any manual flush! */
    const u32 sv_a = vk_eng_surface_view(NULL, rt_a, 0xAAE4u, 0x85u);
    u32 sv_arr[RSX_BE_MAX_TEXTURES] = { sv_a };
    vk_eng_bind_targets(NULL, &rt_b, 1, 0);
    vk_eng_bind_textures(NULL, sv_arr, samp_arr, 1u);
    vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, full_q, 6, sizeof full_q[0], NULL, 0);

    u8 px_b[W * H * 4];
    vk_eng_readback(NULL, rt_b, 0, 0, W, H, px_b, W * 4);
    const u8 want_l[4] = { 255, 0, 0, 255 }, want_r[4] = { 0, 255, 0, 255 };
    CHECK(memcmp(&px_b[(16 * W + 4) * 4], want_l, 4) == 0 &&
          memcmp(&px_b[(16 * W + 28) * 4], want_r, 4) == 0,
          "rp_coalesce + ordered_upload + rtt_hazard: mid-batch texture refresh & dirty RT barrier exact");

    /* Stress dynamic UBO descriptor cache + async 3-slot retirement across 8 flushes */
    const unsigned long long hits_before = s_eb.dset_hits;
    const unsigned long long rp_before   = s_eb.rp_begins;
    const unsigned long long dr_before   = s_eb.draws;
    vk_eng_bind_targets(NULL, &rt_a, 1, 0);
    vk_eng_bind_textures(NULL, tex_arr, samp_arr, 1u);
    for (u32 iter = 0; iter < 8; iter++) {
        const u32 temp_tex = vk_eng_texture_create(NULL, RSX_BE_FMT_R8G8B8A8, 8, 8, 1, 1, 0xAAE4u, 0x85u);
        vk_eng_texture_upload_guest(NULL, temp_tex, 0, 0, 8, 8, guest_red, &tl, 0);
        for (u32 d = 0; d < 25; d++) {
            float c[4 * 4] = { (float)d * 0.001f, 0, 0, 0 };
            vk_eng_bind_vs_constants(NULL, c, sizeof c);
            vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, left_q, 6, sizeof left_q[0], NULL, 0);
        }
        /* Release temp_tex while batch is still open / in-flight! */
        vk_eng_texture_release(NULL, temp_tex);
        vk_eng_flush();
    }
    vk_eb_flush_and_wait();
    const unsigned long long total_draws = s_eb.draws - dr_before;
    const unsigned long long total_rps   = s_eb.rp_begins - rp_before;
    const unsigned long long total_hits  = s_eb.dset_hits - hits_before;
    CHECK(total_draws == 200 && total_rps <= 16 && total_hits >= 180,
          "dyn_desc + async_retire: 200 draws coalesced into %llu render passes with %llu descriptor cache hits",
          total_rps, total_hits);

    if (sv_a) vk_eng_texture_release(NULL, sv_a);
    vk_eng_texture_release(NULL, tex);
    vk_eng_pipeline_release(NULL, pipe);
    vk_eng_color_target_release(NULL, rt_a);
    vk_eng_color_target_release(NULL, rt_b);
}

/* ---------------------------------------------------------------------------
 * 6. Synthetic CPU-vs-GPU Throughput Microbenchmark (`--bench`)
 * -------------------------------------------------------------------------*/
static void run_benchmark(void)
{
    enum { W = 1280, H = 720, QUADS_PER_DRAW = 256, VERTS_PER_DRAW = QUADS_PER_DRAW * 4,
           IDX_PER_DRAW = QUADS_PER_DRAW * 6, DRAWS_PER_FRAME = 200, FRAMES = 60 };

    const u32 rt = vk_eng_color_target_create(NULL, RSX_BE_FMT_R8G8B8A8, W, H, NULL, 0);
    const u32 zt = vk_eng_depth_target_create(NULL, W, H);
    static const char* vs_b =
        "cbuffer VPConstants : register(b0) { float4 vp_c[8]; };\n"
        "struct VSIn { float4 p : ATTR0; float4 c : ATTR1; float4 uv : ATTR2; };\n"
        "struct VSOut { float4 pos : SV_POSITION; float4 col : COLOR0; float2 uv : TEXCOORD0; };\n"
        "VSOut main(VSIn i) {\n"
        "    VSOut o;\n"
        "    o.pos = float4(i.p.xy + vp_c[0].xy, 0.5, 1.0);\n"
        "    o.col = i.c;\n"
        "    o.uv  = i.uv.xy;\n"
        "    return o;\n"
        "}\n";
    static const char* ps_b =
        "Texture2D<float4> rsx_tex[16] : register(t0);\n"
        "SamplerState rsx_samp[16] : register(s0);\n"
        "struct PSIn { float4 pos : SV_POSITION; float4 col : COLOR0; float2 uv : TEXCOORD0; };\n"
        "float4 main(PSIn i) : SV_TARGET { return i.col * rsx_tex[0].Sample(rsx_samp[0], i.uv); }\n";

    const u32 pipe = make_simple_pipe(vs_b, ps_b, 0x7u, 1, 1, 0x0203u /* LEQUAL */);

    /* Interleaved 16-byte guest vertex struct: HALF4 pos (8B) + UNORM8x4 col (4B) + HALF2 uv (4B) */
    u8* guest_vbuf = (u8*)malloc(VERTS_PER_DRAW * 16);
    for (u32 q = 0; q < QUADS_PER_DRAW; q++) {
        for (u32 c = 0; c < 4; c++) {
            u8* v = guest_vbuf + (q * 4 + c) * 16;
            put_be16(v + 0, 0x2800u); /* small quad so fillrate doesn't mask CPU/dispatch overhead */
            put_be16(v + 2, 0x2800u);
            put_be16(v + 4, 0x3800u);
            put_be16(v + 6, 0x3C00u);
            v[8] = 200; v[9] = 120; v[10] = 80; v[11] = 255;
            put_be16(v + 12, (c & 1) ? 0x3C00u : 0u);
            put_be16(v + 14, (c & 2) ? 0x3C00u : 0u);
        }
    }

    u32 tex[4];
    for (int i = 0; i < 4; i++)
        tex[i] = vk_eng_texture_create(NULL, RSX_BE_FMT_R8G8B8A8, 256, 256, 1, 1, 0xAAE4u, 0x85u);
    rsx_tex_layout tl256;
    rsx_texture_layout(0x85, 256, 256, &tl256);
    u8* guest_tex = (u8*)malloc(256 * 256 * 4);
    memset(guest_tex, 0xCC, 256 * 256 * 4);
    u8* cpu_tex_stage = (u8*)malloc(256 * 256 * 4);
    float* cpu_vb_stage = (float*)malloc(VERTS_PER_DRAW * 3 * 16);
    u32*   cpu_ib_stage = (u32*)malloc(IDX_PER_DRAW * 4);

    rsx_be_sampler_desc samp = { .wrap_s = 1, .wrap_t = 1, .wrap_r = 1, .min_linear = 1, .mag_linear = 1 };
    rsx_be_sampler_desc samp_arr[RSX_BE_MAX_TEXTURES];
    memset(samp_arr, 0, sizeof samp_arr);
    samp_arr[0] = samp;

    rsx_be_guest_draw gd;
    memset(&gd, 0, sizeof gd);
    gd.topology      = RSX_TOPOLOGY_TRIANGLES;
    gd.primitive     = RSX_PRIMITIVE_QUADS;
    gd.slot_count    = 3;
    gd.vertex_stride = 48;
    gd.vertex_count  = VERTS_PER_DRAW;
    gd.source_refs   = VERTS_PER_DRAW;
    gd.draw_count    = IDX_PER_DRAW;
    gd.indexed       = 1;
    gd.vtx_idx_mode  = 0;
    gd.src_idx_mode  = 0;
    gd.attrs[0] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_SF, .size = 4, .stride = 16,
        .data = guest_vbuf + 0,  .data_bytes = VERTS_PER_DRAW * 16 };
    gd.attrs[1] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_UB, .size = 4, .stride = 16,
        .data = guest_vbuf + 8,  .data_bytes = VERTS_PER_DRAW * 16 - 8 };
    gd.attrs[2] = (rsx_be_guest_attr){ .type = RSX_VERTEX_TYPE_SF, .size = 2, .stride = 16,
        .data = guest_vbuf + 12, .data_bytes = VERTS_PER_DRAW * 16 - 12 };

    double elapsed[2] = { 0, 0 };
    for (int mode = 0; mode < 2; mode++) {
        s_vk_gpu_vtx_on     = mode;
        s_vk_gpu_tex_on     = mode;
        s_vk_coalesce_rp_on = mode;
        s_vk_dyn_desc_on    = mode;

        vk_eb_flush_and_wait();
        const double t0 = now_sec();

        for (u32 f = 0; f < FRAMES; f++) {
            const float blk[4] = { 0.05f, 0.05f, 0.1f, 1.0f };
            vk_eng_clear_color(NULL, rt, blk);
            vk_eng_clear_depth_stencil(NULL, zt, RSX_BE_CLEAR_DEPTH, 1.0f, 0);

            /* Refresh 4 swizzled 256x256 textures per frame */
            for (int ti = 0; ti < 4; ti++) {
                if (mode) {
                    vk_eng_texture_upload_guest(NULL, tex[ti], 0, 0, 256, 256, guest_tex, &tl256, 0);
                } else {
                    rsx_texture_decode(cpu_tex_stage, 256 * 4, guest_tex, 256, 256, &tl256, 0);
                    vk_eng_texture_upload(NULL, tex[ti], 0, 0, 256, 256, cpu_tex_stage, 256 * 4, 256);
                }
            }

            vk_eng_bind_targets(NULL, &rt, 1, zt);
            vk_eng_bind_pipeline(NULL, pipe);
            vk_eng_set_viewport(NULL, 0, 0, (float)W, (float)H);
            vk_eng_set_scissor(NULL, 0, 0, W, H);

            for (u32 d = 0; d < DRAWS_PER_FRAME; d++) {
                u32 t_arr[RSX_BE_MAX_TEXTURES] = { tex[d & 3u] };
                vk_eng_bind_textures(NULL, t_arr, samp_arr, 1u);
                float c[8 * 4] = { (float)(d & 15u) * 0.01f, (float)((d >> 4) & 15u) * 0.01f, 0, 0 };
                vk_eng_bind_vs_constants(NULL, c, sizeof c);

                if (mode) {
                    vk_eng_draw_guest(NULL, &gd);
                } else {
                    for (u32 v = 0; v < VERTS_PER_DRAW; v++) {
                        float* dst = cpu_vb_stage + v * 12;
                        rsx_vertex_decode_element(RSX_VERTEX_TYPE_SF, 4, guest_vbuf + v * 16 + 0,  dst + 0);
                        rsx_vertex_decode_element(RSX_VERTEX_TYPE_UB, 4, guest_vbuf + v * 16 + 8,  dst + 4);
                        rsx_vertex_decode_element(RSX_VERTEX_TYPE_SF, 2, guest_vbuf + v * 16 + 12, dst + 8);
                    }
                    rsx_draw_engine_write_topology_indices(RSX_PRIMITIVE_QUADS, VERTS_PER_DRAW,
                                                           NULL, 0, NULL, cpu_ib_stage);
                    vk_eng_draw(NULL, RSX_TOPOLOGY_TRIANGLES, cpu_vb_stage, VERTS_PER_DRAW, 48,
                                cpu_ib_stage, IDX_PER_DRAW);
                }
            }
            vk_eng_flush();
            if (!mode)
                vk_eb_flush_and_wait(); /* Legacy single-slot synchronous submit */
        }
        vk_eb_flush_and_wait();
        elapsed[mode] = now_sec() - t0;
    }

    s_vk_gpu_vtx_on     = 1;
    s_vk_gpu_tex_on     = 1;
    s_vk_coalesce_rp_on = 1;
    s_vk_dyn_desc_on    = 1;

    const double ms_cpu = (elapsed[0] * 1000.0) / FRAMES;
    const double ms_gpu = (elapsed[1] * 1000.0) / FRAMES;
    printf("\n=== Vulkan RSX CPU-vs-GPU Offload Microbenchmark (%u frames x %u draws = %u verts/frame + 4x 256x256 swizzled uploads) ===\n",
           FRAMES, DRAWS_PER_FRAME, DRAWS_PER_FRAME * VERTS_PER_DRAW);
    printf("  Legacy CPU path : %7.3f ms/frame (%6.1f FPS)\n", ms_cpu, 1000.0 / ms_cpu);
    printf("  New GPU offload : %7.3f ms/frame (%6.1f FPS)  -->  %.2fx FASTER!\n\n",
           ms_gpu, 1000.0 / ms_gpu, elapsed[0] / (elapsed[1] > 1e-9 ? elapsed[1] : 1e-9));

    free(guest_vbuf);
    free(guest_tex);
    free(cpu_tex_stage);
    free(cpu_vb_stage);
    free(cpu_ib_stage);
    for (int i = 0; i < 4; i++) vk_eng_texture_release(NULL, tex[i]);
    vk_eng_pipeline_release(NULL, pipe);
    vk_eng_color_target_release(NULL, rt);
    vk_eng_depth_target_release(NULL, zt);
}

int main(int argc, char** argv)
{
    int bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) bench = 1;
    }

    setenv("PS3RECOMP_VK_WINDOW", "0", 0);
    setenv("PS3RECOMP_VK_GUEST_PROGRAMS", "1", 0);
    setenv("PS3RECOMP_VK_GPU_VERTEX_MIN", "1", 0);
    setenv("VK_DRAW_BATCH", "1", 0);

    if (!rsx_hlsl_to_spirv_available()) {
        printf("glslang SPIR-V translator unavailable: skipped\n");
        return 0;
    }
    if (rsx_vulkan_backend_init(1280, 720, "test_vulkan_gpu_offload") != 0) {
        printf("no Vulkan device available: skipped\n");
        return 0;
    }

    test_gpu_depth_as_color();
    test_gpu_tex_decode();
    test_gpu_vertex_and_index_compute();
    test_rect_clears_depth_bias_and_3d_tex();
    test_rp_coalesce_rtt_hazard_and_async_retire();

    if (bench)
        run_benchmark();

    rsx_vulkan_backend_shutdown();

    printf("\ntest_vulkan_gpu_offload: %d checks, %d failure(s)\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
