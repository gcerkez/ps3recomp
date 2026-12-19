/* Standalone Linux regression, from the runtime repository root:
 * cc -O2 -std=gnu17 -msse4.1 -Iinclude -Iruntime/spu runtime/spu/tests/test_mp3_voice_churn.c -lm -o /tmp/voice-test
 * /tmp/voice-test
 */
#include "../spu_mp3_codec.c"

uint64_t spu_workload_fingerprint(const void *data, size_t n)
{
    (void)data; (void)n;
    return 0; /* Synthetic stereo frame never requires asset identification. */
}

static spu_context ctx;

int main(void)
{
    ctx.ls = ctx.ls_store;
    /* MPEG-1 Layer III, 128 kbps, 44.1 kHz stereo, silent payload. */
    memcpy(ctx.ls + 0x1000, "\xff\xfb\x90\x00", 4);
    ctx.gpr[4]._u32[0] = 0x800;
    ctx.gpr[7]._u32[0] = 0x34980;
    for (unsigned i = 0; i < 4096; ++i) {
        ctx.gpr[0]._u32[0] = 0x6EB0;
        ctx.gpr[3]._u32[0] = 0x1000;
        ctx.gpr[85]._u32[0] = i;
        ls_wr32(&ctx, 0x800, 0xffffffff);
        if (!ps3_spu_mp3_pic_invoke(&ctx, 0x1A900) ||
            ctx.gpr[3]._u32[0] != CODEC_OUT_LS ||
            memcmp(ctx.ls + 0x800, "\0\0\1\xa1", 4) ||
            memcmp(ctx.ls + 0x810, "\0\0\x09\0", 4)) {
            fprintf(stderr, "Lost progress on voice %u\n", i);
            return 1;
        }
    }
    ps3_spu_mp3_reset_streams();
    codec_stream *primed = stream_for(0);
    primed->hold_bytes = 2304;
    stream_for(1)->bridge_ready = 1;
    for (unsigned i = 2; i < CODEC_MAX_STREAMS; ++i) stream_for(i);
    codec_stream *replacement = stream_for(CODEC_MAX_STREAMS);
    if (!replacement || replacement->bridge_ready || replacement->hold_bytes ||
        stream_for(0) != primed || primed->hold_bytes != 2304) return 2;
    puts("4096 voices, progress, primed PCM and reset checks passed");
    return 0;
}
