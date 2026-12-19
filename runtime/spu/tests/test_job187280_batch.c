/* Standalone on AVX2 Linux, from the runtime repository root:
 * cc -O2 -mavx2 -ffp-contract=off -ffunction-sections -Wl,--gc-sections -Iinclude -Iruntime/spu runtime/spu/tests/test_job187280_batch.c -lm -pthread -o /tmp/geom-test
 * /tmp/geom-test
 */
#include "../spu_job187280.c"
int g_spu_ls_watch_n;
void spu_ls_watch_slow(uint32_t addr, int wr, const uint8_t *p, uint32_t pc, uint32_t lr)
{
    abort();
}

static uint32_t seed = 123;
static uint32_t next_word(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

static u128 vector(void)
{
    u128 v;
    for (int i = 0; i < 4; i++)
        v._f32[i] = (int32_t)next_word() * 0x1p-29f;
    return v;
}

int main(void)
{
    if (!__builtin_cpu_supports("fma")) return 77;
    static spu_context ref, batch;
    enum { N = 83, OUT = 0x8c00, SCRATCH = 0x4000 };
    ref.ls = ref.ls_store;
    batch.ls = batch.ls_store;
    const uint32_t special[] = {0, 0x80000000, 1, 0x807fffff, 0x00800000,
                                0x477fffff, 0x47800000, 0x7f800000, 0xffffffff};
    for (unsigned run = 0; run < 2000; run++) {
        u128 a[128], b[128], expected[N], got[N];
        for (int i = 0; i < 128; ++i) a[i] = vector();
        a[14]._u32[0] = 0;
        a[15]._u32[0] = OUT;
        a[16]._u32[0] = SCRATCH;
        if (run % 29 == 0) a[19]._u32[0] = 0x7fc00001;
        memcpy(b, a, sizeof(a));
        u128 scale = vector();
        for (int i = 0; i < 2*N; ++i) {
            u128 v = vector();
            if (i % 7 == 0) v._u32[0] = special[run % 9];
            if (i % 13 == 0) v._u32[2] = next_word();
            if (i < 2) memset(&v, 0, sizeof(v));
            spu_ls_write128(&ref, 16*i, v);
        }
        memcpy(batch.ls, ref.ls, 32*N);
        memset(batch.ls+OUT, 0xcd, 32*N);
        ref.ls_dirty = batch.ls_dirty = 0;
        for (int k = 0; k < N; ++k) {
            j_xform_elem_fast(&ref, a, NULL, scale);
            expected[k] = spu_ls_read128(&ref, SCRATCH + 16*k);
        }
        unsigned before = _mm_getcsr();
        j_transform_batch(&batch, b, got, scale, N);
        /* Workers defer page marking. Simulate the owner's merge. */
        uint64_t pages = j_pages(OUT, 32*N) | j_pages(SCRATCH, 16*N);
        if (before != _mm_getcsr() || batch.ls_dirty || ref.ls_dirty != pages ||
            memcmp(expected, got, sizeof(got)) || memcmp(ref.ls+OUT, batch.ls+OUT, 32*N)) {
            fprintf(stderr, "Transform mismatch in batch %u\n", run);
            return 1;
        }
    }
    puts("166000 transformed vertices matched");
    return 0;
}
