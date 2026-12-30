// NemoChonk's files with experts in i-quants (GSQ-RCO: every layer and every matrix has a format of its own, 1.75 to 4.5 bits per weight).
// How a block of 32 weights lies is in formats.h, for Muse Glimmer too; here the rows of a matrix follow each other. src/nemochonk/iq.rs has
// the same for the processor. Nothing is rounded.
//
// An expert is its first matrix, then its second. Their formats are the lower 12 bits of the arena's address, first | second << 6, as for the
// files of anyx.h: i-quants are their number in GGUF files + 32, 39 is MXFP4, which the draft head's experts have. A slot's number counts pages
// of 4096 bytes. In the kernels built with MORE an expert's matrices may also be in Q2_K to Q6_K, Q8_0 and IQ4_XS, by their numbers + 32 too, and
// those of prompts in MXFP4: for the many files that have a few layers so, beside others in i-quants.
//
// Large matrices may have parts of several formats. `w` and `s` of a launch: without bit 62 of s, weights and scales in Q8_0. With bits 62 and
// 63, w is the only part's address, and s has its rows (from bit 8 on) and format. With bit 62 alone, the rest of s is the address of a list.
#pragma once
#include "formats.h"
#define MIXED 100                                          // `gemm` with a format of formats.h: this and its number
#include "gemm.h"

struct MatPart { const u8* w; i32 from, rows, f, pad; };    // Part and Parts in src/nemochonk/model.rs
struct MatParts { MatPart p[6]; i32 n, pad; };
DEV bool iq_mixed(const u8* s) { return (u64)s >> 62 != 0; }
DEV MatPart iq_part(const u8* w, const u8* s, int row) {    // whose rows `row` is one of
    if ((i64)s < 0) return {w, 0, (i32)((u64)s >> 8 & 0xFFFFFF), (i32)((u64)s & 255), 0};
    const MatParts& a = *(const MatParts*)((u64)s & ~(3ull << 62));
    int i = 0;
#pragma unroll 1
    while (i + 1 < a.n && row >= a.p[i + 1].from) ++i;
    // The same in the whole group, which the compiler cannot know of numbers from a list. Kept for each lane instead, they took p_gemm 59 more
    // registers, and with fewer waves side by side it was up to 12% slower, with Q8_0 too.
    const MatPart p = a.p[i];
    const u64 at = (u64)p.w;
    return {(const u8*)((u64)(u32)same((int)(at >> 32)) << 32 | (u32)same((int)at)), same(p.from), same(p.rows), same(p.f), 0};
}
template <class Do> DEV void iq_pick(int fmt, Do f) {
    switch (fmt) {
        case F_Q8: f(Mix<F_Q8>()); break;
        case F_Q4K: f(Mix<F_Q4K>()); break;
        case F_IQ4XS: f(Mix<F_IQ4XS>()); break;
        case F_IQ3S: f(Mix<F_IQ3S>()); break;
        case F_IQ3XXS: f(Mix<F_IQ3XXS>()); break;
        case F_IQ2S: f(Mix<F_IQ2S>()); break;
        case F_IQ2XS: f(Mix<F_IQ2XS>()); break;
        case F_IQ2XXS: f(Mix<F_IQ2XXS>()); break;
        default: f(Mix<F_IQ1>());
    }
}

// ================================================================ large matrices, writing
// As `gemvt`, with the same shapes and the same order of additions for every T.
template <int F, int T, int LPR, int RW, int NW> DEV void mix_rows(const u8* w, i64 n, const f32* x, int first, f32 (&part)[NW][RW * (32 / LPR)][T], int l = tid()) {
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW, B = T <= 5 ? T : 4;   // 6 would not fit into the registers
    const int lane = l & 31, wave = l >> 5, sub = lane & (LPR - 1), blk = wave * LPR + sub;
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
        f32 xr[B][32], sum[B][2];                          // sum: of the inputs that each scale meets
#pragma unroll
        for (int t = 0; t < B; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32x4 v = ((const f32x4*)(x + (t0 + t < T ? t0 + t : T - 1) * K + blk * 32))[i];
                xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
            }
            if constexpr (MIX_LOW<F>) {
                sum[t][0] = sum[t][1] = 0;
#pragma unroll
                for (int i = 0; i < 32; ++i) sum[t][i >> 4] += xr[t][i];
            }
        }
#pragma unroll 1
        for (int r = 0; r < RW; ++r) {
            const i64 at = (i64)(first + r * PER + lane / LPR) * (K / 32) + blk;
            MixRaw m;
            mix_load<F, false, (T <= 5)>(m, w, n, at, at >> 3, 0, 0);
            const MixScale c = mix_scale<F>(m);
            f32 d[B][2];
#pragma unroll
            for (int t = 0; t < B; ++t) d[t][0] = d[t][1] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f16x2 v[4];
                mix_eight<F, false>(m, c.signs, j >> 1, j & 1, v, FarBook<F>());
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const f32 a = (f32)v[i].x, b = (f32)v[i].y;
#pragma unroll
                    for (int t = 0; t < B; ++t) { d[t][j >> 1] += a * xr[t][j * 8 + i * 2]; d[t][j >> 1] += b * xr[t][j * 8 + i * 2 + 1]; }
                }
            }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                f32 v = d[t][0] * c.a[0] + d[t][1] * c.a[1];
                if constexpr (MIX_LOW<F>) v -= sum[t][0] * c.c[0] + sum[t][1] * c.c[1];
                v = lane_sum<LPR>(v);
                if (sub == 0 && t0 + t < T) part[wave][r * PER + lane / LPR][t0 + t] = v;
            }
        }
    }
}
template <int T, int LPR, int RW, int NW, bool ACT, class Store> DEV void gemvt_iq_sub(const u8* w, const u8* s, const f32* x, int group, int rows, int lt, f32 (&part)[NW][RW * (32 / LPR)][T], Store store) {
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW;
    const int first = group * RW * PER;
    const bool mixed = iq_mixed(s);
    const MatPart m = mixed ? iq_part(w, s, first) : MatPart{w, 0, rows, F_Q8, 0};
    const bool active = !mixed ? (first < rows) : (first < m.from + m.rows);
    if (active) {
        if (!mixed) {
            constexpr int B = T <= 6 ? T : 4;
            const int lane = lt & 31, wave = lt >> 5, sub = lane & (LPR - 1), blk = wave * LPR + sub;
#pragma unroll 1
            for (int t0 = 0; t0 < T; t0 += B) {
                f32 xr[B][32];
#pragma unroll
                for (int t = 0; t < B; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const f32x4 v = ((const f32x4*)(x + (t0 + t < T ? t0 + t : T - 1) * K + blk * 32))[i];
                        xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
                    }
#pragma unroll 1
                for (int r = 0; r < RW; ++r) {
                    const int row = first + r * PER + lane / LPR;
                    f32 acc[B];
#pragma unroll
                    for (int t = 0; t < B; ++t) acc[t] = 0;
                    if (row < rows) {
                        const i64 at = (i64)row * (K / 32) + blk;
                        const u32x4* vp = (const u32x4*)(w + at * 32);
                        const f32 sc = (f32)((const f16*)s)[at];
                        f32 qw[32];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const u32 q = vp[i >> 2][i & 3];
                            qw[i * 4 + 0] = (f32)(i32)(i8)q * sc; qw[i * 4 + 1] = (f32)(i32)(i8)(q >> 8) * sc;
                            qw[i * 4 + 2] = (f32)(i32)(i8)(q >> 16) * sc; qw[i * 4 + 3] = (f32)(i32)(i8)(q >> 24) * sc;
                        }
#pragma unroll
                        for (int t = 0; t < B; ++t)
#pragma unroll
                            for (int i = 0; i < 32; ++i) acc[t] += qw[i] * xr[t][i];
                    }
#pragma unroll
                    for (int t = 0; t < B; ++t) { const f32 v = lane_sum<LPR>(acc[t]); if (sub == 0 && t0 + t < T) part[wave][r * PER + lane / LPR][t0 + t] = v; }
                }
            }
        } else {
            iq_pick(m.f, [&](auto f) { mix_rows<decltype(f)::FMT, T, LPR, RW, NW>(m.w, (i64)m.rows * K, x, first - m.from, part, lt); });
        }
    }
    barrier();
    if (!active) return;
#pragma unroll
    for (int j = lt; j < RW * PER * T; j += NW * 32) {
        const int t = j % T, q = j / T, row = first + q;
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        if (row < rows) store(t, row, ACT ? act(v) : v);
    }
}
template <int T, int LPR, int RW, int NW, bool ACT, class Store> DEV void gemvt_iq(const u8* w, const u8* s, const f32* x, int group, int rows, Store store) {
    if (!iq_mixed(s)) { gemvt<Q8, T, LPR, RW, NW, ACT, Store, true>(w, s, x, group, rows, store); return; }
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW;
    LDS f32 part[NW][RW * PER][T];
    const int first = group * RW * PER;
    const MatPart m = iq_part(w, s, first);
    if (first >= m.from + m.rows) return;                  // rows that only keep the layout
    iq_pick(m.f, [&](auto f) { mix_rows<decltype(f)::FMT, T, LPR, RW, NW>(m.w, (i64)m.rows * K, x, first - m.from, part); });
    barrier();
#pragma unroll
    for (int j = tid(); j < RW * PER * T; j += NW * 32) {
        const int t = j % T, q = j / T, row = first + q;
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        if (row < rows) store(t, row, ACT ? act(v) : v);
    }
}
// ================================================================ large matrices, prompts
// 256 tokens x 128 rows per group: to unpack these formats takes long, so more tokens share it. One tile for Q8 and for them: a group gets
// memory for all that its kernel declares, and with two tiles only half as many groups ran side by side. Parts begin at multiples of 128 rows.
template <bool ACT> DEV void dense_iq(const GemmArgs& a) {
    constexpr int TW = 4, KS = 32, TT = TW * 64;
    LDS Tile<TT, 128, KS> m;
    const int t0 = (a.rows ? gidy() : gid()) * TT, r0 = (a.rows ? gid() : gidy()) * 128;
    auto x = [&](int t) { return a.x + (i64)(t0 + t) * a.K; };
    Acc<4, 4> c;
    if (iq_mixed(a.s)) {
        const MatPart p = iq_part(a.w, a.s, r0);
        iq_pick(p.f, [&](auto f) { gemm<MIXED + decltype(f)::FMT, TW, 2, 4, 4, KS>(m, p.w, 0, a.K, r0 - p.from, p.rows, a.T - t0, x, c); });
    } else gemm<Q8, TW, 2, 4, 4, KS>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, x, c);
    gemm_out<TW>(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.N + r0 + r] = (f16)(ACT ? act(v) : v); });
}

// ================================================================ experts
DEV int x_kind(const u8* arena) { return (int)((u64)arena & 4095); }
DEV const u8* x_slot(const u8* arena, i32 slot) { return (const u8*)((u64)arena & ~4095ull) + (u64)(u32)slot * 4096; }
DEV bool x_mx(int f) { return f == 39; }
template <class Do> DEV void x_pick(int f, Do run) {
    switch (f - 32) {
        case F_IQ1: run(Mix<F_IQ1>()); break;
        case F_IQ2XXS: run(Mix<F_IQ2XXS>()); break;
        case F_IQ2XS: run(Mix<F_IQ2XS>()); break;
        case F_IQ2S: run(Mix<F_IQ2S>()); break;
        case F_IQ3XXS: run(Mix<F_IQ3XXS>()); break;
#ifdef MORE
        case F_Q2K: run(Mix<F_Q2K>()); break;
        case F_Q3K: run(Mix<F_Q3K>()); break;
        case F_Q4K: run(Mix<F_Q4K>()); break;
        case F_Q5K: run(Mix<F_Q5K>()); break;
        case F_Q6K: run(Mix<F_Q6K>()); break;
        case F_Q8: run(Mix<F_Q8>()); break;
        case F_IQ4XS: run(Mix<F_IQ4XS>()); break;
#endif
        default: run(Mix<F_IQ3S>());
    }
}
DEV u64 x_size(int f) {
    if (x_mx(f)) return W_NIB + W_SCL;
    u64 n = 0;
    x_pick(f, [&](auto f_) { constexpr int F = decltype(f_)::FMT; n = (u64)(I * L / 32) * (MIX_A<F> + MIX_B<F> + MIX_C<F>) + (u64)(I * L / 256) * MIX_S<F>; });
    return n;
}
// Rows row0 .. of a matrix in i-quants with kb blocks of 32 columns, times x: LPR lanes work on a row, each on BPL blocks, and NW waves share it
// (with NW = 1 every wave has rows of its own). RW steps. store(row, value).
// n: weights of the whole matrix.
template <int F, int LPR, int BPL, int NW, int RW, class Store> DEV void iq_gemv(const u8* w, i64 n, int kb, const f32* x, int row0, int wave, Store store) {
    constexpr int PER = 32 / LPR;
    const int lane = tid() & 31, sub = lane & (LPR - 1), blk0 = ((NW > 1 ? wave : 0) * LPR + sub) * BPL;
    f32x4 xv[BPL * 8];
#pragma unroll
    for (int i = 0; i < BPL * 8; ++i) xv[i] = ((const f32x4*)(x + blk0 * 32))[i];
    f32 xs[BPL][2];                                        // sum of the inputs that each scale meets
    if constexpr (MIX_LOW<F>)
#pragma unroll
        for (int b = 0; b < BPL; ++b)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                xs[b][h] = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) { const f32x4 y = xv[b * 8 + h * 4 + i]; xs[b][h] += (y.x + y.y) + (y.z + y.w); }
            }
    LDS f32 part[NW][RW * PER];
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const int q = r * PER + lane / LPR;
        const i64 at = (i64)(row0 + q) * kb + blk0;
        MixRaw m[BPL];
#pragma unroll
        for (int b = 0; b < BPL; ++b) mix_load<F, false>(m[b], w, n, at + b, (at + b) >> 3, 0, 0);
        f32 v = 0;
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            const MixScale c = mix_scale<F>(m[b]);
            f32 d[2] = {0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f16x2 e[4];
                mix_eight<F, false>(m[b], c.signs, j >> 1, j & 1, e, FarBook<F>());
                const f32x4 y = xv[b * 8 + j * 2], z = xv[b * 8 + j * 2 + 1];
                f32& s = d[j >> 1];
                s += (f32)e[0].x * y.x; s += (f32)e[0].y * y.y; s += (f32)e[1].x * y.z; s += (f32)e[1].y * y.w;
                s += (f32)e[2].x * z.x; s += (f32)e[2].y * z.y; s += (f32)e[3].x * z.z; s += (f32)e[3].y * z.w;
            }
            if constexpr (MIX_TWO<F>) v += d[0] * c.a[0] + d[1] * c.a[1]; else v += (d[0] + d[1]) * c.a[0];
            if constexpr (MIX_LOW<F>) v -= xs[b][0] * c.c[0] + xs[b][1] * c.c[1];
        }
        v = lane_sum<LPR>(v);
        if constexpr (NW > 1) { if (sub == 0) part[wave][q] = v; } else if (sub == 0) store(row0 + q, v);
    }
    if constexpr (NW > 1) {
        barrier();
#pragma unroll
        for (int q = tid(); q < RW * PER; q += NW * 32) {
            f32 v = 0;
#pragma unroll
            for (int i = 0; i < NW; ++i) v += part[i][q];
            store(row0 + q, v);
        }
    }
}
// One row of a large matrix, whose `k` columns are 96 for each lane of a wave.
template <class Store> DEV void row_iq(const u8* w, const u8* s, const f32* x, int k, int row, int rows, Store store) {
    if (!iq_mixed(s)) { gemv<Q8, 32, 3, 1, 1, false>(w, s, x, row, rows, store); return; }
    const MatPart m = iq_part(w, s, row);
    iq_pick(m.f, [&](auto f) { iq_gemv<decltype(f)::FMT, 32, 3, 1, 1>(m.w, (i64)m.rows * k, k / 32, x, row - m.from, 0, store); });
}
// Rows unit * 64 .. + 64 of a first matrix: one wave.
template <class Store> DEV void x_rows(const u8* w, int f, const f32* x, int unit, Store store) {
    if (x_mx(f)) { gemv<MX4, 8, 3, 16, 1, true>(w, w + W_NIB, x, unit, I, store); return; }
    x_pick(f, [&](auto f_) { iq_gemv<decltype(f_)::FMT, 8, 3, 1, 16>(w, I * L, L / 32, x, unit * 64, 0, [&](int r, f32 v) { store(r, act(v)); }); });
}
// Rows q * 16 .. + 16 of a second matrix in i-quants. An index stands for 4 or 8 columns, so none can be left out where the input is zero.
constexpr int X_SECOND = L / 16;                           // groups per expert
template <class Store> DEV void x_whole(const u8* w, int f, const f32* x, int q, Store store) {
    x_pick(f, [&](auto f_) { iq_gemv<decltype(f_)::FMT, 16, 2, 4, 8>(w, I * L, I / 32, x, q * 16, tid() >> 5, store); });
}
// The two halves of an expert for a prompt: TW * 64 tokens x 256 rows. Prompts have no use for the draft head, so without MORE none is MXFP4.
template <int TW, class M, class XRow> DEV void x_expert1(M& m, const u8* expert, int kind, int r0, int cnt, XRow xrow, Acc<4, 4>& c) {
#ifdef MORE
    if (x_mx(kind & 63)) { gemm<MX4, TW, 4, 4, 4, 32>(m, expert, expert + W_NIB, L, r0, I, cnt, xrow, c); return; }
#endif
    x_pick(kind & 63, [&](auto f) { gemm<MIXED + decltype(f)::FMT, TW, 4, 4, 4, 32>(m, expert, 0, L, r0, I, cnt, xrow, c); });
}
// Column-major 4-column W2 decode kernel for IQ3_XXS / IQ3_S (128 rows per group, 4 waves, skips zero 4-col groups).
template <bool IS_S> DEV void x_col4(const u8* w, const f32* x, int q, f32* y, f32 (&part)[16][128], u32x2 (&bk_lds)[512]) {
    constexpr int C4_ROWS = 128, C4_G4 = I / 4, C4_B32 = I / 32, C4_B256 = I / 256, C4_P = L / C4_ROWS;
    constexpr u32 OFF_B = (u32)C4_P * C4_G4 * C4_ROWS;
    constexpr u32 OFF_N = OFF_B + (u32)C4_P * C4_G4 * 64;
    constexpr u32 OFF_C = IS_S ? OFF_N + (u32)C4_P * C4_G4 * 16 : OFF_B + (u32)C4_P * C4_G4 * 64;
    constexpr u32 OFF_S = OFF_C + (u32)C4_P * C4_B32 * 64;
    constexpr int BK_N = IS_S ? 512 : 256;
    const u32x2* bk_g = (const u32x2*)((const u8*)MIX3 + (IS_S ? 0 : GRID3_X * 8));
    if (tid() < BK_N) bk_lds[tid()] = bk_g[tid()];
    barrier();
    const int lane = tid() & 31, wave = tid() >> 5, sb = wave;
    const u8* a_p = w + (u32)q * C4_G4 * C4_ROWS;
    const u8* b_p = w + OFF_B + (u32)q * C4_G4 * 64;
    const u8* n_p = w + OFF_N + (u32)q * C4_G4 * 16;
    const u8* c_p = w + OFF_C + (u32)q * C4_B32 * 64;
    const u16* s_p = (const u16*)(w + OFF_S + (u32)q * C4_B256 * 256);
    const f32* xs = x + sb * 256;
    f32 xv[8];
    u32 bms[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) xv[b] = xs[b * 32 + lane];
#pragma unroll
    for (int b = 0; b < 8; ++b) bms[b] = __builtin_amdgcn_ballot_w32(xv[b] != 0.0f);
    constexpr f32 mult = IS_S ? 1.0f : 0.25f;
    f32 sb_acc[4] = {0, 0, 0, 0};
    for (int bi = 0; bi < 8; ++bi) {
        u32 bm = bms[bi];
        if (!bm) continue;
        u32 gm = (bm | (bm >> 1) | (bm >> 2) | (bm >> 3)) & 0x11111111u;
        const i32 xbits = __builtin_bit_cast(i32, xv[bi]);
        const int b32 = sb * 8 + bi;
        f32 b_acc[4] = {0, 0, 0, 0};
        while (gm) {
            int gs[4], ng = 0;
            u32 ms[4];
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                if (!gm) break;
                const int bit = __builtin_ctz(gm);
                gm &= gm - 1;
                gs[ng] = b32 * 8 + (bit >> 2);
                ms[ng] = (bm >> bit) & 15u;
                ++ng;
            }
            u32 a4[4], s16[4], n4[4];
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) if (pp < ng) {
                a4[pp] = *(const u32*)(a_p + (u32)gs[pp] * C4_ROWS + lane * 4);
                s16[pp] = *(const u16*)(b_p + (u32)gs[pp] * 64 + lane * 2);
                if constexpr (IS_S) n4[pp] = (n_p[(u32)gs[pp] * 16 + (lane >> 1)] >> ((lane & 1) * 4)) & 15u;
            }
            u32x2 ev[4][4];
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) if (pp < ng) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u32 idx = (a4[pp] >> (j * 8)) & 255u;
                    if constexpr (IS_S) idx |= ((n4[pp] >> j) & 1u) << 8;
                    ev[pp][j] = bk_lds[idx];
                }
            }
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) if (pp < ng) {
                const u32 m = ms[pp];
                const int bit0 = (gs[pp] & 7) * 4;
                f32 xk[4];
                xk[0] = (m & 1) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 0)) : 0.0f;
                xk[1] = (m & 2) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 1)) : 0.0f;
                xk[2] = (m & 4) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 2)) : 0.0f;
                xk[3] = (m & 8) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 3)) : 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u32 s4 = (s16[pp] >> (j * 4)) & 15u;
                    const u32 w0 = ev[pp][j].x | ((s4 & 1u) << 15) | ((s4 & 2u) << 30);
                    const u32 w1 = ev[pp][j].y | ((s4 & 4u) << 13) | ((s4 & 8u) << 28);
                    const f16x2 h0 = __builtin_bit_cast(f16x2, w0), h1 = __builtin_bit_cast(f16x2, w1);
                    b_acc[j] += (f32)h0.x * xk[0] + (f32)h0.y * xk[1] + (f32)h1.x * xk[2] + (f32)h1.y * xk[3];
                }
            }
        }
        const u32 c16 = *(const u16*)(c_p + (u32)b32 * 64 + lane * 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) sb_acc[j] += b_acc[j] * (f32)(2u * ((c16 >> (j * 4)) & 15u) + 1u);
    }
    const u64 d4 = *(const u64*)(s_p + (u32)sb * C4_ROWS + lane * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) part[wave][lane * 4 + j] = sb_acc[j] * ((f32)__builtin_bit_cast(f16, (u16)(d4 >> (j * 16))) * mult);
    barrier();
    if (wave == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = lane * 4 + j;
            f32 sum = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 16; ++wi) sum += part[wi][r];
            y[q * C4_ROWS + r] = sum;
        }
    }
}
template <int TW, class M, class XRow> DEV void x_expert2(M& m, const u8* expert, int kind, int r0, int cnt, XRow xrow, Acc<4, 4>& c, u32x2* bk_lds = nullptr) {
    const u8* w = expert + x_size(kind & 63);
    const int f2 = (kind >> 6) - 32;
    if (f2 == F_IQ3XXS || f2 == F_IQ3S) {
        const u8* bk_ptr = nullptr;
        if (bk_lds) {
            const bool is_s = f2 == F_IQ3S;
            const int n_bk = is_s ? 512 : 256;
            const u32x2* bk_g = (const u32x2*)((const u8*)MIX3 + (is_s ? 0 : GRID3_X * 8));
            for (int i = tid(); i < n_bk; i += TW * 128) bk_lds[i] = bk_g[i];
            barrier();
            bk_ptr = (const u8*)bk_lds;
        }
        if (f2 == F_IQ3XXS) gemm<MIXED + 100, TW, 4, 4, 4, 64>(m, w, bk_ptr, I, r0, L, cnt, xrow, c);
        else gemm<MIXED + 101, TW, 4, 4, 4, 64>(m, w, bk_ptr, I, r0, L, cnt, xrow, c);
        return;
    }
#ifdef MORE
    if (x_mx(kind >> 6)) { gemm<MX4C, TW, 4, 4, 4, 64>(m, w, w + W_NIB, I, r0, L, cnt, xrow, c); return; }
#endif
    x_pick(kind >> 6, [&](auto f) { gemm<MIXED + decltype(f)::FMT, TW, 4, 4, 4, 64>(m, w, 0, I, r0, L, cnt, xrow, c); });
}
