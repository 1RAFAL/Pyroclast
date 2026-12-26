// Pyroclast GPU kernels for Hy4.1 flash (hy_v4_flash) on RDNA 2, 3 and 4 (wave32).
//
// Decode kernels (d_*) run one token at a time, FP32 throughout, and are queued ahead of the GPU.
// Norms, hyper-connections, Engram, routing, Q8 projections, Q4_K/Q6_K routed experts and the BF16 head are here.
// Attention and the pooled indexer follow in the same file.
#include "gemv.h"

static constexpr int H = 3072, STREAMS = 4, WIDE = STREAMS * H;
static constexpr int LAT = 1536, XM = 1536;              // routed expert input/output latent and middle width
static constexpr int EXPERTS = 512, KX = 16;
static constexpr int E_HEADS = 16, E_ROW = 96, E_DIM = E_HEADS * E_ROW;
static constexpr f32 NORM_EPS = 1e-5f, HC_EPS = 1e-6f, HC_MAG = 2.0f, ENGRAM_EPS = 1.1920929e-7f;
static constexpr f32 NORM_CLAMP = 6.103515625e-5f, EXPERT_SCALE = 3.998f, CLAMP = 10.0f;

// ================================================================ norms and hyper-connections
struct RmsArgs { const f32* x; const f32* w; f32* y; i32 n, rows; f32 eps; };
KERNEL WG(256) void d_rms_norm(RmsArgs a) {
    LDS f32 sums[8];
    const int t = gid(), l = tid();
    if (t >= a.rows) return;
    const f32* x = a.x + (i64)t * a.n;
    f32* y = a.y + (i64)t * a.n;
    f32 ss = 0;
    for (int i = l; i < a.n; i += 256) { const f32 v = x[i]; ss += v * v; }
    ss = lane_sum<32>(ss);
    if ((l & 31) == 0) sums[l >> 5] = ss;
    barrier();
    f32 tot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sums[i];
    const f32 r = rsqrt(tot / (f32)a.n + a.eps);
    for (int i = l; i < a.n; i += 256) y[i] = x[i] * r * (a.w ? a.w[i] : 1.0f);
}

// post norm of a half layer's result, added to the four streams (hc_post with the identity comb).
struct SandwichArgs { const f32* x; const f32* w; f32* st; const f32* post; i32 n, t; };
KERNEL WG(256) void d_sandwich(SandwichArgs a) {
    LDS f32 sums[8];
    const int l = tid(), t = gid();
    if (t >= a.t) return;
    const f32* x = a.x + (i64)t * a.n;
    f32* st = a.st + (i64)t * WIDE;
    f32 ss = 0;
    for (int i = l; i < a.n; i += 256) { const f32 v = x[i]; ss += v * v; }
    ss = lane_sum<32>(ss);
    if ((l & 31) == 0) sums[l >> 5] = ss;
    barrier();
    f32 tot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sums[i];
    const f32 r = rsqrt(tot / (f32)a.n + NORM_EPS);
    for (int i = l; i < a.n; i += 256) {
        const f32 v = x[i] * r * a.w[i];
#pragma unroll
        for (int j = 0; j < STREAMS; ++j) st[j * a.n + i] += v * a.post[j];
    }
}

// hc_pre: cur = sum_j h_j * pre_j; mix = [pre(4), post(4)]. `fn` is 8 rows of WIDE.
struct IhcPreArgs { const f32* h; const f32* fn; const f32* scale; const f32* base; f32* cur; f32* mix; i32 n, t; };
KERNEL WG(256) void d_ihc_pre(IhcPreArgs a) {
    LDS f32 red[9][8];
    LDS f32 tot[9];
    LDS f32 pre[4], post[4];
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    const f32* h = a.h + (i64)t * WIDE;
    f32 m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    f32 ss = 0;
    for (int i = l; i < a.n; i += 256) {
        const f32 s0 = h[i], s1 = h[a.n + i], s2 = h[2 * a.n + i], s3 = h[3 * a.n + i];
        ss += (s0 * s0 + s1 * s1) + (s2 * s2 + s3 * s3);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const f32* wr = a.fn + (i64)r * WIDE + i;
            m[r] += (wr[0] * s0 + wr[a.n] * s1) + (wr[2 * a.n] * s2 + wr[3 * a.n] * s3);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const f32 z = lane_sum<32>(m[r]);
        if (lane == 0) red[r][wave] = z;
    }
    ss = lane_sum<32>(ss);
    if (lane == 0) red[8][wave] = ss;
    barrier();
    if (l < 9) {
        f32 z = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) z += red[l][w];
        tot[l] = z;
    }
    barrier();
    if (l < 8) {
        const f32 r = rsqrt(tot[8] / (f32)WIDE + NORM_EPS);
        const f32 s = sigmoid(tot[l] * r * a.scale[l < 4 ? 0 : 1] + a.base[l]);
        if (l < 4) { pre[l] = s + HC_EPS; a.mix[(i64)t * 8 + l] = pre[l]; }
        else { post[l - 4] = s * HC_MAG + HC_EPS; a.mix[(i64)t * 8 + l] = post[l - 4]; }
    }
    barrier();
    f32* cur = a.cur + (i64)t * a.n;
    for (int i = l; i < a.n; i += 256) {
        cur[i] = (h[i] * pre[0] + h[a.n + i] * pre[1]) + (h[2 * a.n + i] * pre[2] + h[3 * a.n + i] * pre[3]);
    }
}

struct IhcPostArgs { f32* st; const f32* cur; const f32* post; i32 n, t; };
KERNEL WG(256) void d_ihc_post(IhcPostArgs a) {
    const int l = tid(), t = gid();
    if (t >= a.t) return;
    f32* st = a.st + (i64)t * WIDE;
    const f32* cur = a.cur + (i64)t * a.n;
    const f32 p0 = a.post[0], p1 = a.post[1], p2 = a.post[2], p3 = a.post[3];
    for (int i = l; i < a.n; i += 256) {
        const f32 c = cur[i];
        st[i] += c * p0; st[a.n + i] += c * p1; st[2 * a.n + i] += c * p2; st[3 * a.n + i] += c * p3;
    }
}

// hc_head: 4 mixes, one output stream. `fn` is 4 rows of WIDE.
struct IhcHeadArgs { const f32* h; const f32* fn; const f32* scale; const f32* base; f32* y; i32 n, t; };
KERNEL WG(256) void d_ihc_head(IhcHeadArgs a) {
    LDS f32 red[5][8];
    LDS f32 tot[5];
    LDS f32 pre[4];
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    const f32* h = a.h + (i64)t * WIDE;
    f32 m[4] = {0, 0, 0, 0};
    f32 ss = 0;
    for (int i = l; i < a.n; i += 256) {
        const f32 s0 = h[i], s1 = h[a.n + i], s2 = h[2 * a.n + i], s3 = h[3 * a.n + i];
        ss += (s0 * s0 + s1 * s1) + (s2 * s2 + s3 * s3);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const f32* wr = a.fn + (i64)r * WIDE + i;
            m[r] += (wr[0] * s0 + wr[a.n] * s1) + (wr[2 * a.n] * s2 + wr[3 * a.n] * s3);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const f32 z = lane_sum<32>(m[r]);
        if (lane == 0) red[r][wave] = z;
    }
    ss = lane_sum<32>(ss);
    if (lane == 0) red[4][wave] = ss;
    barrier();
    if (l < 5) {
        f32 z = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) z += red[l][w];
        tot[l] = z;
    }
    barrier();
    if (l < 4) {
        const f32 r = rsqrt(tot[4] / (f32)WIDE + NORM_EPS);
        pre[l] = sigmoid(tot[l] * r * a.scale[0] + a.base[l]) + HC_EPS;
    }
    barrier();
    f32* y = a.y + (i64)t * a.n;
    for (int i = l; i < a.n; i += 256) {
        y[i] = (h[i] * pre[0] + h[a.n + i] * pre[1]) + (h[2 * a.n + i] * pre[2] + h[3 * a.n + i] * pre[3]);
    }
}

// ================================================================ Engram
// One F8 E4M3 byte: subnormals below 2^-6 use the same steps, and a sign bit turns the result negative (including -0).
DEV f32 e4m3(u32 b) {
    const u32 a = b & 127;
    const f32 v = a < 8 ? (f32)a * (1.0f / 512.0f) : as_f32((a << 20) + 0x3C000000u);
    return b & 128 ? -v : v;
}

// The layer's 16 columns x 96 rows, decoded, RMS-normalized per head (eps 1.1920929e-7), scaled by lookup_norm and valid.
struct EngramNormArgs { const u8* rows; const f32* norm; const f32* valid; f32* y; i32 t, row_stride; };
KERNEL WG(256) void d_engram_norm(EngramNormArgs a) {
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    const u8* src = a.rows + (i64)t * a.row_stride;
    f32* dst = a.y + (i64)t * E_DIM;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        const int c = wave * 2 + cc;
        const u8* r = src + c * E_ROW;
        const int i = lane * 3;
        const f32 v0 = e4m3(r[i]), v1 = e4m3(r[i + 1]), v2 = e4m3(r[i + 2]);
        const f32 ss = lane_sum<32>(v0 * v0 + v1 * v1 + v2 * v2);
        const f32 rr = rsqrt(ss * (1.0f / E_ROW) + ENGRAM_EPS);
        const f32 m = a.valid[(i64)t * E_HEADS + c];
        f32* o = dst + c * E_ROW + i;
        const f32* w = a.norm + c * E_ROW + i;
        o[0] = v0 * rr * w[0] * m; o[1] = v1 * rr * w[1] * m; o[2] = v2 * rr * w[2] * m;
    }
}

// Apply one layer's Engram delta to the four streams: kv holds 5*H values (4 keys, 1 value) with bias added.
struct EngramDeltaArgs { f32* st; const f32* kv; const f32* gate; const f32* pre_gamma; const f32* hc_scale; const f32* valid; i32 t; };
KERNEL WG(256) void d_engram_delta(EngramDeltaArgs a) {
    LDS f32 red[3][8];
    LDS f32 tot[13];
    LDS f32 gates[4];
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    f32* st = a.st + (i64)t * WIDE;
    const f32* kv = a.kv + (i64)t * 5 * H;
#pragma unroll 1
    for (int j = 0; j < STREAMS; ++j) {
        const f32* x = st + j * H;
        const f32* k = kv + j * H;
        const f32* g = a.gate + j * H;
        f32 xx = 0, kk = 0, dot = 0;
        for (int i = l; i < H; i += 256) {
            const f32 v = x[i], q = k[i];
            xx += v * v; kk += q * q; dot += v * g[i] * q;
        }
        xx = lane_sum<32>(xx); kk = lane_sum<32>(kk); dot = lane_sum<32>(dot);
        if (lane == 0) { red[0][wave] = xx; red[1][wave] = kk; red[2][wave] = dot; }
        barrier();
        if (l < 3) {
            f32 z = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) z += red[l][w];
            tot[j * 3 + l] = z;
        }
        barrier();
    }
    {
        const f32* value = kv + STREAMS * H;
        f32 vv = 0;
        for (int i = l; i < H; i += 256) { const f32 v = value[i]; vv += v * v; }
        vv = lane_sum<32>(vv);
        if (lane == 0) red[0][wave] = vv;
        barrier();
        if (l == 0) {
            f32 z = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) z += red[0][w];
            tot[12] = z;
        }
        barrier();
    }
    if (l < 4) {
        const f32 xr = rsqrt(tot[l * 3] * (1.0f / H) + ENGRAM_EPS);
        const f32 kr = rsqrt(tot[l * 3 + 1] * (1.0f / H) + ENGRAM_EPS);
        const f32 d = tot[l * 3 + 2] * xr * kr * (1.0f / __builtin_sqrtf((f32)H));
        const f32 ad = __builtin_fabsf(d);
        const f32 mag = __builtin_sqrtf(ad > 1e-6f ? ad : 1e-6f);
        gates[l] = sigmoid(d < 0.0f ? -mag : mag);
    }
    barrier();
    f32 any = 0;
#pragma unroll
    for (int c = 0; c < E_HEADS; ++c) { const f32 m = a.valid[(i64)t * E_HEADS + c]; if (m > 0.0f) any = 1.0f; }
    const f32 vr = rsqrt(tot[12] * (1.0f / H) + ENGRAM_EPS);
    const f32* value = kv + STREAMS * H;
    for (int i = l; i < H; i += 256) {
        const f32 signal = value[i] * vr * a.pre_gamma[i];
#pragma unroll
        for (int j = 0; j < STREAMS; ++j) st[j * H + i] += any * signal * (gates[j] + a.hc_scale[j * H + i]);
    }
}

// ================================================================ routing
struct Route { u32 ids[KX]; f32 wts[KX]; };
struct RouteArgs { const f32* logits; const f32* bias; Route* route; i32 t; };
KERNEL WG(32) void d_route(RouteArgs a) {
    LDS u32 selid[KX];
    LDS f32 selp[KX];
    const int lane = tid(), t = gid();
    if (t >= a.t) return;
    const f32* logits = a.logits + (i64)t * EXPERTS;
    f32 p[16], key[16];
    u32 used = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        p[j] = sigmoid(logits[e]);
        key[j] = p[j] + a.bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bv = -__builtin_inff();
        u32 bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((used & (1u << j)) == 0) {
                const u32 id = (u32)(lane + j * 32);
                const f32 v = key[j];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
        }
        auto merge = [&](f32 ov, u32 oi) { if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } };
        merge(as_f32(xmask<1>(as_u32(bv))), xmask<1>(bi));
        merge(as_f32(xmask<2>(as_u32(bv))), xmask<2>(bi));
        merge(as_f32(xmask<4>(as_u32(bv))), xmask<4>(bi));
        merge(as_f32(xmask<8>(as_u32(bv))), xmask<8>(bi));
        merge(as_f32(swap16(as_u32(bv))), swap16(bi));
#pragma unroll
        for (int j = 0; j < 16; ++j) if (bi == (u32)(lane + j * 32)) used |= 1u << j;
        const f32 ps = sigmoid(logits[bi]);
        if (lane == 0) { selid[k] = bi; selp[k] = ps; }
        sum += ps;
    }
    barrier();
    const f32 denom = sum > NORM_CLAMP ? sum : NORM_CLAMP;
    if (lane < KX) {
        a.route[t].ids[lane] = selid[lane];
        a.route[t].wts[lane] = selp[lane] / denom * EXPERT_SCALE;
    }
}

// ================================================================ Q8 matrices
// Row-major Q8_0: [rows][k] int8, then [rows][k/16] bytes of f16 scales (one per 32 weights).
struct Q8Args { const u8* w; const u8* s; const f32* x; f32* y; i32 k, rows; f32 scale; const f32* bias; };
DEV f32 q8_warp(const u8* w, const u8* s, const f32* x, int k, int lane) {
    const int nb = k / 32;
    const f16* sc = (const f16*)s;
    f32 acc = 0;
    for (int b = 0; b < nb; ++b) acc += (f32)(i32)(i8)w[b * 32 + lane] * x[b * 32 + lane] * (f32)sc[b];
    return lane_sum<32>(acc);
}
KERNEL WG(256) void d_q8(Q8Args a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const f32 v = q8_warp(a.w + (i64)row * a.k, a.s + (i64)row * (a.k / 16), a.x, a.k, lane);
    if (lane == 0) {
        f32 y = v * a.scale;
        if (a.bias) y += a.bias[row];
        a.y[row] = y;
    }
}
struct Q8VecArgs { const u8* w; const u8* s; const f32* x; f32* y; };
KERNEL WG(256) void d_routed_down(Q8VecArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= LAT) return;
    const f32 v = q8_warp(a.w + (i64)row * H, a.s + (i64)row * (H / 16), a.x, H, lane);
    if (lane == 0) a.y[row] = v;
}
KERNEL WG(256) void d_routed_up(Q8VecArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= H) return;
    const f32 v = q8_warp(a.w + (i64)row * LAT, a.s + (i64)row * (LAT / 16), a.x, LAT, lane);
    if (lane == 0) a.y[row] = v;
}
// Shared expert and dense layer 0: two Q8 matrices' rows, unclamped silu(gate)*up.
struct Q8GluArgs { const u8* gw; const u8* gs; const u8* uw; const u8* us; const f32* x; f32* mid; i32 k, rows; };
KERNEL WG(256) void d_q8_glu(Q8GluArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const u8* gw = a.gw + (i64)row * a.k;
    const u8* uw = a.uw + (i64)row * a.k;
    const f16* gs = (const f16*)(a.gs + (i64)row * (a.k / 16));
    const f16* us = (const f16*)(a.us + (i64)row * (a.k / 16));
    f32 g = 0, u = 0;
    const int nb = a.k / 32;
    for (int b = 0; b < nb; ++b) {
        const f32 xx = a.x[b * 32 + lane];
        const int at = b * 32 + lane;
        g += (f32)(i32)(i8)gw[at] * xx * (f32)gs[b];
        u += (f32)(i32)(i8)uw[at] * xx * (f32)us[b];
    }
    g = lane_sum<32>(g); u = lane_sum<32>(u);
    if (lane == 0) a.mid[row] = silu(g) * u;
}
struct EngramKvArgs { const u8* w; const u8* s; const f32* r; const f32* bias; f32* kv; };
KERNEL WG(256) void d_engram_kv(EngramKvArgs a) {
    Q8Args b = {a.w, a.s, a.r, a.kv, E_DIM, 5 * H, 1.0f, a.bias};
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= b.rows) return;
    const f32 v = q8_warp(b.w + (i64)row * b.k, b.s + (i64)row * (b.k / 16), b.x, b.k, lane);
    if (lane == 0) a.kv[row] = v + a.bias[row];
}

// ================================================================ routed K-quant experts (Q4_K gate/up, Q4_K or Q6_K down)
static constexpr i64 X1 = 2 * (i64)XM * LAT;
static constexpr i64 X2 = (i64)LAT * XM;
DEV constexpr u32 kq_size(u32 bits, u32 n) { return n / 2 + n / 16 + n / 64 + n / 8 * (bits - 4); }

// A matrix of N weights in a K format, tiled as src/qwen4/model.rs lays experts out. `ext` is unused (no mixed formats here).
template <int BITS, int K, int NW, i64 N, class Fin> DEV void tilek(const u8* w, const f32* x, int r0, Fin fin) {
    constexpr int STEPS = K / 64 / NW;
    static_assert(STEPS * 64 <= 256);
    LDS f32 part[NW][64];
    KParts p = kq_parts(w, N);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f16x2 sup[4];
    f32 acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < 4; ++r) sup[r] = ((const f16x2*)p.sup)[(r0 + r * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8)];
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int b = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x4 v[4];
        u32 sc[4], e0[4], e1[4];
        f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = ((const u32x4*)p.low)[b + r * 32];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = p.sc[b + r * 32];
            if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b + r * 32]; e0[r] = e.x; e1[r] = e.y; }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
        f32 xs[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            f32 d[2] = {0, 0};
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 q = kq_codes<BITS>(v[r][i], e0[r], e1[r], i, h);
                    const f32x4 y = xv[h * 4 + i];
                    d[h] += (f32)(q & 255) * y.x; d[h] += (f32)(q >> 8 & 255) * y.y; d[h] += (f32)(q >> 16 & 255) * y.z; d[h] += (f32)(q >> 24) * y.w;
                }
            const KScale ks = kq_scale<BITS>(sc[r], sup[r]);
            if constexpr (BITS == 6) acc[r] += (d[0] - 32.0f * xs[0]) * ks.a0 + (d[1] - 32.0f * xs[1]) * ks.a1;
            else acc[r] += (d[0] + d[1]) * ks.a0 - (xs[0] + xs[1]) * ks.c0;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[r]); if (sub == 0) part[wave][r * 16 + row] = v; }
    barrier();
    fin([&](int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][r];
        return v;
    });
}

struct Expert1Args { const u8* w; const f32* x; f32* mid; i32 kind; };
KERNEL WG(192) void d_expert1(Expert1Args a) {
    const int grp = gid(), l = tid();
    const i64 up_at = a.kind == 2 ? kq_size(6, X2) : kq_size(4, X2);
    const u8* w = a.w + up_at;
    const auto out = [&](auto sum) {
        if (l < 32) {
            f32 g = sum(l);
            f32 u = sum(32 + l);
            g = g < CLAMP ? g : CLAMP;
            u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
            a.mid[grp * 32 + l] = silu(g) * u;
        }
    };
    tilek<4, LAT, LAT / 256, X1>(w, a.x, grp * 64, out);
}

struct Expert2Args { const u8* w; const f32* mid; f32* y; i32 kind; };
KERNEL WG(192) void d_expert2(Expert2Args a) {
    const int grp = gid(), l = tid();
    const auto out = [&](auto sum) { if (l < 64) a.y[grp * 64 + l] = sum(l); };
    if (a.kind == 2) tilek<6, XM, XM / 256, X2>(a.w, a.mid, grp * 64, out);
    else tilek<4, XM, XM / 256, X2>(a.w, a.mid, grp * 64, out);
}

// ================================================================ BF16 output head
struct HeadArgs { const u16* w; const f32* x; f32* y; i32 k, rows; f32 scale; };
KERNEL WG(256) void d_head_bf16(HeadArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const u16* wr = a.w + (i64)row * a.k;
    f32 acc = 0;
    for (int j = lane; j < a.k; j += 32) acc += as_f32((u32)wr[j] << 16) * a.x[j];
    acc = lane_sum<32>(acc);
    if (lane == 0) a.y[row] = acc * a.scale;
}
