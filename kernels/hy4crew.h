// One launch for all that a layer of Hy4.1 flash does for one token.
//
// A layer has some thirty small steps. As launches of their own each of them empties the card and fills it again, and together that takes
// longer than the matrices themselves. Here the threads stay on the card: one workgroup of 1024 on every WGP, and between two steps that
// depend on each other all groups meet (0.6 us). What does not depend on each other shares a step, so the large matrices hide the small work.
//
// Other work may be on the card at the same time, a copy or what the screen shows, and a group that finds no room comes late. So the crew is
// whoever has arrived when nobody new has come for a moment: they divide the work, and who comes later goes home at once.
//
// Every wait ends by the card's clock, and then the streams become NaN, which ends the answer with an error: a card that waits for two seconds
// makes Windows restart its driver.
#pragma once
#define CREW_AB
#define LAYER_BYTES 1912
#define ARGS_BYTES 200

constexpr int CREW = 1024, CREW_RING = 64, CREW_WORDS = 128, HAULS = 8;
// The words of a launch: how many meetings were attended, whether to stop, two counts of rows, who has come, how many are the crew; then what the hauling group has to do and has done.
enum { MEET_HERE, MEET_QUIT, MEET_ROWS, MEET_LAST, MEET_JOIN, MEET_CREW, HAUL_LIST, HAUL_NEXT, HAUL_STOP, MEET_PART, HAUL_IDS = 16, HAUL_FROM = HAUL_IDS + HAULS, HAUL_DONE = HAUL_FROM + HAULS, MEET_TAKEN = HAUL_DONE + HAULS,
       MEET_HOT = 64, HOT_LIST };                               // how many of the token's experts are here, and which of its KX they are
#ifndef DONE_TICKS
#define DONE_TICKS 160000000u
#endif
constexpr u32 PAUSE = 300u, DONE_IN = DONE_TICKS;              // ticks of 10 ns: so long nobody new has come, and for everything
constexpr u32 CLOSED = 1u << 31;

// The thread's number, as something the compiler cannot know in advance. Otherwise it works out the addresses of all steps before the first and
// keeps them in registers, of which there are not enough.
DEV int here() { u32 t = tid(); __asm__ volatile("" : "+v"(t)); return (int)t; }

// Rows of matrices times a vector, in portions of `each` rows, and of one of `segs` parts of their columns where rows are very long: then y has
// a number for each part, and who reads it adds them up. `kind`: what the weights are and where the results go.
// ROW_COUNT: the wave that finishes the last of all such rows of a step does at once what needs them, while the others go on.
enum { ROW_F32 = 1, ROW_GLU = 2, ROW_INDEX = 4, ROW_COUNT = 8 };
struct RowJob { const u8* w; const u8* s; const u8* w2; const u8* s2; const f32* x; f32* y; const f32* add; f32 scale; i32 k, rows, kind, each, segs, portions, cols; };
struct HcHalf { const f32* fn; const f32* scale; const f32* base; const f32* norm; };
// What does not change from token to token. graph.rs fills it in; the order of the fields is the same there.
struct FrontLayer {
    RowJob up, first[6], second[4], output, third[3], down;
    HcHalf attn, ffn;
    const f32 *before_norm, *post_norm, *q_norm, *kv_norm, *k_norm, *ape, *pool_norm, *sinks, *expert_bias;
    const u8 *kw, *ks, *vw, *vs;
    const double* turns;
    f32 *st, *xn, *xl, *mix1, *mix2, *lat_out, *routed, *expert_out, *qr_raw, *qr, *qraw, *qcur, *kvraw, *lat, *gate, *attn_out, *ik_raw, *ik, *iq, *iw, *scores, *logits, *latf, *now;
    u8* route;
    u32* cells;
    const u32* pools;
    const f32* mask;
    const i32 *pool_pos, *table;
    const f32 *was, *next;
    f32* bias;
    f32 *now_parts, *logits_parts, *lat_parts;                  // what comes in parts
    f32 *mid, *sums;                                            // the experts between their two matrices, and what each wave gave for a tile
    u32* tiles;                                                 // how many waves are done with it
    i32 heads, sparse, kind;
};
static_assert(sizeof(RowJob) == 88 && sizeof(FrontLayer) == LAYER_BYTES);          // as in front.rs
struct FrontArgs {
    const FrontLayer* f;
    u32* meet;                                                  // for each of CREW_RING launches in turns the words above
    u64* clock;                                                 // the time of every meeting, or null
    u8 *kv, *idx, *pool;                                        // where this layer's part of the chat begins
    const f32* cpu; const volatile u32* flag;                   // the processor's part of the layer before
    u8 *mail, *hint;
    u32 turn, todo, seq, before;                                // `todo`: 1 the end of the layer before, 2 attention, 4 the choice of experts and the shared one, 8 the experts
    i32 pos, start, p[3], mrope, new_pool;
    u32 tail[4];
    f32 cpu_us, gpu_us, begin_us;
    u32 size, hauls, sure;                                      // bytes of an expert; how many to haul at most, and how many of them the processor leaves alone
    const u8 *arena, *ram; u8* hauled;
    u64* marks;
};
#define MARK(i) if (marks && here() == 0) marks[i] = __builtin_readsteadycounter();


// Settings and the layer's table do not change during a launch, so they come through the scalar cache. And they are read again in every step:
// what the compiler loads only once it keeps, and then there are no registers left for the work.
#define CONSTANT __attribute__((address_space(4)))
template <class T> DEV const T& fresh(u64 at) { __asm__ volatile("" : "+s"(at)); return *(const T*)(const CONSTANT T*)at; }
DEV const FrontLayer& layer_of(const FrontArgs& a) { return *(const FrontLayer*)(const CONSTANT FrontLayer*)(u64)a.f; }

static_assert(sizeof(FrontArgs) == ARGS_BYTES);
// Something does not go on: the streams become NaN, and the processor gets a letter that asks for nothing, so that nobody waits for anybody.
DEV void front_quit(const FrontArgs& a) {
    for (int i = 0; i < WIDE; i += 64) layer_of(a).st[i] = __builtin_nanf("");
    ((RouteS*)layer_of(a).route)->n_cold = 0;
    if (!(a.todo & 4)) return;
    MailH* mail = (MailH*)a.mail;
    for (int k = 0; k < KX; ++k) { mail->ids[k] = k; mail->wts[k] = 0; mail->slots[k] = 0; }
    mail->n_cold = 0; mail->batch = 1;
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(&mail->seq, a.seq);
}
// Every fourth WGP of a shader array: groups there get the last numbers. Each array reads memory through a cache of its own, so those who do
// something else than the others must be spread evenly over the arrays.
DEV u32 fourth() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return (__builtin_amdgcn_s_getreg(23 | 10 << 6 | 3 << 11) & 3) == 3;                // HW_ID1: the WGP's number in its array
#else
    return 0;
#endif
}
// A group joins the crew: its number in it, how many they are (0: too late) and how many of them are the fourths.
DEV u32 join(u32* m, u32 all, u32& crew, u32& fourths) {
    constexpr u32 HALF = 12, MASK = (1u << HALF) - 1;
    const u32 f = fourth(), was = __atomic_fetch_add(m + MEET_JOIN, 1u + (f << HALF), __ATOMIC_RELAXED);
    crew = fourths = 0;
    if (was >= CLOSED) return 0;
    u32 sum = 0;
    if (was & MASK) while (!(sum = __atomic_fetch_add(m + MEET_CREW, 0u, __ATOMIC_RELAXED))) __builtin_amdgcn_s_sleep(1);      // the first one always closes
    else {
        u32 had = 1;
        for (u64 last = __builtin_readsteadycounter(); had < all;) {
            __builtin_amdgcn_s_sleep(1);
            const u32 n = __atomic_fetch_add(m + MEET_JOIN, 0u, __ATOMIC_RELAXED) & MASK;
            const u64 now = __builtin_readsteadycounter();
            if (n != had) { had = n; last = now; } else if (now - last > PAUSE) break;
        }
        sum = __atomic_fetch_or(m + MEET_JOIN, CLOSED, __ATOMIC_RELAXED);
        __atomic_fetch_add(m + MEET_CREW, sum, __ATOMIC_RELAXED);
    }
    crew = sum & MASK; fourths = sum >> HALF;
    return f ? crew - fourths + (was >> HALF) : (was & MASK) - (was >> HALF);
}
// So many groups wait for each other; what each wrote before is there for all afterwards. False: stop. `word`: where they count, `goal`: how far.
__attribute__((device, always_inline)) static bool gather(const FrontArgs& a, bool* on, int word, u32& goal, u32 groups, bool first, int& tick, u64 from) {
    u32* const m = a.meet + a.turn * CREW_WORDS;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    goal += groups;
    if (here() == 0) {
        __atomic_fetch_add(m + word, 1u, __ATOMIC_RELAXED);
        bool go = true;
        while (go && (i32)(__atomic_fetch_add(m + word, 0u, __ATOMIC_RELAXED) - goal) < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (__atomic_fetch_add(m + MEET_QUIT, 0u, __ATOMIC_RELAXED)) go = false;
            else if (__builtin_readsteadycounter() - from > DONE_IN) { __atomic_fetch_add(m + MEET_QUIT, 1u, __ATOMIC_RELAXED); go = false; }
        }
        *on = go;
        if (a.clock && first) a.clock[tick] = __builtin_readsteadycounter();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    ++tick;
    return *on;
}

// ---------------------------------------------------------------- rows
// Where a row begins to be read: after a meeting all waves start at the same moment, and if all read the same columns, their addresses are so
// regular that only a few of the card's memory channels have work. So every row has a beginning of its own and goes round.
DEV int row_from(int row, int n) { return (row & 7) * (n >> 3); }
DEV int step_of(int i, int from, int n) { const int e = i + from; return i < n ? (e < n ? e : e - n) : 0; }
DEV f32 f32_line(const f32* w, const f32* xp, int k, int row) {
    const int n = k / 128, lane = here() & 31, from = row_from(row, n);
    f32 v = 0;
#pragma unroll 1
    for (int i = 0; i < n; i += 8) {
        f32x4 q[8], x[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) { const int e = step_of(i + c, from, n) * 32 + lane; q[c] = ((const f32x4*)w)[e]; x[c] = ((const f32x4*)xp)[e]; }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            f32 d = q[c].x * x[c].x;
            d = __builtin_fmaf(q[c].y, x[c].y, d); d = __builtin_fmaf(q[c].z, x[c].z, d); d = __builtin_fmaf(q[c].w, x[c].w, d);
            v += i + c < n ? d : 0.0f;
        }
    }
    return lane_sum<32>(v);
}
// The first `waves` portions belong to the waves with those numbers, `me`; who has none (-1) takes what is left.
// All rows of `n` jobs, with the next loads always on their way while this is calculated: two lines and N steps of 128 columns each time. Without
// that all waves wait for the memory at the same time, and then the memory for all of them. `goal` rows are counted at `count`, then comes `last`.
#ifndef SPAN
#define SPAN 4
#endif
#ifndef BACK
#define BACK SPAN                                            // the same for those who read the gate in the background
#endif
// Number i of a product that came in PARTS parts of its columns.
constexpr int PARTS = 3;
DEV f32 whole(const f32* p, int i) { return (p[i * PARTS] + p[i * PARTS + 1]) + p[i * PARTS + 2]; }
struct RowAt { const u8 *w, *w2, *s, *s2; const f32* x; f32* y; const f32* add; f32 scale; i32 k, kind, each, segs, first, seg, cols; };   // `cols`: columns of a part
template <int N> struct RowLoad { u32 q[2][N]; f16 sc[2][N]; f32x4 x[N]; };
DEV bool row_at(const RowJob* jobs, int n, int at, RowAt& p) {
    int i = 0;
#pragma unroll 1
    for (; i < n; ++i) { const int all = jobs[i].portions; if (at < all) break; at -= all; }
    if (i == n) return false;
    const RowJob& j = jobs[i];
    const int q = (int)((u32)at * (j.segs == 1 ? 65536u : j.segs == 2 ? 32768u : j.segs == 3 ? 21846u : 16384u) >> 16), seg = at - q * j.segs;   // at / segs, for up to 32768 portions
    p = {j.w, j.w2, j.s, j.s2, j.x, j.y, j.add, j.scale, j.k, j.kind, j.each, j.segs, q * j.each, seg, j.cols};
    return true;
}
template <int N> DEV void row_load(RowLoad<N>& b, const RowAt& p, int done, int i, int lane) {
    const int row = p.first + done, steps = p.cols / 128, from = row_from(row + p.seg, steps);
    const bool glu = p.kind & ROW_GLU;
    const i64 w = (i64)row * p.k + p.seg * p.cols, s = (i64)row * (p.k / 16) + p.seg * (p.cols / 16);
    const u8 *w0 = p.w + w, *w1 = glu ? p.w2 + w : w0 + p.k, *s0 = p.s + s, *s1 = glu ? p.s2 + s : s0 + p.k / 16;
    const f32* x = p.x + p.seg * p.cols;
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const int e = step_of(i + c, from, steps);
        b.q[0][c] = ((const u32*)w0)[e * 32 + lane]; b.q[1][c] = ((const u32*)w1)[e * 32 + lane];
        b.sc[0][c] = ((const f16*)s0)[e * 4 + (lane >> 3)]; b.sc[1][c] = ((const f16*)s1)[e * 4 + (lane >> 3)];
        b.x[c] = ((const f32x4*)x)[e * 32 + lane];
    }
}
template <int N = SPAN, class F> DEV void rows_ahead(const FrontArgs& a, const RowJob* jobs, int n, int me, int waves, u32* taken, u32* count, u32 goal, F last) {
    const int lane = here() & 31;
    RowAt p;
    const auto take = [&] { u32 v = 0; if (lane == 0) v = __atomic_fetch_add(taken, 1u, __ATOMIC_RELAXED); return v; };
    if (!row_at(jobs, n, me < 0 ? (int)__builtin_amdgcn_readfirstlane(take()) + waves : __builtin_amdgcn_readfirstlane(me), p)) return;
    u32 next = take();
    int done = 0, i = 0;
    f32 v[2] = {0, 0};
    RowLoad<N> b;
    if (!(p.kind & ROW_F32)) row_load(b, p, 0, 0, lane);
#pragma unroll 1
    for (;;) {
        const bool plain = p.kind & ROW_F32, one = p.kind & (ROW_F32 | ROW_GLU), line = plain || i + N >= p.cols / 128, portion = line && done + (one ? 1 : 2) >= p.each;
        RowAt p2 = p;
        int done2 = done, i2 = i + N;
        bool more = true;
        if (line) { i2 = 0; done2 += one ? 1 : 2; }
        if (portion) { done2 = 0; more = row_at(jobs, n, (int)__builtin_amdgcn_readfirstlane(next) + waves, p2); if (more) next = take(); }
        RowLoad<N> c;
        if (more && !(p2.kind & ROW_F32)) row_load(c, p2, done2, i2, lane);
        if (plain) v[0] = f32_line((const f32*)p.w + (i64)(p.first + done) * p.k + p.seg * p.cols, p.x + p.seg * p.cols, p.cols, p.first + done + p.seg);
        else {
#pragma unroll
            for (int q = 0; q < N; ++q) if (i + q < p.cols / 128) { v[0] = __builtin_fmaf(dot4_q8(b.q[0][q], b.x[q]), (f32)b.sc[0][q], v[0]); v[1] = __builtin_fmaf(dot4_q8(b.q[1][q], b.x[q]), (f32)b.sc[1][q], v[1]); }
            if (line) { v[0] = lane_sum<32>(v[0]); v[1] = lane_sum<32>(v[1]); if (p.kind & ROW_GLU) v[0] = silu(v[0]) * v[1]; }
        }
        if (line) {
            const int row = p.first + done;
            if (lane == 0)
#pragma unroll
                for (int r = 0; r < 2; ++r) if (r == 0 || !one) {
                    const f32 z = v[r] * p.scale + (p.add && p.seg == 0 ? p.add[row + r] : 0.0f);
                    if (p.kind & ROW_INDEX) idx_row(a.idx, a.pos)[(i64)p.y + row + r] = (f16)z;
                    else p.y[(row + r) * p.segs + p.seg] = z;
                }
            v[0] = v[1] = 0;
        }
        if (portion && p.kind & ROW_COUNT) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            u32 had = 0;
            if (lane == 0) had = __atomic_fetch_add(count, (u32)p.each, __ATOMIC_RELAXED);
            if (__builtin_amdgcn_readfirstlane(had) + p.each == goal * p.segs) { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); last(); }
        }
        if (!more) return;
        b = c; p = p2; done = done2; i = i2;
    }
}

// ---------------------------------------------------------------- norms and streams, one group
struct StreamLds { f32 red[18][CREW / 32], tot[18]; };
DEV f32 of_waves(const f32* red) {
    f32 v = 0;
#pragma unroll
    for (int i = 0; i < CREW / 32; ++i) v += red[i];
    return v;
}
DEV f32 crew_sum(f32* red, f32 v) {
    v = lane_sum<32>(v);
    if ((here() & 31) == 0) red[here() >> 5] = v;
    barrier();
    v = of_waves(red);
    barrier();
    return v;
}
// With `x`: what a half layer gave goes into the four streams (d_sandwich). Then up to two halves take their input from them (d_ihc_pre and
// the norm): `h` to y and `mix`, `h2` to y2.
DEV void streams(StreamLds& s, f32* st, const f32* x, int segs, const f32* w, const f32* post, const HcHalf* h, f32* y, f32* mix, const HcHalf* h2, f32* y2, u64* marks) {
    MARK(0)
    const int l = here(), lane = l & 31, wave = l >> 5;
    constexpr int T = H / CREW;
    f32 v[T][4];
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) v[i][c] = st[c * H + l + i * CREW];
    // everything small is asked for at once: each lies on a page of its own, and the first look at a page takes long
    f32 n1[T], n2[T], base = 0, scale = 0;
#pragma unroll
    for (int i = 0; i < T; ++i) { n1[i] = h ? h->norm[l + i * CREW] : 0.0f; n2[i] = h2 ? h2->norm[l + i * CREW] : 0.0f; }
    if (l < 16) { const HcHalf* q = l < 8 ? h : h2; if (q) { base = q->base[l & 7]; scale = q->scale[(l & 7) < 4 ? 0 : 1]; } }
    if (x) {
        f32 xv[T], wv[T], ss = 0;
#pragma unroll
        for (int i = 0; i < T; ++i) {
            const int e = (l + i * CREW) * segs;
            xv[i] = x[e]; wv[i] = w[l + i * CREW];
            if (segs > 1) xv[i] += x[e + 1];
            if (segs > 2) xv[i] += x[e + 2] + x[e + 3];
        }
#pragma unroll
        for (int i = 0; i < T; ++i) ss += xv[i] * xv[i];
        const f32 r = rsqrt(crew_sum(s.red[0], ss) / (f32)H + NORM_EPS);
        const f32 p[4] = {post[0], post[1], post[2], post[3]};
#pragma unroll
        for (int i = 0; i < T; ++i) {
            const f32 z = xv[i] * r * wv[i];
#pragma unroll
            for (int c = 0; c < 4; ++c) { v[i][c] += z * p[c]; st[c * H + l + i * CREW] = v[i][c]; }
        }
    }
    MARK(1)
    if (!h) return;
    f32 m[2][8], ss = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) m[0][r] = m[1][r] = 0;
#pragma unroll 1
    for (int i = 0; i < T; ++i) {
        ss += (v[i][0] * v[i][0] + v[i][1] * v[i][1]) + (v[i][2] * v[i][2] + v[i][3] * v[i][3]);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (k && !h2) break;
            const f32* fn = (k ? h2 : h)->fn;
            f32 f[8][4];
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) f[r][c] = fn[(i64)r * WIDE + c * H + l + i * CREW];
#pragma unroll
            for (int r = 0; r < 8; ++r) m[k][r] += (f[r][0] * v[i][0] + f[r][1] * v[i][1]) + (f[r][2] * v[i][2] + f[r][3] * v[i][3]);
        }
    }
    MARK(2)
#pragma unroll
    for (int r = 0; r < 16; ++r) { const f32 z = lane_sum<32>(m[r >> 3][r & 7]); if (lane == 0) s.red[r][wave] = z; }
    ss = lane_sum<32>(ss);
    if (lane == 0) s.red[16][wave] = ss;
    barrier();
    if (l < 17) s.tot[l] = of_waves(s.red[l]);
    barrier();
    const f32 r = rsqrt(s.tot[16] / (f32)WIDE + NORM_EPS);
    barrier();
    if (l < 16) {
        const HcHalf* q = l < 8 ? h : h2;
        const int k = l & 7;
        if (q) {
            f32 z = sigmoid(s.tot[l] * r * scale + base);
            z = k < 4 ? z + HC_EPS : z * HC_MAG + HC_EPS;
            s.tot[l] = z;
            if (l < 8) mix[k] = z;
        }
    }
    barrier();
    MARK(3)
    f32 cur[2][T], sq[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < T; ++i) {
            cur[k][i] = (v[i][0] * s.tot[k * 8] + v[i][1] * s.tot[k * 8 + 1]) + (v[i][2] * s.tot[k * 8 + 2] + v[i][3] * s.tot[k * 8 + 3]);
            sq[k] += cur[k][i] * cur[k][i];
        }
    barrier();
#pragma unroll
    for (int k = 0; k < 2; ++k) { const f32 z = lane_sum<32>(sq[k]); if (lane == 0) s.red[k][wave] = z; }
    barrier();
    const f32 r0 = rsqrt(of_waves(s.red[0]) / (f32)H + NORM_EPS), r1 = rsqrt(of_waves(s.red[1]) / (f32)H + NORM_EPS);
#pragma unroll
    for (int i = 0; i < T; ++i) { const int e = l + i * CREW; y[e] = cur[0][i] * r0 * n1[i]; if (h2) y2[e] = cur[1][i] * r1 * n2[i]; }
    MARK(4)
}
// RMSNorm of 1024 values that came in parts.
DEV void norm1024(f32* red, const f32* x, const f32* w, f32* y) {
    const int l = here();
    const f32 v = whole(x, l), r = rsqrt(crew_sum(red, v * v) * (1.0f / CREW) + NORM_EPS);
    y[l] = v * r * w[l];
}
// The turn of pair `lane` for the token's place.
DEV Turn front_turn(const FrontArgs& a, const i32* p) {
    const int lane = here() & 31;
    return turn_at(layer_of(a).turns, lane, a.mrope ? mrope_pos_sel(p, 0, 0, 0, 0, lane) : p[0]);
}
// Two numbers of every lane, turned, to where pairs (or with M-RoPE halves) lie.
template <class O> DEV void put_turned(O* y, f32 a0, f32 a1, Turn t, int mrope) {
    const int lane = here() & 31;
    const f32 r0 = __builtin_fmaf(a0, t.c, -(a1 * t.s)), r1 = __builtin_fmaf(a1, t.c, a0 * t.s);
    if (mrope) { y[lane] = (O)r0; y[32 + lane] = (O)r1; } else { y[lane * 2] = (O)r0; y[lane * 2 + 1] = (O)r1; }
}
// The latent key of this token into the chat (d_mla_kv).
DEV void front_key(const FrontArgs& a, f32* red) {
    const int l = here();
    const f32* raw = layer_of(a).kvraw;
    f16* out = kv_row(a.kv, a.pos);
    const f32 v = l < KVR ? whole(raw, l) : 0.0f, r = rsqrt(crew_sum(red, v * v) * (1.0f / KVR) + NORM_EPS);
    if (l < KVR) out[l] = (f16)(v * r * layer_of(a).kv_norm[l]);
    if (l < 32) put_turned(out + KVR, whole(raw, KVR + l * 2), whole(raw, KVR + l * 2 + 1), front_turn(a, a.p), a.mrope);
}
// The pooled key of four rows that have become complete, by one wave (d_indexer_pool, d_pool_norm, d_rope).
DEV void front_pool(const FrontArgs& a, f32* tail) {
    const int lane = here() & 31, p = a.new_pool;
    const FrontLayer& f = layer_of(a);
    const f16* row[KPOOL];
    f32 v[4], ss = 0;
#pragma unroll
    for (int i = 0; i < KPOOL; ++i) row[i] = idx_row(a.idx, f.pools[p * KPOOL + i]);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int c = lane + q * 32;
        f32 g[4], x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { g[i] = (f32)row[i][INDEXER_KEY + c] + f.ape[INDEXER_KEY * i + c]; x[i] = (f32)row[i][c]; }
        f32 mx = g[0] > g[1] ? g[0] : g[1]; mx = g[2] > mx ? g[2] : mx; mx = g[3] > mx ? g[3] : mx;
#pragma unroll
        for (int i = 0; i < 4; ++i) g[i] = __ocml_exp_f32(g[i] - mx);
        v[q] = ((g[0] * x[0] + g[1] * x[1]) + (g[2] * x[2] + g[3] * x[3])) / ((g[0] + g[1]) + (g[2] + g[3]));
    }
    ss = lane_sum<32>((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]));
    const f32 r = rsqrt(ss * (1.0f / INDEXER_KEY) + NORM_EPS);
    f32* y = (f32*)pool_key((const f32*)a.pool, p);
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = v[q] * r * f.pool_norm[lane + q * 32];
    y[lane] = v[0]; y[lane + 32] = v[1];
    tail[lane] = v[2]; tail[lane + 32] = v[3];
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "local");
    put_turned(y + INDEXER_KEY - ROT, tail[lane * 2], tail[lane * 2 + 1], turn_at(f.turns, lane, a.mrope ? mrope_pos_sel(f.pool_pos, p, 0, 0, 0, lane) : f.pool_pos[(i64)p * 3]), a.mrope);
}
// How well the pools fit, eight at a time (d_indexer_score).
DEV void front_scores(const FrontArgs& a, int n, int me, int waves) {
    const int lane = here() & 31;
    const FrontLayer& f = layer_of(a);
    f32x4 q[INDEXER_HEADS];
    f32 w[INDEXER_HEADS];
#pragma unroll
    for (int h = 0; h < INDEXER_HEADS; ++h) { q[h] = ((const f32x4*)(f.iq + h * INDEXER_KEY))[lane]; w[h] = f.iw[h]; }
#pragma unroll 1
    for (int p = me; p < n; p += waves * 8) {
        f32x4 k[8];
        f32 m[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { const int at = p + j * waves < n ? p + j * waves : p; k[j] = ((const f32x4*)pool_key((const f32*)a.pool, at))[lane]; m[j] = f.mask ? f.mask[at] : 0.0f; }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            f32 acc = m[j];
#pragma unroll
            for (int h = 0; h < INDEXER_HEADS; ++h) {
                f32 d = q[h].x * k[j].x;
                d = __builtin_fmaf(q[h].y, k[j].y, d); d = __builtin_fmaf(q[h].z, k[j].z, d); d = __builtin_fmaf(q[h].w, k[j].w, d);
                d = lane_sum<32>(d);
                acc += (d < 0.0f ? 0.0f : d) * w[h];
            }
            if (lane == 0 && p + j * waves < n) f.scores[p + j * waves] = acc;
        }
    }
}

// ---------------------------------------------------------------- which experts
// The best N of 512 keys, by one wave: lane k gets the k-th, and its value. Ties go to the lower number.
template <int N> DEV void best_of(f32 (&key)[EXPERTS / 32], u32& id, f32& value, f32* line) {
    const int lane = here() & 31;
    f32 last = 0;
#pragma unroll 1
    for (int k = 0; k < N; ++k) {
        f32 b = key[0];
        u32 i = lane;
#pragma unroll
        for (int j = 1; j < EXPERTS / 32; ++j) if (key[j] > b) { b = key[j]; i = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi) { const f32 o = as_f32(ok); if (o > b || (o == b && oi < i)) { b = o; i = oi; } };
        merge(xmask<1>(as_u32(b)), xmask<1>(i));
        merge(xmask<2>(as_u32(b)), xmask<2>(i));
        merge(xmask<4>(as_u32(b)), xmask<4>(i));
        merge(xmask<8>(as_u32(b)), xmask<8>(i));
        merge(swap16(as_u32(b)), swap16(i));
        if (lane == k) { id = i; value = b; }
        if (line && k == KX) *line = (last + b) * 0.5f;
        last = b;
#pragma unroll
        for (int j = 0; j < EXPERTS / 32; ++j) if (i == (u32)(lane + j * 32)) key[j] = -__builtin_inff();
    }
}
// While the crew reads the matrices, the bus to the computer's memory has nothing to do. So one group of its own brings the likeliest experts that
// the card does not have: those that are complete when the choice is made are calculated here, the others by the processor as always.
constexpr u32 HAUL = 4096;
#ifndef POLL
#define POLL 4
#endif
DEV void front_haul(const FrontArgs& a, u32* m, u64 from) {
    const int lane = here() & 31;
    const auto look = [&](int i) { u32 v = 0; if (lane == 0) v = __atomic_fetch_add(m + i, 0u, __ATOMIC_RELAXED); return __builtin_amdgcn_readfirstlane(v); };
    // One thread looks whether the list is there, the others sleep at the barrier. When all 32 waves asked again and again, a group here and
    // there got no answer from the memory until this one went home.
    if (here() == 0)
        while (!__atomic_fetch_add(m + HAUL_LIST, 0u, __ATOMIC_RELAXED)) {
            __builtin_amdgcn_s_sleep(POLL);
            if (__atomic_fetch_add(m + MEET_QUIT, 0u, __ATOMIC_RELAXED) || __builtin_readsteadycounter() - from > DONE_IN) break;
        }
    barrier();
    const u32 n = look(HAUL_LIST);
    if (!n) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const u32 parts = a.size / HAUL;
#pragma unroll 1
    for (;;) {
        u32 c = 0;
        if (lane == 0) c = __atomic_fetch_add(m + HAUL_NEXT, 1u, __ATOMIC_RELAXED);
        c = __builtin_amdgcn_readfirstlane(c);
        if (c >= (n - 1) * parts || look(HAUL_STOP)) return;
        const u32 j = c / parts, p = c % parts;
        const f32x4* x = (const f32x4*)(a.ram + ((i64)m[HAUL_FROM + j] + p) * HAUL) + lane;
        f32x4* y = (f32x4*)(a.hauled + ((i64)j * parts + p) * HAUL) + lane;
        f32x4 v[HAUL / 512];
#pragma unroll
        for (u32 i = 0; i < HAUL / 512; ++i) v[i] = x[i * 32];
#pragma unroll
        for (u32 i = 0; i < HAUL / 512; ++i) y[i * 32] = v[i];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        if (lane == 0) __atomic_fetch_add(m + HAUL_DONE + j, 1u, __ATOMIC_RELAXED);
    }
}
// The guess at this layer's experts (d_look), by one wave.
DEV void front_look(const FrontArgs& a) {
    const int lane = here() & 31;
    const FrontLayer& f = layer_of(a);
    constexpr int N = EXPERTS / 32;
    f32 key[N], more[N], sum = 0, sq = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) { const int e = lane + j * 32; const f32 z = whole(f.now_parts, e); f.now[e] = z; key[j] = sigmoid(z + f.next[e]) + f.expert_bias[e]; sum += key[j]; sq += key[j] * key[j]; }
    if (f.was) {
#pragma unroll
        for (int j = 0; j < N; ++j) { const int e = lane + j * 32; more[j] = f.bias[e]; more[j] += 0.03f * (f.logits[e] - f.was[e] - more[j]); }
#pragma unroll
        for (int j = 0; j < N; ++j) f.bias[lane + j * 32] = more[j];
    }
    const f32 mean = lane_sum<32>(sum) / EXPERTS, var = lane_sum<32>(sq) / EXPERTS - mean * mean;
    u32 id = 0;
    f32 value = 0, line = 0;
    best_of<NAMED>(key, id, value, &line);
    Hint* hint = (Hint*)a.hint;
    f32 above = (value - line) / __builtin_sqrtf(var + 1e-20f);
    if (a.hauls) {
        u32* m = a.meet + a.turn * CREW_WORDS;
        const i32 at = f.table[id];
        const u32 missing = __builtin_amdgcn_ballot_w32(at < -1), rank = __builtin_popcount(missing & ((1u << lane) - 1)), n = __builtin_popcount(missing);
        if (at < -1 && rank < a.hauls) { m[HAUL_IDS + rank] = id; m[HAUL_FROM + rank] = (u32)(-2 - at); }
        if (at < -1 && rank < a.sure) above = -__builtin_inff();                                    // the processor need not fetch this one
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        if (lane == 0) __atomic_store_n(m + HAUL_LIST, (n < a.hauls ? n : a.hauls) + 1, __ATOMIC_RELAXED);
    }
    hint->ids[lane] = id; hint->above[lane] = above;
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    if (lane == 0) host_store(&hint->seq, a.before);
}
// An expert's matrices, 1536 x 1536 each, in portions of 32 rows x PART columns. Every wave has the weights of the next 64 columns on their way while
// it calculates, because all waves begin at the same moment: otherwise all would wait for the memory, and then the memory for all.
constexpr int BLOCKS16 = 2, EXPERT_ROWS = BLOCKS16 * 16, PART = 128, EXPERT_PARTS = LAT / PART, TILES = LAT / EXPERT_ROWS, EXPERT_TILES = KX * TILES * 2;
typedef f16 f16x4 __attribute__((ext_vector_type(4)));
// Four weights of a 2-bit i-quant at once, with their signs, as numbers to multiply by: 8 bits of sizes, 4 of signs.
constexpr int SIGNED = 4096;
// Behind them for the 3-bit ones, whose numbers with signs would be too many: the sizes of every group of 4, and the signs' bits of 4 numbers.
constexpr int SIZES = 768, FOURS_BYTES = (SIGNED + SIZES + 16) * 8;
DEV void signed_fours(f16x4* to) {
    if (const int l = here(); l < SIZES) {
        const u32 e = GRID3X[l];
        to[SIGNED + l] = {(f16)(f32)(e & 255u), (f16)(f32)(e >> 8 & 255u), (f16)(f32)(e >> 16 & 255u), (f16)(f32)(e >> 24)};
        if (l < 16) ((u32x2*)(to + SIGNED + SIZES))[l] = {(u32)(l & 1) << 15 | (u32)(l & 2) << 30, (u32)(l & 4) << 13 | (u32)(l & 8) << 28};
    }
#pragma unroll 1
    for (int i = here(); i < SIGNED; i += CREW) {
        f16x4 v;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int m = i >> j * 2 & 3; const f32 z = m == 0 ? 8.0f : m == 1 ? 25.0f : m == 2 ? 43.0f : 60.0f; v[j] = (f16)(i >> (8 + j) & 1 ? -z : z); }
        to[i] = v;
    }
}
struct ExpertPlace { const u8* w; const f32* x; int k, tile, part; };
template <int F> struct ExpertLoad { u32x4 low[BLOCKS16], up[BLOCKS16]; u32 sc[BLOCKS16]; f16x2 sup[BLOCKS16]; f32x4 x[8]; };
template <int F> DEV void expert_load(ExpertLoad<F>& b, const ExpertPlace& p, int step, int l) {
    const int sub = l & 1, row = (l & 31) >> 1, r0 = p.tile * EXPERT_ROWS, c = p.part * PART + step * 64;
    const int at = ((r0 >> 8) * 256 * LAT + (r0 & 255) * 64 + c * 256) / 32 + row * 2 + sub;
    const u8* s = p.w + any_sc_at<F>(XN); const u8* sup = p.w + any_sup_at<F>(XN); const u8* ext = p.w + any_ext_at<F>(XN);
#pragma unroll
    for (int r = 0; r < BLOCKS16; ++r) {
        if constexpr (any_tight(F)) { const u32x2 v = ((const u32x2*)p.w)[at + r * 32]; b.low[r] = {v.x, v.y, 0, 0}; b.sc[r] = any_squeezed(F) ? 0u : (u32)((const u16*)s)[at + r * 32]; }
        else { b.low[r] = ((const u32x4*)p.w)[at + r * 32]; b.sc[r] = any_sc<F>(s, sup, at + r * 32); }
        b.up[r] = any_ext<F>(ext + (i64)(at + r * 32) * any_extra(F));
        b.sup[r] = any_two<F>(sup, (r0 + r * 16 + row) * (LAT / 256) + (c >> 8));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) b.x[i] = ((const f32x4*)(p.x + c + sub * 32))[i];
}
template <int F> DEV void expert_use(const ExpertLoad<F>& b, f32 (&acc)[BLOCKS16], const f16x4* fours) {
    if constexpr (any_fours(F)) {
        const f16x4* sizes = fours + SIGNED;
        const u32x2* minus = (const u32x2*)(sizes + SIZES);
#pragma unroll
        for (int r = 0; r < BLOCKS16; ++r) {
            const u32 more = b.up[r].x, high = b.sc[r], signs = any_squeezed(F) ? any_signs(more) : more;
            f32 q = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 e = (b.low[r][i >> 2] >> (i & 3) * 8 & 255u) + (F == A_IQ3U ? GRID3_X : (high >> i & 1u) << 8);
                const u32x2 v = __builtin_bit_cast(u32x2, sizes[e]) ^ minus[signs >> i * 4 & 15u];
                const f16x4 w = __builtin_bit_cast(f16x4, v);
                q = __builtin_fmaf((f32)w.x, b.x[i].x, q); q = __builtin_fmaf((f32)w.y, b.x[i].y, q); q = __builtin_fmaf((f32)w.z, b.x[i].z, q); q = __builtin_fmaf((f32)w.w, b.x[i].w, q);
            }
            const u32 s = any_squeezed(F) ? more >> 27 & 30u : high >> 7 & 30u;
            acc[r] = __builtin_fmaf(q, (f32)b.sup[r].x * (F == A_IQ3U ? 0.25f : 1.0f) * (f32)(s | 1u), acc[r]);
        }
    } else if constexpr (any_tight(F)) {
        constexpr u32 BOOK = F == A_IQ2XXS ? 0u : F == A_IQ2XS ? 256u : 768u;             // as in any_low
#pragma unroll
        for (int r = 0; r < BLOCKS16; ++r) {
            const u32 both = b.low[r].y, signs = any_squeezed(F) ? any_signs(both) : both, high = any_squeezed(F) ? (both >> 28) * 0x1100u : b.sc[r];
            f32 q[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 e = GRID2[BOOK + ((b.low[r].x >> (i >> 1) * 8 & 255u) | (high << (8 - 2 * (i >> 1)) & 0x300u))];
                const f16x4 w = fours[(e >> (i & 1) * 8 & 255u) | (signs >> i * 4 & 15u) << 8];
                f32& z = q[i >> 2];
                z = __builtin_fmaf((f32)w.x, b.x[i].x, z); z = __builtin_fmaf((f32)w.y, b.x[i].y, z); z = __builtin_fmaf((f32)w.z, b.x[i].z, z); z = __builtin_fmaf((f32)w.w, b.x[i].w, z);
            }
            const f32 d = (f32)b.sup[r].x * 0.125f;
            acc[r] = __builtin_fmaf(q[0], d * (f32)((high >> 7 & 30u) | 1u), __builtin_fmaf(q[1], d * (f32)((high >> 11 & 30u) | 1u), acc[r]));
        }
    } else {
        f32 xs[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[i >> 2] += (b.x[i].x + b.x[i].y) + (b.x[i].z + b.x[i].w);
#pragma unroll
        for (int r = 0; r < BLOCKS16; ++r) {
            f32 d[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) { const u32 q = any_q<F>(b.low[r], b.up[r], i); f32& z = d[i >> 2]; z += any_num<F>(q, 0) * b.x[i].x; z += any_num<F>(q, 1) * b.x[i].y; z += any_num<F>(q, 2) * b.x[i].z; z += any_num<F>(q, 3) * b.x[i].w; }
            acc[r] += any_sum<F>(d, xs, any_ks<F>(b.sc[r], b.sup[r]));
        }
    }
}
// One matrix of every expert that is here: 0 down, 1 gate, 2 up. What the waves give for a tile is added up by the last one, which for gate and up
// also makes the numbers between the two halves.
DEV void front_experts(const FrontArgs& a, u32* m, int which, int me, int waves, u32* taken, const f16x4* fours) {
    const FrontLayer& f = layer_of(a);
    const RouteS* route = (const RouteS*)f.route;
    const int l = here() & 31, n = m[MEET_HOT] * TILES * EXPERT_PARTS, halves = which ? 2 : 1;
    const auto matrix = [&](int k) { const u8* w = expert_weights(a, route->slots[k]); return which == 0 ? any_down_m(w, f.kind) : which == 1 ? any_gate_m(w, f.kind) : any_up_m(w, f.kind); };
    const auto place = [&](int at) { const int k = m[HOT_LIST + at / (EXPERT_PARTS * TILES)]; return ExpertPlace{matrix(k).w, which ? f.latf : f.mid + (i64)k * XM, k, at / EXPERT_PARTS % TILES, at % EXPERT_PARTS}; };
    const auto take = [&] { u32 t = 0; if (l == 0) t = __atomic_fetch_add(taken, 1u, __ATOMIC_RELAXED); return t; };
    int at = me < 0 ? (int)__builtin_amdgcn_readfirstlane(take()) + waves : __builtin_amdgcn_readfirstlane(me);
    if (at >= n) return;
    any_pick(matrix(0).f, [&](auto F_) {
        constexpr int F = decltype(F_)::f;
        u32 next = take();
        ExpertPlace p = place(at);
        int step = 0;
        f32 acc[BLOCKS16] = {};
        ExpertLoad<F> b;
        expert_load<F>(b, p, 0, l);
#pragma unroll 1
        for (;;) {
            const bool done = step == PART / 64 - 1;
            const int step2 = done ? 0 : step + 1;
            int at2 = at;
            ExpertPlace p2 = p;
            if (done) { at2 = (int)__builtin_amdgcn_readfirstlane(next) + waves; if (at2 < n) { p2 = place(at2); next = take(); } }
            ExpertLoad<F> c;
            if (at2 < n) expert_load<F>(c, p2, step2, l);
            expert_use<F>(b, acc, fours);
            if (done) {
                const i64 tile = (i64)p.k * TILES + p.tile;
                f32* sums = f.sums + tile * 2 * EXPERT_PARTS * EXPERT_ROWS;
                f32* mine = sums + (i64)((which == 2 ? EXPERT_PARTS : 0) + p.part) * EXPERT_ROWS;
#pragma unroll
                for (int r = 0; r < BLOCKS16; ++r) { const f32 v = lane_sum<2>(acc[r]); if ((l & 1) == 0) mine[r * 16 + (l >> 1)] = v; acc[r] = 0; }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                u32 had = 0;
                if (l == 0) had = __atomic_fetch_add(f.tiles + (which ? 0 : KX * TILES) + tile, 1u, __ATOMIC_RELAXED);
                if ((int)__builtin_amdgcn_readfirstlane(had) == halves * EXPERT_PARTS - 1) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    f32 g = 0, u = 0;
#pragma unroll 4
                    for (int i = 0; i < EXPERT_PARTS; ++i) g += sums[i * EXPERT_ROWS + l];
                    if (which == 0) f.expert_out[(i64)p.k * LAT + p.tile * EXPERT_ROWS + l] = g;
                    else {
#pragma unroll 4
                        for (int i = 0; i < EXPERT_PARTS; ++i) u += sums[(EXPERT_PARTS + i) * EXPERT_ROWS + l];
                        g = g < CLAMP ? g : CLAMP;
                        u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
                        f.mid[(i64)p.k * XM + p.tile * EXPERT_ROWS + l] = silu(g) * u;
                    }
                }
            }
            if (at2 >= n) break;
            b = c; step = step2; at = at2; p = p2;
        }
    });
}
// The choice of the experts and the letter to the processor (d_route_share), by one wave. `slots`: room in LDS.
DEV void front_route(const FrontArgs& a, i32* slots) {
    const int lane = here() & 31;
    const FrontLayer& f = layer_of(a);
    MailH* mail = (MailH*)a.mail;
    f32 key[EXPERTS / 32], logit[EXPERTS / 32];
#pragma unroll
    for (int j = 0; j < EXPERTS / 32; ++j) { const int e = lane + j * 32; logit[j] = whole(f.logits_parts, e); key[j] = sigmoid(logit[j]) + f.expert_bias[e]; }
#pragma unroll
    for (int j = 0; j < EXPERTS / 32; ++j) f.logits[lane + j * 32] = logit[j];
    u32 id = 0;
    f32 value = 0;
    best_of<KX>(key, id, value, nullptr);
    const bool in = lane < KX;
    const f32 p = in ? sigmoid(whole(f.logits_parts, id)) : 0.0f, sum = lane_sum<32>(p), w = p / (sum > NORM_CLAMP ? sum : NORM_CLAMP) * EXPERT_SCALE;
    i32 slot = in ? f.table[id] : 0, hauled = -1;
    const i32 was = slot;
    if (a.hauls) {
        u32* m = a.meet + a.turn * CREW_WORDS;
        const u32 parts = a.size / HAUL;
#pragma unroll
        for (int j = 0; j < HAULS; ++j) if (slot < -1 && __atomic_fetch_add(m + HAUL_DONE + j, 0u, __ATOMIC_RELAXED) == parts && m[HAUL_IDS + j] == id) hauled = j * parts;
        if (lane == 0) __atomic_store_n(m + HAUL_STOP, 1u, __ATOMIC_RELAXED);
        if (hauled >= 0) slot = 0;
    }
    slots[lane] = slot;
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "local");
    u32 cold = 0, can = 0, mine = 0, take = 0;
#pragma unroll
    for (int k = 0; k < KX; ++k) { const i32 v = slots[k]; cold += v < 0; can += v < -1; mine += k < lane && v < -1; }
#pragma unroll
    for (int k = 0; k < KX; ++k) if (take < can && a.begin_us + a.gpu_us * (f32)(take + 1) <= a.cpu_us * (f32)(cold - take)) ++take;
    if (in && slot < -1 && mine < take) slot = FROM_RAM | (-2 - slot);
    cold -= take;
    if (hauled >= 0) slot = HAULED | hauled;
    RouteS* route = (RouteS*)f.route;
    if (in) {
        route->ids[lane] = id; route->wts[lane] = w; route->slots[lane] = slot;
        mail->ids[lane] = id; mail->wts[lane] = w; mail->slots[lane] = hauled >= 0 ? FROM_RAM | (-2 - was) : slot;
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = 1; }
    if (a.todo & 8) {
        u32* m = a.meet + a.turn * CREW_WORDS;
        const u32 here_ = __builtin_amdgcn_ballot_w32(in && slot >= 0);
        if (in && slot >= 0) m[HOT_LIST + __builtin_popcount(here_ & ((1u << lane) - 1))] = lane;
        if (lane == 0) m[MEET_HOT] = __builtin_popcount(here_);
#pragma unroll 4
        for (int i = lane; i < EXPERT_TILES; i += 32) f.tiles[i] = 0;
    }
    // the experts' input, put together from its parts
    static_assert(LAT % 128 == 0);
    f32x4 lat[LAT / 128];
#pragma unroll
    for (int i = 0; i < LAT / 128; ++i) { const int e = (i * 32 + lane) * 4; lat[i] = {whole(f.lat_parts, e), whole(f.lat_parts, e + 1), whole(f.lat_parts, e + 2), whole(f.lat_parts, e + 3)}; }
#pragma unroll
    for (int i = 0; i < LAT / 128; ++i) ((f32x4*)f.latf)[i * 32 + lane] = lat[i];
    if (cold) {
        f32x4 v[LAT / 128];
#pragma unroll
        for (int i = 0; i < LAT / 128; ++i) v[i] = lat[i];
#pragma unroll
        for (int i = 0; i < LAT / 128; ++i) ((f32x4*)mail->lat)[i * 32 + lane] = v[i];
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    if (lane == 0) { if (a.marks) a.marks[15] = __builtin_readsteadycounter(); host_store(&mail->seq, a.seq); }
}
// What the experts of the layer before gave, with the processor's part (d_merge_shared), by one group.
DEV void front_merge(const FrontArgs& a, bool* late) {
    const FrontLayer& f = layer_of(a);
    const RouteS* r = (const RouteS*)f.route;
    if (r->n_cold != 0) {
        if (here() == 0) {
            const u64 from = __builtin_readsteadycounter();
            if (a.marks) a.marks[13] = from;
            bool l = false;
            while (!l && (i32)(host_load(a.flag) - a.before) < 0) { __builtin_amdgcn_s_sleep(1); l = __builtin_readsteadycounter() - from > 125000000ull; }
            *late = l;
            if (a.marks) a.marks[14] = __builtin_readsteadycounter();
        }
        barrier();
        if (*late) { for (int i = here(); i < LAT; i += CREW) f.lat_out[i] = __builtin_nanf(""); return; }
    }
    for (int i = here(); i < LAT; i += CREW) {
        f32 acc = r->n_cold != 0 ? a.cpu[i] : 0.0f;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (r->slots[k] >= 0) acc += r->wts[k] * f.expert_out[(i64)k * LAT + i];
        f.lat_out[i] = acc;
    }
}

// ---------------------------------------------------------------- the layer
enum Step { MERGE, UP, MIX, FIRST, NORMS, SECOND, QUERIES, SCORES, PICK, HEADS, GATE, GATED, OUTPUT, MIX_BACK, THIRD, DOWN, EXPERTS_DOWN, STEPS };
// The queries: k_b takes their plain part, 32 rows per wave, and the rest is turned; so are the indexer's.
DEV void front_queries(const FrontArgs& a, int me, int waves) {
    const FrontLayer& f = layer_of(a);
    const int lane = here() & 31, each = KVR / 32, n = f.heads * each;
#pragma unroll 1
    for (int j = me; j < n; j += waves) {
        const int head = j / each, row0 = j % each * 32;
        const f32* q = f.qraw + (i64)head * KEY_MLA;
        f32 out[4];
        tiled_rows<NOPE, 4>(f.kw + (i64)head * KVR * NOPE, f.ks + (i64)head * (KVR * NOPE / 16), row0, [&](int c) { return ((const f32x4*)q)[c]; }, out);
        f32* y = f.qcur + (i64)head * KEY_LEN + row0 + (lane >> 2);
        if ((lane & 3) == 0)
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i * 8] = out[i];
    }
    const int turned = f.heads + (f.sparse ? INDEXER_HEADS : 0);
    if (waves - 1 - me >= turned) return;
    const Turn t = front_turn(a, a.p);
#pragma unroll 1
    for (int j = waves - 1 - me; j < turned; j += waves) {
        const bool key = j < f.heads;
        f32* iq = f.iq + (i64)(j - f.heads) * INDEXER_KEY + INDEXER_KEY - ROT;
        const f32* x = key ? f.qraw + (i64)j * KEY_MLA + NOPE : iq;
        const f32 a0 = x[lane * 2], a1 = x[lane * 2 + 1];
        put_turned(key ? f.qcur + (i64)j * KEY_LEN + KVR : iq, a0, a1, t, a.mrope);
    }
}
DEV void front_heads(const FrontArgs& a, u32* room, int g, int groups, bool gated) {
    const FrontLayer& f = layer_of(a);
    const int l = here();
    const auto head_at = [&](auto& h, auto TEAM_, int at, int heads, int n, auto cell) {
        const bool in = at < heads;
        const int head = in ? at : 0;
        mla_head<decltype(TEAM_)::n>(h, f.qcur + (i64)head * KEY_LEN, a.kv, in ? n : 0, f.sinks[head], f.vw + (i64)head * VAL_MLA * KVR, f.vs + (i64)head * (VAL_MLA * KVR / 16), 0,
            in ? f.lat + (i64)head * VAL_MLA : nullptr, gated ? f.gate + (i64)head * VAL_MLA : nullptr, cell);
    };
    if (f.sparse) {
        struct T { enum { n = CREW }; };
        auto& h = *(HeadLds<CREW, TOP_K_CELLS>*)room;
        static_assert(sizeof(h) / 4 + TOP_K_CELLS <= 14400);
        u32* cells = room + sizeof(h) / 4;
        for (int i = l; i < TOP_K_CELLS; i += CREW) cells[i] = f.cells[i];
        barrier();
#pragma unroll 1
        for (int i = 0; i < (HEADS_SPARSE + groups - 1) / groups; ++i) head_at(h, T{}, g + i * groups, HEADS_SPARSE, TOP_K_CELLS, [&](int c) { return cells[c]; });
    } else {
        struct T { enum { n = CREW / 2 }; };
        auto& h = ((HeadLds<T::n, SWA_WINDOW>*)room)[l / T::n];
        static_assert(sizeof(h) / 4 * 2 <= 14400);
#pragma unroll 1
        for (int i = 0; i < (HEADS_SWA + 2 * groups - 1) / (2 * groups); ++i) head_at(h, T{}, (g + i * groups) * 2 + l / T::n, HEADS_SWA, a.pos - a.start + 1, [&](int c) { return (u32)(a.start + c); });
    }
}
// V: for comparing two versions of something in one run, word by word (PYROCLAST_AB).
template <int V> DEV void front(u64 args) {
    LDS alignas(16) u32 room[14400];
    static_assert(FOURS_BYTES <= (int)sizeof(room));
    LDS bool on;
    LDS u32 number, all, fourths;
    const u64 from = __builtin_readsteadycounter();
    {
        const FrontArgs& a = fresh<FrontArgs>(args);
        if (here() == 0) { u32 n, q; number = join(a.meet + a.turn * CREW_WORDS, __builtin_amdgcn_grid_size_x() / CREW, n, q); all = n; fourths = q; }
        barrier();
        if (!all || !a.todo) return;
    }
    const int g = (int)__builtin_amdgcn_readfirstlane(number);
    int groups = (int)__builtin_amdgcn_readfirstlane(all);
    {
        const FrontArgs& a = fresh<FrontArgs>(args);
        groups -= a.hauls && groups >= 16;
        if (const int l = here(); g == 0) {
            if (l < CREW_WORDS) a.meet[(a.turn + 1) % CREW_RING * CREW_WORDS + l] = 0;       // for the launch after this one
            if (l == 0 && a.clock) a.clock[0] = __builtin_readsteadycounter();
        }
        if (g == groups) { front_haul(a, a.meet + a.turn * CREW_WORDS, from); return; }
    }
    f32* red = (f32*)room;
    // The gate is the largest matrix, and nothing waits for it until the heads are done. So a quarter of the crew begins with it at once, while the
    // others do what the heads need, which leaves the memory little to do; then all finish it together.
    const int most = (int)(__builtin_amdgcn_readfirstlane(all) - __builtin_amdgcn_readfirstlane(fourths)), part = most < groups ? most : groups;
    u32 goal = 0, goal_part = 0;
    int tick = 1;
#pragma unroll 1
    for (int step = MERGE; step < STEPS; ++step) {
        const FrontArgs& a = fresh<FrontArgs>(args);
        const FrontLayer& f = layer_of(a);
        u32* const mine = a.meet + a.turn * CREW_WORDS;
        const int pools = a.pos / KPOOL, end = a.todo & 4 ? EXPERTS_DOWN : a.todo & 2 ? MIX_BACK : MIX;
        const bool some = step >= FIRST && step <= HEADS;                                    // a step of those who do the attention
        if ((step == MERGE || step == UP) && !(a.todo & 1)) continue;
        if ((step == SCORES || step == PICK) && !f.sparse) continue;
        const int l = here(), n = some ? part : groups, me = (l >> 5) * n + g, waves = n * 32;      // few jobs still lie on all parts of the card
        u32* const taken = mine + MEET_TAKEN + step;
        if (some && g >= part) {
            rows_ahead<BACK>(a, f.first + 4, 2, (l >> 5) * (groups - part) + g - part, (groups - part) * 32, mine + MEET_TAKEN + GATE, mine + MEET_ROWS, EXPERTS, [&] { front_look(a); });
            step = GATE - 1;
            continue;
        }
        const auto matrices = [&](const RowJob* jobs, int count) {
            rows_ahead(a, jobs, count, me, waves, taken, mine + (step == THIRD ? MEET_LAST : MEET_ROWS), step == THIRD ? EXPERTS + LAT : EXPERTS, [&] { if (step == THIRD) front_route(a, (i32*)room); else front_look(a); });
        };
        switch (step) {
            case MERGE: if (g == 0) front_merge(a, &on); break;
            case UP: matrices(&f.up, 1); break;
            case MIX: case MIX_BACK: {
                const bool first = step == MIX, go = a.todo & 2, add = !first || (a.todo & 1), look = first && go && a.hint;
                if (g == 0) streams(*(StreamLds*)room, f.st, add ? first ? f.routed : f.attn_out : nullptr, first ? f.up.segs : f.output.segs, first ? f.before_norm : f.post_norm, (first ? f.mix2 : f.mix1) + 4,
                    go ? first ? &f.attn : &f.ffn : nullptr, f.xn, first ? f.mix1 : f.mix2, look ? &f.ffn : nullptr, f.xl, nullptr);
                break;
            }
            case FIRST: if (a.new_pool >= 0 && me == waves - 1) front_pool(a, red); matrices(f.first, part < groups ? 4 : 5); break;
            case NORMS:
                if (g == 0) norm1024(red, f.qr_raw, f.q_norm, f.qr);
                if (g == 1 % n) front_key(a, red);
                if (g == 2 % n && f.sparse && l < 32) {
                    f32 v[4], w[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) { v[q] = f.ik_raw[l + q * 32]; w[q] = f.k_norm[l + q * 32]; }
                    const f32 r = rsqrt(lane_sum<32>((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3])) * (1.0f / INDEXER_KEY) + NORM_EPS);
#pragma unroll
                    for (int q = 0; q < 4; ++q) f.ik[l + q * 32] = v[q] * r * w[q];
                }
                break;
            case SECOND: matrices(f.second, 4); break;
            case QUERIES: front_queries(a, me, waves); break;
            case SCORES: front_scores(a, pools, me, waves); break;
            case PICK: if (g == 0) pick_pools<CREW>(*(PickLds*)room, f.scores, f.pools, a.tail, pools, f.cells); break;
            case HEADS: front_heads(a, room, g, n, false); break;
            case GATE:
                if (part == groups) matrices(f.first + 5, 1);
                else if (g < part) rows_ahead(a, f.first + 4, 2, -1, (groups - part) * 32, taken, mine + MEET_ROWS, EXPERTS, [&] { front_look(a); });
                break;
            case GATED: for (int i = g * CREW + l; i < f.heads * VAL_MLA; i += groups * CREW) f.lat[i] *= sigmoid(f.gate[i]); break;
            case OUTPUT: matrices(&f.output, 1); break;
            case THIRD: matrices(f.third, 2); break;
            case DOWN: case EXPERTS_DOWN: {
                const bool with = a.todo & 8, first = step == DOWN;
                const f16x4* fours = (const f16x4*)room;
                if (with && first) { signed_fours((f16x4*)room); barrier(); }
                u32* const more = mine + MEET_TAKEN + STEPS;
                const auto experts = [&](int start, int had) {
                    if (!with) return;
                    if (!first) front_experts(a, mine, 0, start, had, more, fours);
                    else
#pragma unroll 1
                        for (int i = 1; i < 3; ++i) front_experts(a, mine, i, start, had, more + i, fours);
                };
                // The shared expert keeps the memory busy, the chosen ones the threads: half of the waves begin with this, half with that.
#pragma unroll 1
                for (int i = 0; i < 2; ++i) {
                    if ((me & 1) == i) rows_ahead(a, first ? f.third + 2 : &f.down, 1, -1, 0, taken, nullptr, 0, [] {});
                    else experts(-1, 0);
                }
                break;
            }
            default: break;
        }
#ifndef LAB
        if (step == end) break;
#endif
        if (!gather(a, &on, some ? MEET_PART : MEET_HERE, some ? goal_part : goal, n, g == 0, tick, from)) { front_quit(a); break; }
        if (step == end) break;
    }
}
#ifndef CREW_KERNEL
#define CREW_KERNEL KERNEL WG(1024)
#endif
CREW_KERNEL void d_front(FrontArgs) { front<0>((u64)__builtin_amdgcn_kernarg_segment_ptr()); }
#ifdef CREW_AB
CREW_KERNEL void d_front_b(FrontArgs) { front<1>((u64)__builtin_amdgcn_kernarg_segment_ptr()); }
#endif
