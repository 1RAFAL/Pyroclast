// One launch for all that a layer of Hy4.1 flash does for one token besides its routed experts.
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

constexpr int CREW = 1024, CREW_RING = 64, CREW_WORDS = 64, HAULS = 8;
// The words of a launch: how many meetings were attended, whether to stop, two counts of rows, who has come, how many are the crew; then what the hauling group has to do and has done.
enum { MEET_HERE, MEET_QUIT, MEET_ROWS, MEET_LAST, MEET_JOIN, MEET_CREW, HAUL_LIST, HAUL_NEXT, HAUL_STOP, HAUL_IDS = 16, HAUL_FROM = HAUL_IDS + HAULS, HAUL_DONE = HAUL_FROM + HAULS, MEET_TAKEN = HAUL_DONE + HAULS };
constexpr u32 PAUSE = 300u, DONE_IN = 160000000u;              // ticks of 10 ns: so long nobody new has come, and for everything
constexpr u32 CLOSED = 1u << 31;

// The thread's number, as something the compiler cannot know in advance. Otherwise it works out the addresses of all steps before the first and
// keeps them in registers, of which there are not enough.
DEV int here() { u32 t = tid(); __asm__ volatile("" : "+v"(t)); return (int)t; }

// Rows of matrices times a vector, in portions of `each` rows, and of one of `segs` parts of their columns where rows are very long: then y has
// a number for each part, and who reads it adds them up. `kind`: what the weights are and where the results go.
// ROW_COUNT: the wave that finishes the last of all such rows of a step does at once what needs them, while the others go on.
enum { ROW_F32 = 1, ROW_GLU = 2, ROW_INDEX = 4, ROW_COUNT = 8 };
struct RowJob { const u8* w; const u8* s; const u8* w2; const u8* s2; const f32* x; f32* y; const f32* add; f32 scale; i32 k, rows, kind, each, segs; };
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
    i32 heads, sparse;
};
struct FrontArgs {
    const FrontLayer* f;
    u32* meet;                                                  // for each of CREW_RING launches in turns the words above
    u64* clock;                                                 // the time of every meeting, or null
    u8 *kv, *idx, *pool;                                        // where this layer's part of the chat begins
    const f32* cpu; const volatile u32* flag;                   // the processor's part of the layer before
    u8 *mail, *hint;
    u32 turn, todo, seq, before;                                // `todo`: 1 the end of the layer before, 2 this layer up to its experts
    i32 pos, start, p[3], mrope, new_pool;
    u32 tail[4];
    f32 cpu_us, gpu_us, begin_us;
    u32 size, hauls, sure;                                      // bytes of an expert; how many to haul at most, and how many of them the processor leaves alone
    const u8* ram; u8* haul;
    u64* marks;
};
#define MARK(i) if (marks && here() == 0) marks[i] = __builtin_readsteadycounter();


// Something does not go on: the streams become NaN, and the processor gets a letter that asks for nothing, so that nobody waits for anybody.
DEV void front_quit(const FrontArgs& a) {
    for (int i = 0; i < WIDE; i += 64) a.f->st[i] = __builtin_nanf("");
    ((RouteS*)a.f->route)->n_cold = 0;
    if (!(a.todo & 4)) return;
    MailH* mail = (MailH*)a.mail;
    for (int k = 0; k < KX; ++k) { mail->ids[k] = k; mail->wts[k] = 0; mail->slots[k] = 0; }
    mail->n_cold = 0; mail->batch = 1;
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(&mail->seq, a.seq);
}
// A group joins the crew: its number in it, and how many they are (0: too late).
DEV u32 join(u32* m, u32 all, u32& crew) {
    const u32 me = __atomic_fetch_add(m + MEET_JOIN, 1u, __ATOMIC_RELAXED);
    crew = 0;
    if (me >= CLOSED) return 0;
    if (me) {
        while (!(crew = __atomic_fetch_add(m + MEET_CREW, 0u, __ATOMIC_RELAXED))) __builtin_amdgcn_s_sleep(1);      // the first one always closes
        return me;
    }
    u32 had = 1;
    for (u64 last = __builtin_readsteadycounter(); had < all;) {
        __builtin_amdgcn_s_sleep(1);
        const u32 n = __atomic_fetch_add(m + MEET_JOIN, 0u, __ATOMIC_RELAXED);
        const u64 now = __builtin_readsteadycounter();
        if (n != had) { had = n; last = now; } else if (now - last > PAUSE) break;
    }
    crew = __atomic_fetch_or(m + MEET_JOIN, CLOSED, __ATOMIC_RELAXED);
    __atomic_fetch_add(m + MEET_CREW, crew, __ATOMIC_RELAXED);
    return me;
}
struct Crew {
    const FrontArgs& a;
    u32* meet;
    u32 goal, groups, number;
    int step;
    u64 from;
    // All groups wait for each other; what each wrote before is there for all afterwards. False: stop.
    __attribute__((device, always_inline)) bool all(bool* on) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __builtin_amdgcn_s_barrier();
        goal += groups;
        if (here() == 0) {
            __atomic_fetch_add(meet, 1u, __ATOMIC_RELAXED);
            bool go = true;
            while (go && (i32)(__atomic_fetch_add(meet, 0u, __ATOMIC_RELAXED) - goal) < 0) {
                __builtin_amdgcn_s_sleep(1);
                if (__atomic_fetch_add(meet + 1, 0u, __ATOMIC_RELAXED)) go = false;
                else if (__builtin_readsteadycounter() - from > DONE_IN) { __atomic_fetch_add(meet + 1, 1u, __ATOMIC_RELAXED); go = false; }
            }
            *on = go;
            if (a.clock && number == 0) a.clock[step] = __builtin_readsteadycounter();
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        ++step;
        return *on;
    }
};

// ---------------------------------------------------------------- rows
// Where a row begins to be read: after a meeting all waves start at the same moment, and if all read the same columns, their addresses are so
// regular that only a few of the card's memory channels have work. So every row has a beginning of its own and goes round.
DEV int row_from(int row, int n) { return (int)((u32)row * 11u % (u32)n); }
DEV int step_of(int i, int from, int n) { const int e = i + from; return i < n ? (e < n ? e : e - n) : 0; }
// Two lines of `k` weights times x: a wave reads 128 weights of each per step and has eight steps under way; x is read once for both.
DEV void q8_lines(const u8* w0, const u8* w1, const u8* s0, const u8* s1, const f32* xp, int k, int row, f32 (&v)[2]) {
    const int n = k / 128, lane = here() & 31, from = row_from(row, n);
    v[0] = v[1] = 0;
#pragma unroll 1
    for (int i = 0; i < n; i += 8) {
        u32 q[2][8];
        f32 sc[2][8];
        f32x4 x[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) { const int e = step_of(i + c, from, n); q[0][c] = ((const u32*)w0)[e * 32 + lane]; q[1][c] = ((const u32*)w1)[e * 32 + lane]; }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int e = step_of(i + c, from, n) * 4 + (lane >> 3);
            const bool in = i + c < n;
            sc[0][c] = in ? (f32)((const f16*)s0)[e] : 0.0f; sc[1][c] = in ? (f32)((const f16*)s1)[e] : 0.0f;
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) x[c] = ((const f32x4*)xp)[step_of(i + c, from, n) * 32 + lane];
#pragma unroll
        for (int c = 0; c < 8; ++c) { v[0] = __builtin_fmaf(dot4_q8(q[0][c], x[c]), sc[0][c], v[0]); v[1] = __builtin_fmaf(dot4_q8(q[1][c], x[c]), sc[1][c], v[1]); }
    }
    v[0] = lane_sum<32>(v[0]); v[1] = lane_sum<32>(v[1]);
}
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
// All rows of `n` jobs. A wave begins with portion `me` and then takes whatever is next (`taken`), so that all of them finish at the same time.
// `goal` rows are counted at `count`, then comes `last`.
constexpr int SEG = 4096;
template <class F> DEV void rows(const FrontArgs& a, const RowJob* jobs, int n, int me, int waves, u32* taken, u32* count, u32 goal, F last) {
    const int lane = here() & 31;
    int at = __builtin_amdgcn_readfirstlane(me);
#pragma unroll 1
    for (;;) {
        int i = 0;
#pragma unroll 1
        for (; i < n; ++i) { const int all = jobs[i].rows / jobs[i].each * jobs[i].segs; if (at < all) break; at -= all; }
        if (i == n) return;
        u32 next = 0;
        if (lane == 0) next = __atomic_fetch_add(taken, 1u, __ATOMIC_RELAXED);              // on its way while this portion is calculated
        const RowJob j = jobs[i];
        const bool glu = j.kind & ROW_GLU, one = j.kind & (ROW_GLU | ROW_F32);
        const int first = at / j.segs * j.each, seg = at % j.segs, k = j.segs > 1 ? SEG : j.k;
#pragma unroll 1
        for (int row = first; row < first + j.each; row += one ? 1 : 2) {
            f32 v[2] = {0, 0};
            if (j.kind & ROW_F32) v[0] = f32_line((const f32*)j.w + (i64)row * j.k, j.x, j.k, row);
            else {
                const u8 *w = j.w + (i64)row * j.k + seg * SEG, *s = j.s + (i64)row * (j.k / 16) + seg * (SEG / 16);
                q8_lines(w, glu ? j.w2 + (i64)row * j.k : w + j.k, s, glu ? j.s2 + (i64)row * (j.k / 16) : s + j.k / 16, j.x + seg * SEG, k, row + seg, v);
                if (glu) v[0] = silu(v[0]) * v[1];
            }
            if (lane == 0)
#pragma unroll
                for (int r = 0; r < 2; ++r) if (r == 0 || !one) {
                    const f32 z = v[r] * j.scale + (j.add ? j.add[row + r] : 0.0f);
                    if (j.kind & ROW_INDEX) idx_row(a.idx, a.pos)[(i64)j.y + row + r] = (f16)z;
                    else j.y[(row + r) * j.segs + seg] = z;
                }
        }
        if (j.kind & ROW_COUNT) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            u32 had = 0;
            if (lane == 0) had = __atomic_fetch_add(count, (u32)j.each, __ATOMIC_RELAXED);
            if (__builtin_amdgcn_readfirstlane(had) + j.each == goal) { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); last(); }
        }
        at = (int)__builtin_amdgcn_readfirstlane(next) + waves;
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
// RMSNorm of 1024 values.
DEV void norm1024(f32* red, const f32* x, const f32* w, f32* y) {
    const int l = here();
    const f32 v = x[l], r = rsqrt(crew_sum(red, v * v) * (1.0f / CREW) + NORM_EPS);
    y[l] = v * r * w[l];
}
// The turn of pair `lane` for the token's place.
DEV Turn front_turn(const FrontArgs& a, const i32* p) {
    const int lane = here() & 31;
    return turn_at(a.f->turns, lane, a.mrope ? mrope_pos_sel(p, 0, 0, 0, 0, lane) : p[0]);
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
    const f32* raw = a.f->kvraw;
    f16* out = kv_row(a.kv, a.pos);
    const f32 v = l < KVR ? raw[l] : 0.0f, r = rsqrt(crew_sum(red, v * v) * (1.0f / KVR) + NORM_EPS);
    if (l < KVR) out[l] = (f16)(v * r * a.f->kv_norm[l]);
    if (l < 32) put_turned(out + KVR, raw[KVR + l * 2], raw[KVR + l * 2 + 1], front_turn(a, a.p), a.mrope);
}
// The pooled key of four rows that have become complete, by one wave (d_indexer_pool, d_pool_norm, d_rope).
DEV void front_pool(const FrontArgs& a, f32* tail) {
    const int lane = here() & 31, p = a.new_pool;
    const FrontLayer& f = *a.f;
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
    const FrontLayer& f = *a.f;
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
DEV void front_haul(const FrontArgs& a, u32* m, u64 from) {
    const int lane = here() & 31;
    const auto look = [&](int i) { u32 v = 0; if (lane == 0) v = __atomic_fetch_add(m + i, 0u, __ATOMIC_RELAXED); return __builtin_amdgcn_readfirstlane(v); };
    u32 n;
    while (!(n = look(HAUL_LIST))) {
        __builtin_amdgcn_s_sleep(4);
        if (look(MEET_QUIT) || __builtin_readsteadycounter() - from > DONE_IN) return;
    }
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
        f32x4* y = (f32x4*)(a.haul + ((i64)j * parts + p) * HAUL) + lane;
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
    const FrontLayer& f = *a.f;
    constexpr int N = EXPERTS / 32;
    f32 key[N], more[N], sum = 0, sq = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) { const int e = lane + j * 32; key[j] = sigmoid(f.now[e] + f.next[e]) + f.expert_bias[e]; sum += key[j]; sq += key[j] * key[j]; }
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
// The choice of the experts and the letter to the processor (d_route_share), by one wave. `slots`: room in LDS.
DEV void front_route(const FrontArgs& a, i32* slots) {
    const int lane = here() & 31;
    const FrontLayer& f = *a.f;
    MailH* mail = (MailH*)a.mail;
    f32 key[EXPERTS / 32];
#pragma unroll
    for (int j = 0; j < EXPERTS / 32; ++j) { const int e = lane + j * 32; key[j] = sigmoid(f.logits[e]) + f.expert_bias[e]; }
    u32 id = 0;
    f32 value = 0;
    best_of<KX>(key, id, value, nullptr);
    const bool in = lane < KX;
    const f32 p = in ? sigmoid(f.logits[id]) : 0.0f, sum = lane_sum<32>(p), w = p / (sum > NORM_CLAMP ? sum : NORM_CLAMP) * EXPERT_SCALE;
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
    if (cold) {
        static_assert(LAT % 128 == 0);
        f32x4 v[LAT / 128];
#pragma unroll
        for (int i = 0; i < LAT / 128; ++i) v[i] = ((const f32x4*)f.latf)[i * 32 + lane];
#pragma unroll
        for (int i = 0; i < LAT / 128; ++i) ((f32x4*)mail->lat)[i * 32 + lane] = v[i];
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    if (lane == 0) host_store(&mail->seq, a.seq);
}
// What the experts of the layer before gave, with the processor's part (d_merge_shared), by one group.
DEV void front_merge(const FrontArgs& a, bool* late) {
    const FrontLayer& f = *a.f;
    const RouteS* r = (const RouteS*)f.route;
    if (r->n_cold != 0) {
        if (here() == 0) {
            const u64 from = __builtin_readsteadycounter();
            bool l = false;
            while (!l && (i32)(host_load(a.flag) - a.before) < 0) { __builtin_amdgcn_s_sleep(1); l = __builtin_readsteadycounter() - from > 125000000ull; }
            *late = l;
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
enum Step { MERGE, UP, MIX, FIRST, NORMS, SECOND, QUERIES, SCORES, PICK, HEADS, OUTPUT, MIX_BACK, THIRD, DOWN, STEPS };
// The queries: k_b takes their plain part, 32 rows per wave, and the rest is turned; so are the indexer's.
DEV void front_queries(const FrontArgs& a, int me, int waves) {
    const FrontLayer& f = *a.f;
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
DEV void front_heads(const FrontArgs& a, u32* room, int g, int groups) {
    const FrontLayer& f = *a.f;
    const int l = here();
    const auto head_at = [&](auto& h, auto TEAM_, int at, int heads, int n, auto cell) {
        const bool in = at < heads;
        const int head = in ? at : 0;
        mla_head<decltype(TEAM_)::n>(h, f.qcur + (i64)head * KEY_LEN, a.kv, in ? n : 0, f.sinks[head], f.vw + (i64)head * VAL_MLA * KVR, f.vs + (i64)head * (VAL_MLA * KVR / 16), 0,
            in ? f.lat + (i64)head * VAL_MLA : nullptr, f.gate + (i64)head * VAL_MLA, cell);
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
KERNEL WG(1024) void d_front(FrontArgs a) {
    LDS alignas(16) u32 room[14400];
    LDS bool on;
    LDS u32 number, all;
    const FrontLayer& f = *a.f;
    u32* const mine = a.meet + a.turn * CREW_WORDS;
    const u64 from = __builtin_readsteadycounter();
    if (here() == 0) { u32 n; number = join(mine, __builtin_amdgcn_grid_size_x() / CREW, n); all = n; }
    barrier();
    if (!all || !a.todo) return;
    const int g = number, haulers = a.hauls && all >= 16, groups = all - haulers, waves = groups * 32;
    if (const int l = here(); g == 0) {
        if (l < CREW_WORDS) a.meet[(a.turn + 1) % CREW_RING * CREW_WORDS + l] = 0;       // for the launch after this one
        if (l == 0 && a.clock) a.clock[0] = __builtin_readsteadycounter();
    }
    Crew crew{a, mine, 0, (u32)groups, (u32)g, 1, from};
    if (g == groups) { front_haul(a, mine, from); return; }
    f32* red = (f32*)room;
    const int pools = a.pos / KPOOL, end = a.todo & 4 ? DOWN : a.todo & 2 ? MIX_BACK : MIX;
#pragma unroll 1
    for (int step = MERGE; step <= end; ++step) {
        if ((step == MERGE || step == UP) && !(a.todo & 1)) continue;
        if ((step == SCORES || step == PICK) && !f.sparse) continue;
        const RowJob* jobs = nullptr;
        int n = 0;
        const int l = here(), me = (l >> 5) * groups + g;            // few jobs still lie on all parts of the card
        switch (step) {
            case MERGE: if (g == 0) front_merge(a, &on); break;
            case UP: jobs = &f.up; n = 1; break;
            case MIX: case MIX_BACK: {
                const bool first = step == MIX, go = a.todo & 2, add = !first || (a.todo & 1), look = first && go && a.hint;
                if (g == 0) streams(*(StreamLds*)room, f.st, add ? first ? f.routed : f.attn_out : nullptr, first ? 1 : f.output.segs, first ? f.before_norm : f.post_norm, (first ? f.mix2 : f.mix1) + 4,
                    go ? first ? &f.attn : &f.ffn : nullptr, f.xn, first ? f.mix1 : f.mix2, look ? &f.ffn : nullptr, f.xl, a.marks ? a.marks + (first ? 0 : 8) : nullptr);
                break;
            }
            case FIRST: jobs = f.first; n = 6; if (a.new_pool >= 0 && me == waves - 1) front_pool(a, red); break;
            case NORMS:
                if (g == 0) norm1024(red, f.qr_raw, f.q_norm, f.qr);
                if (g == 1 % groups) front_key(a, red);
                if (g == 2 % groups && f.sparse && l < 32) {
                    f32 v[4], w[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) { v[q] = f.ik_raw[l + q * 32]; w[q] = f.k_norm[l + q * 32]; }
                    const f32 r = rsqrt(lane_sum<32>((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3])) * (1.0f / INDEXER_KEY) + NORM_EPS);
#pragma unroll
                    for (int q = 0; q < 4; ++q) f.ik[l + q * 32] = v[q] * r * w[q];
                }
                break;
            case SECOND: jobs = f.second; n = 4; break;
            case QUERIES: front_queries(a, me, waves); break;
            case SCORES: front_scores(a, pools, me, waves); break;
            case PICK: if (g == 0) pick_pools<CREW>(*(PickLds*)room, f.scores, f.pools, a.tail, pools, f.cells); break;
            case HEADS: front_heads(a, room, g, groups); break;
            case OUTPUT: jobs = &f.output; n = 1; break;
            case THIRD: jobs = f.third; n = 3; break;
            case DOWN: jobs = &f.down; n = 1; break;
            default: break;
        }
        if (jobs) rows(a, jobs, n, me, waves, mine + MEET_TAKEN + step, mine + (step == THIRD ? 3 : 2), step == THIRD ? EXPERTS + LAT : EXPERTS, [&] { if (step == THIRD) front_route(a, (i32*)room); else front_look(a); });
        if (step == end) break;
        if (!crew.all(&on)) { front_quit(a); break; }
    }
}
