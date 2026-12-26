// `pyroclast hy4-test`: every Hy4 decode kernel alone, on made-up numbers, against plain.rs. No model needed.
use super::graph::{Near, NearWords, NEAR_BYTES, ROWS_PER_TOKEN, row_ids};
use super::kq;
use super::model::*;
use super::plain;
use super::table::Table;
use crate::gguf::{bf16_to_f32, f16_to_f32, f32_to_f16, Q4_K, Q6_K};
use crate::hip::{self, Module, Ptr, Stream};
use crate::rows::{Place, Rows};
use std::time::Instant;

/// Rows of work on all cores, without a library.
fn each<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let h: Vec<_> = (0..threads).map(|_| s.spawn(|| { let mut v = vec![]; loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { return v; } v.push((i, f(i))); } })).collect();
        h.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    all.sort_by_key(|a| a.0);
    all.into_iter().map(|a| a.1).collect()
}

struct Lab { s: Stream, m: Module, seed: u64, fail: bool }
impl Lab {
    fn new() -> Result<Lab, String> {
        Ok(Lab { s: Stream::new(), m: Module::load(hip::gpu().hy4())?, seed: 0x9E37_79B9_7F4A_7C15, fail: false })
    }
    fn next(&mut self) -> u32 { let s = &mut self.seed; *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; (*s >> 16) as u32 }
    /// About as normal numbers are: most of them small, some large.
    fn num(&mut self) -> f32 { let a = (0..4).map(|_| (self.next() % 20001) as f32 / 10000.0 - 1.0).sum::<f32>(); a * 0.9 }
    fn nums(&mut self, n: usize, by: f32) -> Vec<f32> { (0..n).map(|_| self.num() * by).collect() }
    fn up<T: Copy>(&self, v: &[T]) -> Ptr { let n = std::mem::size_of_val(v); let p = hip::malloc(n.max(256)); self.s.copy_h2d(p, v.as_ptr() as _, n); self.s.sync(); p }
    fn room(&self, n: usize) -> Ptr { let p = hip::malloc(n.max(256)); self.s.zero(p, n.max(256)); self.s.sync(); p }
    fn get<T: Copy + Default>(&self, p: Ptr, n: usize) -> Vec<T> { let mut v = vec![T::default(); n]; self.s.copy_d2h(v.as_mut_ptr() as _, p, std::mem::size_of_val(&v[..])); self.s.sync(); v }
    fn run<A: Copy>(&self, name: &str, groups: (usize, usize), local: u32, a: &A) { self.s.launch(self.m.get(name), (groups.0 as u32, groups.1 as u32), local, a); self.s.sync(); }
    fn told(&mut self, what: &str, good: bool, how: String) { self.fail |= !good; println!("  {what:64} {how}{}", if good { "" } else { "  <-- FAIL" }); }
    fn near(&mut self, what: &str, got: &[f32], want: &[f64], limit: f64) {
        let e = off(got, want);
        self.told(what, e < limit, format!("off by {e:.1e}"));
    }
}
fn off(got: &[f32], want: &[f64]) -> f64 {
    let (e, b) = got.iter().zip(want).fold((0f64, 0f64), |a, (g, w)| (a.0 + (*g as f64 - w).powi(2), a.1 + w * w));
    if got.len() == want.len() && b > 0.0 { (e / b).sqrt() } else { f64::NAN }
}
fn wide(v: &[f32]) -> Vec<f64> { v.iter().map(|x| *x as f64).collect() }

// ---------------------------------------------------------------- kernel argument layouts (match kernels/hy4.cpp)
#[repr(C)] #[derive(Clone, Copy)] struct RmsArgs { x: Ptr, w: Ptr, y: Ptr, n: i32, rows: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct SandwichArgs { x: Ptr, w: Ptr, st: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPreArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPostArgs { st: Ptr, cur: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcHeadArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, y: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramNormArgs { rows: Ptr, norm: Ptr, valid: Ptr, y: Ptr, t: i32, row_stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramDeltaArgs { st: Ptr, kv: Ptr, gate: Ptr, pre_gamma: Ptr, hc_scale: Ptr, valid: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct Route { ids: [u32; KX], wts: [f32; KX] }
#[repr(C)] #[derive(Clone, Copy)] struct RouteArgs { logits: Ptr, bias: Ptr, route: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Q8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8VecArgs { w: Ptr, s: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramKvArgs { w: Ptr, s: Ptr, r: Ptr, bias: Ptr, kv: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Expert1Args { w: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Expert2Args { w: Ptr, mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32 }

const NORM_EPS_: f32 = 1e-5;
const ENGRAM_EPS_: f64 = 1.1920929e-7;
const WIDE: usize = 4 * H;
const LAT: usize = LATENT;
const XM: usize = M;
const E_DIM: usize = ENGRAM_COLS * ENGRAM_ROW;

// ---------------------------------------------------------------- Q8 helpers
fn q8_make(l: &mut Lab, rows: usize, k: usize) -> Vec<u8> {
    let mut v = vec![0u8; rows * k + rows * (k / 16)];
    for x in &mut v[..rows * k] { *x = ((l.next() % 201) as i32 - 100) as i8 as u8; }
    for r in 0..rows {
        for b in 0..k / 32 {
            let sc = f32_to_f16(1e-4 + (l.next() % 100) as f32 * 1e-6);
            let at = rows * k + r * (k / 16) + b * 2;
            v[at..at + 2].copy_from_slice(&sc.to_le_bytes());
        }
    }
    v
}
fn q8_times(slot: &[u8], rows: usize, k: usize, x: &[f64]) -> Vec<f64> {
    let (w, s) = (&slot[..rows * k], &slot[rows * k..]);
    each(rows, |r| {
        let mut acc = 0f64;
        for b in 0..k / 32 {
            let at = r * (k / 16) + b * 2;
            let sc = f16_to_f32(u16::from_le_bytes([s[at], s[at + 1]])) as f64;
            for i in 0..32 { acc += (w[r * k + b * 32 + i] as i8 as f64) * x[b * 32 + i] * sc; }
        }
        acc
    })
}
fn q8_upload(l: &Lab, slot: &[u8], rows: usize, k: usize) -> (Ptr, Ptr) {
    let p = l.up(slot);
    (p, p + (rows * k) as Ptr)
}

// ---------------------------------------------------------------- norm, sandwich, iHC
fn norms_and_ihc(l: &mut Lab) {
    println!("Norms and hyper-connections");
    let w = l.nums(H, 1.0);
    let x: Vec<f32> = (0..3 * H).map(|_| l.num()).collect();
    let (pw, px, py) = (l.up(&w), l.up(&x), l.room(3 * H * 4));
    l.run("d_rms_norm", (3, 1), 256, &RmsArgs { x: px, w: pw, y: py, n: H as i32, rows: 3, eps: NORM_EPS_ });
    let got = l.get::<f32>(py, 3 * H);
    let want: Vec<f64> = (0..3).flat_map(|t| plain::norm(&wide(&x[t * H..(t + 1) * H]), &wide(&w), NORM_EPS)).collect();
    l.near("d_rms_norm", &got, &want, 1e-5);

    let t = 2;
    let xs = l.nums(t * H, 1.0);
    let ww = l.nums(H, 1.0);
    let post = l.nums(4, 1.0);
    let st: Vec<f32> = (0..t * WIDE).map(|_| l.num()).collect();
    let (pxs, pww, ppost) = (l.up(&xs), l.up(&ww), l.up(&post));
    let pst1 = l.room(t * WIDE * 4);
    l.s.copy_h2d(pst1, st.as_ptr() as _, t * WIDE * 4); l.s.sync();
    l.run("d_sandwich", (t, 1), 256, &SandwichArgs { x: pxs, w: pww, st: pst1, post: ppost, n: H as i32, t: t as i32 });
    let got = l.get::<f32>(pst1, t * WIDE);
    let post64: [f64; 4] = std::array::from_fn(|i| post[i] as f64);
    let want: Vec<f64> = (0..t).flat_map(|i| {
        let residual = wide(&st[i * WIDE..(i + 1) * WIDE]);
        let cur = plain::norm(&wide(&xs[i * H..(i + 1) * H]), &wide(&ww), NORM_EPS);
        plain::hc_post(&residual, &cur, &post64)
    }).collect();
    l.near("d_sandwich (post norm + identity hc_post)", &got, &want, 1e-5);

    let (fnw, base, scale) = (l.nums(8 * WIDE, 0.02), l.nums(8, 1.0), vec![0.9f32, 1.3]);
    let h: Vec<f32> = (0..t * WIDE).map(|_| l.num()).collect();
    let (pf, pb, ps, ph) = (l.up(&fnw), l.up(&base), l.up(&scale), l.up(&h));
    let (pcur, pmix) = (l.room(t * H * 4), l.room(t * 8 * 4));
    l.run("d_ihc_pre", (t, 1), 256, &IhcPreArgs { h: ph, f: pf, scale: ps, base: pb, cur: pcur, mix: pmix, n: H as i32, t: t as i32 });
    let got_cur = l.get::<f32>(pcur, t * H);
    let got_mix = l.get::<f32>(pmix, t * 8);
    let mut want_cur = vec![];
    let mut want_mix = vec![];
    let mut mixes = vec![];
    for i in 0..t {
        let m = plain::hc_pre(&wide(&h[i * WIDE..(i + 1) * WIDE]), &wide(&fnw), &wide(&scale), &wide(&base));
        want_cur.extend_from_slice(&m.cur);
        want_mix.extend(m.pre.iter().chain(&m.post).copied());
        mixes.push(m);
    }
    l.near("d_ihc_pre: cur", &got_cur, &want_cur, 3e-5);
    l.near("d_ihc_pre: mix", &got_mix, &want_mix, 3e-5);

    let cur_post: Vec<f32> = (0..t * H).map(|_| l.num()).collect();
    let post4 = l.nums(4, 1.0);
    let (pcp, pp4) = (l.up(&cur_post), l.up(&post4));
    let pst2 = l.room(t * WIDE * 4);
    l.s.copy_h2d(pst2, h.as_ptr() as _, t * WIDE * 4); l.s.sync();
    l.run("d_ihc_post", (t, 1), 256, &IhcPostArgs { st: pst2, cur: pcp, post: pp4, n: H as i32, t: t as i32 });
    let got = l.get::<f32>(pst2, t * WIDE);
    let post64: [f64; 4] = std::array::from_fn(|i| post4[i] as f64);
    let want: Vec<f64> = (0..t).flat_map(|i| plain::hc_post(&wide(&h[i * WIDE..(i + 1) * WIDE]), &wide(&cur_post[i * H..(i + 1) * H]), &post64)).collect();
    l.near("d_ihc_post", &got, &want, 1e-5);

    let (hfn, hbase, hscale) = (l.nums(4 * WIDE, 0.02), l.nums(4, 1.0), vec![0.7f32]);
    let (phf, phb, phs, phh, phy) = (l.up(&hfn), l.up(&hbase), l.up(&hscale), l.up(&h), l.room(t * H * 4));
    l.run("d_ihc_head", (t, 1), 256, &IhcHeadArgs { h: phh, f: phf, scale: phs, base: phb, y: phy, n: H as i32, t: t as i32 });
    let got = l.get::<f32>(phy, t * H);
    let want: Vec<f64> = (0..t).flat_map(|i| plain::hc_head(&wide(&h[i * WIDE..(i + 1) * WIDE]), &wide(&hfn), &wide(&hscale), &wide(&hbase))).collect();
    l.near("d_ihc_head (4 mixes)", &got, &want, 3e-5);
    let _ = mixes;
    for p in [pw, px, py, pxs, pww, ppost, pst1, pf, pb, ps, ph, pcur, pmix, pcp, pp4, pst2, phf, phb, phs, phh, phy] { hip::free(p); }
}

// ---------------------------------------------------------------- Engram
fn e4m3(b: u8) -> f64 {
    let a = b & 127;
    let v = if a < 8 { a as f64 / 512.0 } else { f32::from_bits(((a as u32) << 20) + 0x3C00_0000) as f64 };
    if b & 128 != 0 { -v } else { v }
}
fn engram_delta_ref(x: &[f64], kv: &[f64], gate: &[f64], pre_gamma: &[f64], hc_scale: &[f64], valid: &[f64]) -> Vec<f64> {
    let any = if valid.iter().sum::<f64>() > 0.0 { 1.0 } else { 0.0 };
    let vr = plain::rrms(&kv[4 * H..5 * H], ENGRAM_EPS_);
    let signal: Vec<f64> = (0..H).map(|i| kv[4 * H + i] * vr * pre_gamma[i]).collect();
    let mut gates = [0f64; 4];
    for j in 0..4 {
        let xj = &x[j * H..(j + 1) * H];
        let kj = &kv[j * H..(j + 1) * H];
        let (xr, kr) = (plain::rrms(xj, ENGRAM_EPS_), plain::rrms(kj, ENGRAM_EPS_));
        let d = (0..H).map(|i| (xj[i] * xr) * (kj[i] * kr) * gate[j * H + i]).sum::<f64>() / (H as f64).sqrt();
        let sign = if d < 0.0 { -1.0 } else { 1.0 };
        gates[j] = plain::sigmoid(sign * d.abs().max(1e-6).sqrt());
    }
    let mut out = x.to_vec();
    for j in 0..4 { for i in 0..H { out[j * H + i] = x[j * H + i] + any * signal[i] * (gates[j] + hc_scale[j * H + i]); } }
    out
}

fn engram(l: &mut Lab) {
    println!("Engram");
    const T: usize = 2;
    let norm = l.nums(E_DIM, 1.0);
    let mut rows = vec![0u8; T * E_DIM];
    for (i, b) in rows.iter_mut().enumerate() {
        *b = match i % 96 {
            0 => 0x00, 1 => 0x80, 2 => 0x01, 3 => 0x07, 4 => 0x87, 5 => 0x08, 6 => 0x7E, 7 => 0xFE, 8 => 0x7F, _ => l.next() as u8,
        };
    }
    let mut valid = vec![1f32; T * 16];
    valid[3] = 0.0; valid[15] = 1.0;
    for c in 0..16 { valid[16 + c] = 0.0; }
    let (prows, pnorm, pvalid, py) = (l.up(&rows), l.up(&norm), l.up(&valid), l.room(T * E_DIM * 4));
    l.run("d_engram_norm", (T, 1), 256, &EngramNormArgs { rows: prows, norm: pnorm, valid: pvalid, y: py, t: T as i32, row_stride: E_DIM as i32 });
    let got = l.get::<f32>(py, T * E_DIM);
    let mut want = vec![0f64; T * E_DIM];
    for t in 0..T {
        for c in 0..16 {
            let v: Vec<f64> = (0..96).map(|i| e4m3(rows[t * E_DIM + c * 96 + i])).collect();
            let r = plain::rrms(&v, ENGRAM_EPS_);
            for i in 0..96 { want[t * E_DIM + c * 96 + i] = v[i] * r * norm[c * 96 + i] as f64 * valid[t * 16 + c] as f64; }
        }
    }
    l.near("d_engram_norm (F8 rows, per-head RMSNorm, valid mask)", &got, &want, 1e-5);

    // kv projection: Q8 [5H][1536] plus bias
    let (kv_w, kv_b) = (q8_make(l, 5 * H, E_DIM), l.nums(5 * H, 1.0));
    let r = l.nums(T * E_DIM, 1.0);
    let (pkw, pks) = q8_upload(l, &kv_w, 5 * H, E_DIM);
    let (pr, pkb, pkv) = (l.up(&r), l.up(&kv_b), l.room(T * 5 * H * 4));
    for t in 0..T {
        l.run("d_engram_kv", (5 * H / 8, 1), 256, &EngramKvArgs { w: pkw, s: pks, r: pr + (t * E_DIM * 4) as Ptr, bias: pkb, kv: pkv + (t * 5 * H * 4) as Ptr });
    }
    let got_kv = l.get::<f32>(pkv, T * 5 * H);
    let mut want_kv = vec![];
    for t in 0..T {
        let y = q8_times(&kv_w, 5 * H, E_DIM, &wide(&r[t * E_DIM..(t + 1) * E_DIM]));
        want_kv.extend(y.into_iter().zip(&kv_b).map(|(v, b)| v + *b as f64));
    }
    l.near("d_engram_kv (Q8 projection + bias)", &got_kv, &want_kv, 1e-5);

    // delta: one token with a valid column, one with none
    let st: Vec<f32> = (0..T * WIDE).map(|_| l.num()).collect();
    let gate_w = l.nums(4 * H, 1.0);
    let pre_gamma = l.nums(H, 1.0);
    let hc_scale = l.nums(4 * H, 1.0);
    let kv_f: Vec<f32> = (0..T * 5 * H).map(|_| l.num()).collect();
    let mut dvalid = vec![1f32; T * 16];
    for c in 0..16 { dvalid[16 + c] = 0.0; }
    dvalid[5] = 0.0;
    let (pst, pgw, ppg, phs, pdv, pkvf) = (l.room(T * WIDE * 4), l.up(&gate_w), l.up(&pre_gamma), l.up(&hc_scale), l.up(&dvalid), l.up(&kv_f));
    l.s.copy_h2d(pst, st.as_ptr() as _, T * WIDE * 4); l.s.sync();
    l.run("d_engram_delta", (T, 1), 256, &EngramDeltaArgs { st: pst, kv: pkvf, gate: pgw, pre_gamma: ppg, hc_scale: phs, valid: pdv, t: T as i32 });
    let got_st = l.get::<f32>(pst, T * WIDE);
    let mut want_st = vec![];
    for t in 0..T {
        want_st.extend(engram_delta_ref(&wide(&st[t * WIDE..(t + 1) * WIDE]), &wide(&kv_f[t * 5 * H..(t + 1) * 5 * H]), &wide(&gate_w), &wide(&pre_gamma), &wide(&hc_scale), &wide(&dvalid[t * 16..(t + 1) * 16])));
    }
    l.near("d_engram_delta (keys, value, gates, hc_scale, mask)", &got_st, &want_st, 3e-5);
    // token 1 had no valid column: its streams must be unchanged.
    l.told("d_engram_delta: all-zero valid leaves streams unchanged", got_st[WIDE..] == st[WIDE..], format!("{} values equal", WIDE));
    for p in [prows, pnorm, pvalid, py, pkw, pr, pkb, pkv, pst, pgw, ppg, phs, pdv, pkvf] { hip::free(p); }
}

// ---------------------------------------------------------------- routing and Q8 projections
fn routing(l: &mut Lab) {
    println!("Router");
    const T: usize = 2;
    let logits: Vec<f32> = (0..T * EXPERTS).map(|_| l.num() * 2.0).collect();
    let bias = l.nums(EXPERTS, 0.5);
    let (pl, pb, pr) = (l.up(&logits), l.up(&bias), l.room(T * std::mem::size_of::<Route>()));
    l.run("d_route", (T, 1), 32, &RouteArgs { logits: pl, bias: pb, route: pr, t: T as i32 });
    let got: Vec<Route> = l.get(pr, T);
    let mut ok = true;
    let mut maxe = 0f64;
    for t in 0..T {
        let want = plain::router(&wide(&logits[t * EXPERTS..(t + 1) * EXPERTS]), &wide(&bias), KX);
        for k in 0..KX {
            if got[t].ids[k] as usize != want[k].0 { ok = false; }
            maxe = maxe.max((got[t].wts[k] as f64 - want[k].1).abs());
        }
    }
    l.told("d_route: top-16 ids and weights", ok && maxe < 1e-5, format!("max weight error {maxe:.1e}"));

    // Tiny probabilities: the denominator is clamped at 6.103515625e-5.
    let small = vec![-20f32; EXPERTS];
    let zero_bias = vec![0f32; EXPERTS];
    let (ps, pz) = (l.up(&small), l.up(&zero_bias));
    l.run("d_route", (1, 1), 32, &RouteArgs { logits: ps, bias: pz, route: pr, t: 1 });
    let got_s: Vec<Route> = l.get(pr, 1);
    let want_s = plain::router(&wide(&small), &wide(&zero_bias), KX);
    let (ok_ids, maxe) = want_s.iter().enumerate().fold((true, 0f64), |(o, e), (k, &(id, w))| (o && got_s[0].ids[k] as usize == id, e.max((got_s[0].wts[k] as f64 - w).abs())));
    l.told("d_route: clamped denominator", ok_ids && maxe < 1e-7, format!("max weight error {maxe:.1e}"));
    // Equal logits: deterministic lowest ids.
    let zeros = vec![0f32; EXPERTS];
    let pzeros = l.up(&zeros);
    l.run("d_route", (1, 1), 32, &RouteArgs { logits: pzeros, bias: pz, route: pr, t: 1 });
    let got_z: Vec<Route> = l.get(pr, 1);
    let want_z = plain::router(&wide(&zeros), &wide(&zero_bias), KX);
    let (ok_ids, maxe) = want_z.iter().enumerate().fold((true, 0f64), |(o, e), (k, &(id, w))| (o && got_z[0].ids[k] as usize == id, e.max((got_z[0].wts[k] as f64 - w).abs())));
    l.told("d_route: ties choose the lowest ids", ok_ids && maxe < 1e-6, format!("max weight error {maxe:.1e}"));
    for p in [pl, pb, pr, ps, pz, pzeros] { hip::free(p); }
}

fn q8_glu_check(l: &mut Lab, what: &str, hidden: usize, middle: usize) {
    let (g, u) = (q8_make(l, middle, hidden), q8_make(l, middle, hidden));
    let d = q8_make(l, hidden, middle);
    let x = l.nums(hidden, 1.0);
    let (pgw, pgs) = q8_upload(l, &g, middle, hidden);
    let (puw, pus) = q8_upload(l, &u, middle, hidden);
    let (pdw, pds) = q8_upload(l, &d, hidden, middle);
    let (px, pm, po) = (l.up(&x), l.room(middle * 4), l.room(hidden * 4));
    l.run("d_q8_glu", (middle.div_ceil(8), 1), 256, &Q8GluArgs { gw: pgw, gs: pgs, uw: puw, us: pus, x: px, mid: pm, k: hidden as i32, rows: middle as i32 });
    let got_m = l.get::<f32>(pm, middle);
    let x64 = wide(&x);
    let gv = q8_times(&g, middle, hidden, &x64);
    let uv = q8_times(&u, middle, hidden, &x64);
    let want_m: Vec<f64> = gv.iter().zip(&uv).map(|(&a, &b)| plain::silu(a) * b).collect();
    l.near(&format!("{what}: d_q8_glu (unclamped)"), &got_m, &want_m, 1e-5);
    l.run("d_q8", (hidden.div_ceil(8), 1), 256, &Q8Args { w: pdw, s: pds, x: pm, y: po, k: middle as i32, rows: hidden as i32, scale: 1.0, bias: 0 });
    let got_o = l.get::<f32>(po, hidden);
    let want_o = q8_times(&d, hidden, middle, &want_m);
    l.near(&format!("{what}: d_q8 down projection"), &got_o, &want_o, 2e-5);
    for p in [pgw, puw, pdw, px, pm, po] { hip::free(p); }
}

fn q8_kernels(l: &mut Lab) {
    println!("Q8 projections and experts");
    // routed_down: hidden -> latent; routed_up: latent -> hidden
    let (down, up) = (q8_make(l, LAT, H), q8_make(l, H, LAT));
    let (x1, x2) = (l.nums(H, 1.0), l.nums(LAT, 1.0));
    let (pdw, pds) = q8_upload(l, &down, LAT, H);
    let (puw, pus) = q8_upload(l, &up, H, LAT);
    let (px1, px2, py1, py2) = (l.up(&x1), l.up(&x2), l.room(LAT * 4), l.room(H * 4));
    l.run("d_routed_down", (LAT / 8, 1), 256, &Q8VecArgs { w: pdw, s: pds, x: px1, y: py1 });
    let got = l.get::<f32>(py1, LAT);
    let want = q8_times(&down, LAT, H, &wide(&x1));
    l.near("d_routed_down (hidden -> latent)", &got, &want, 1e-5);
    l.run("d_routed_up", (H / 8, 1), 256, &Q8VecArgs { w: puw, s: pus, x: px2, y: py2 });
    let got = l.get::<f32>(py2, H);
    let want = q8_times(&up, H, LAT, &wide(&x2));
    l.near("d_routed_up (latent -> hidden)", &got, &want, 1e-5);
    for p in [pdw, puw, px1, px2, py1, py2] { hip::free(p); }

    q8_glu_check(l, "shared expert", H, M);
    q8_glu_check(l, "dense block 0", H, DENSE_FFN);

    // The unclamped path, exercised above 10.
    let mut gw = vec![127u8; 32];
    let sc = f32_to_f16(1.0).to_le_bytes();
    gw.extend_from_slice(&sc);
    let (pg, pu) = (l.up(&gw), l.up(&gw));
    let pxx = l.up(&vec![1f32; 32]);
    let pmid = l.room(4);
    l.run("d_q8_glu", (1, 1), 256, &Q8GluArgs { gw: pg, gs: pg + 32, uw: pu, us: pu + 32, x: pxx, mid: pmid, k: 32, rows: 1 });
    let got = l.get::<f32>(pmid, 1)[0] as f64;
    let want = plain::silu(4064.0) * 4064.0;
    l.told("d_q8_glu: values above 10 stay unclamped", (got - want).abs() < want.abs() * 1e-5 && got > 1e6, format!("{got:.1} vs {want:.1}"));
    for p in [pg, pu, pxx, pmid] { hip::free(p); }
}

// ---------------------------------------------------------------- expert K-quant kernels
fn made_q4k(l: &mut Lab) -> kq::Block {
    let mut b = kq::Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    for x in &mut b.q { *x = (l.next() % 16) as u8; }
    for c in 0..8 { b.sc[c] = [(l.next() % 64) as u8, (l.next() % 64) as u8]; }
    let d = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002);
    let low = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002);
    b.sup[..2].copy_from_slice(&d.to_le_bytes()); b.sup[2..4].copy_from_slice(&low.to_le_bytes());
    b
}
fn made_q6k(l: &mut Lab) -> kq::Block {
    let mut b = kq::Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    for x in &mut b.q { *x = (l.next() % 64) as u8; }
    for c in 0..8 { for h in 0..2 { b.sc[c][h] = ((l.next() % 21) as i32 - 10) as i8 as u8; } }
    let d = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002);
    b.sup[..2].copy_from_slice(&d.to_le_bytes());
    b
}
fn block_values(ty: u32, b: &kq::Block) -> Vec<f64> {
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([b.sup[i], b.sup[i + 1]])) as f64;
    if ty == Q4_K {
        let (d, l) = (half(0), half(2));
        (0..256).map(|i| { let c = i / 32; d * b.sc[c][0] as f64 * b.q[i] as f64 - l * b.sc[c][1] as f64 }).collect()
    } else {
        let d = half(0);
        (0..256).map(|i| d * (b.sc[i / 32][i / 16 % 2] as i8 as f64) * (b.q[i] as f64 - 32.0)).collect()
    }
}
/// One expert of `kind` (2: down Q6_K, 6: down Q4_K; gate and up Q4_K) in the loader's tiled layout, and its three matrices in file row order.
fn make_expert(l: &mut Lab, kind: usize) -> (Vec<u8>, Vec<Vec<f64>>) {
    let mut slot = vec![0u8; kq::used(kind)];
    let mut refs = Vec::with_capacity(3);
    for which in 0..3 {
        let ty = if which < 2 { Q4_K } else if kind == 2 { Q6_K } else { Q4_K };
        let mut vals = Vec::with_capacity(LAT * XM);
        for r in 0..XM {
            for s in 0..LAT / 256 {
                let b = if ty == Q4_K { made_q4k(l) } else { made_q6k(l) };
                vals.extend(block_values(ty, &b));
                let pos = r * LAT + s * 256;
                let to = kq::parts_of(slot.as_mut_ptr(), std::ptr::null_mut(), kind, which == 2);
                unsafe { kq::store(ty, &b, to, kq::pair(which, pos), |j| kq::seat(which, pos + j * 32)) };
            }
        }
        refs.push(vals);
    }
    (slot, refs)
}

fn experts(l: &mut Lab) {
    println!("Routed Q4_K/Q6_K experts");
    for kind in [2usize, 6] {
        let (slot, weights) = make_expert(l, kind);
        let x = l.nums(LAT, 4.0);
        let (pw, px, pmid, py) = (l.up(&slot), l.up(&x), l.room(XM * 4), l.room(LAT * 4));
        // mid before clamp, for the clamp-hit count
        let x64 = wide(&x);
        let g = plain::mul(&weights[0], &x64);
        let u = plain::mul(&weights[1], &x64);
        let hits = g.iter().zip(&u).filter(|(a, b)| **a > 10.0 || **b > 10.0 || **b < -10.0).count();
        let wanted_mid: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| plain::silu(a.min(10.0)) * b.clamp(-10.0, 10.0)).collect();
        let want: Vec<f64> = plain::mul(&weights[2], &wanted_mid);
        l.told(&format!("kind {kind}: clamp boundary exercised"), hits > 0, format!("{hits} of {XM} rows outside the clamps"));
        l.run("d_expert1", (XM / 32, 1), 192, &Expert1Args { w: pw, x: px, mid: pmid, kind: kind as i32 });
        let got_m = l.get::<f32>(pmid, XM);
        l.near(&format!("d_expert1 (kind {kind}): clamped gate/up"), &got_m, &wanted_mid, 3e-5);
        l.run("d_expert2", (LAT / 64, 1), 192, &Expert2Args { w: pw, mid: pmid, y: py, kind: kind as i32 });
        let got = l.get::<f32>(py, LAT);
        l.near(&format!("d_expert2 (kind {kind}): down projection"), &got, &want, 4e-5);
        for p in [pw, px, pmid, py] { hip::free(p); }
    }
}

// ---------------------------------------------------------------- BF16 output head
fn head(l: &mut Lab) {
    println!("Output norm and BF16 head");
    let w = l.nums(H, 1.0);
    let x = l.nums(H, 1.0);
    let (pw, px, py) = (l.up(&w), l.up(&x), l.room(H * 4));
    l.run("d_rms_norm", (1, 1), 256, &RmsArgs { x: px, w: pw, y: py, n: H as i32, rows: 1, eps: NORM_EPS_ });
    let normed = l.get::<f32>(py, H);
    let want_n = plain::norm(&wide(&x), &wide(&w), NORM_EPS);
    l.near("output norm", &normed, &want_n, 1e-5);
    const R: usize = 65;
    let bits: Vec<u16> = (0..R * H).map(|_| ((l.num() * 0.02).to_bits() >> 16) as u16).collect();
    let ph = l.up(&bits);
    let pout = l.room(R * 4);
    l.run("d_head_bf16", (R.div_ceil(8), 1), 256, &HeadArgs { w: ph, x: px, y: pout, k: H as i32, rows: R as i32, scale: 1.0 });
    let got = l.get::<f32>(pout, R);
    let want: Vec<f64> = (0..R).map(|r| (0..H).map(|i| bf16_to_f32(bits[r * H + i]) as f64 * x[i] as f64).sum()).collect();
    l.near("d_head_bf16 (BF16 rows times x)", &got, &want, 1e-5);
    for p in [pw, px, py, ph, pout] { hip::free(p); }
}

// ---------------------------------------------------------------- Engram look-ahead runtime
fn tiny_table() -> Table {
    let vocab = 64usize;
    let words: Vec<u32> = (0..vocab).map(|i| (i as u32 * 7 + 3) as u32).collect();
    let mult: [u64; 12] = std::array::from_fn(|i| 7919 + i as u64 * 104729);
    let sizes: Vec<u64> = (0..64).map(|i| 7 + (i as u64 % 5)).collect();
    let from: Vec<u64> = sizes.iter().scan(0u64, |at, &s| { let o = *at; *at += s; Some(o) }).collect();
    Table::new(words, 123, &mult, &sizes, &from).unwrap()
}
fn runtime() -> Result<(), String> {
    println!("Engram look-ahead fetch");
    let table = tiny_table();
    let row = ENGRAM_ROW;
    let rows = table.rows;
    let path = std::env::temp_dir().join(format!("pyroclast-hy4-near-{}.bin", std::process::id()));
    let mut data = vec![0u8; rows * row];
    for r in 0..rows { for j in 0..row { data[r * row + j] = ((r * 17 + j * 31 + 5) & 255) as u8; } }
    std::fs::write(&path, &data).map_err(|e| format!("{}: {e}", path.display()))?;
    let r = Rows::open(Place { path: path.clone(), off: 0, row, rows }).map_err(|e| { let _ = std::fs::remove_file(&path); e })?;
    let words: Vec<NearWords> = vec![
        [Some(1), Some(2), Some(3)],
        [Some(4), None, Some(2)],
        [Some(999), Some(1), Some(2)],
        [Some(5), Some(6), Some(7)],
    ];
    let near = Near::new(4);
    let mut to = vec![0u8; words.len() * NEAR_BYTES];
    let (batch, valids) = near.fetch_many(&r, &table, &words, to.as_mut_ptr());
    batch.wait();
    let mut ok = valids.len() == words.len();
    let mut checked = 0;
    for (t, w) in words.iter().enumerate() {
        let (ids, valid) = row_ids(&table, *w);
        ok &= valids[t] == valid;
        for k in 0..ROWS_PER_TOKEN {
            let want = &data[ids[k] as usize * row..][..row];
            let got = &to[(t * ROWS_PER_TOKEN + k) * row..][..row];
            ok &= got == want;
            checked += 1;
        }
    }
    println!("  {:<64} {} rows matched{}", "fetch_many: 4 modules x 16 columns per token", checked, if ok { "" } else { "  <-- FAIL" });
    // Look-ahead: two tokens are queued before either is waited for, in distinct ring slots.
    let (b0, v0, p0) = near.fetch(&r, &table, words[0]);
    let (b1, v1, p1) = near.fetch(&r, &table, words[1]);
    b0.wait(); b1.wait();
    let mut ring_ok = p0 != p1;
    for (p, w, v) in [(p0, words[0], v0), (p1, words[1], v1)] {
        let (ids, valid) = row_ids(&table, w);
        ring_ok &= v == valid;
        let buf = unsafe { std::slice::from_raw_parts(p, NEAR_BYTES) };
        for k in 0..ROWS_PER_TOKEN {
            ring_ok &= &buf[k * row..][..row] == &data[ids[k] as usize * row..][..row];
        }
    }
    println!("  {:<64} {}", "fetch: queued look-ahead tokens in ring slots", if ring_ok { "ok" } else { "FAIL  <-- FAIL" });
    drop(near);
    drop(r);
    let _ = std::fs::remove_file(&path);
    if ok && ring_ok { Ok(()) } else { Err("the Engram look-ahead fetch returned wrong rows".into()) }
}

pub fn run() -> Result<(), String> {
    let t0 = Instant::now();
    let mut l = Lab::new()?;
    norms_and_ihc(&mut l);
    engram(&mut l);
    routing(&mut l);
    q8_kernels(&mut l);
    experts(&mut l);
    head(&mut l);
    let r = runtime();
    println!("{} s", t0.elapsed().as_secs());
    if !l.fail { r } else { Err("a kernel does not compute what it should".into()) }
}
