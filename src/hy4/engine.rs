// Hy4.1 flash decode engine: MLA attention, pooled indexer, latent MoE and Engram on one GPU, token by token.
// Phase 6: one token per pass; prompt chunking and the draft nextn block come later.
use super::eyes::Eyes;
use super::graph::{self, CacheLayout, SPARSE_LAYERS, SWA_LAYERS, SWA_RING, IDX_BYTES, KV_BYTES};
use super::model::{self, Ffn, Model};
use crate::cpu::Pool;
use crate::gguf::Gguf;
use crate::grammar::Rules;
use crate::hip::{self, Event, Ferry, Module, Ptr, Stream};
use crate::picture::{Picture, Reader};
use crate::run::{Engine as _, Options, Sampling, Stats};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;

/// Keeps the processor pool spinning while a pass runs, as the shared engine does.
struct Hot<'a>(&'a Pool);
impl<'a> Hot<'a> { fn new(pool: &'a Pool) -> Hot<'a> { pool.hot(true); Hot(pool) } }
impl Drop for Hot<'_> { fn drop(&mut self) { self.0.hot(false); } }

const H: usize = model::H;
const WIDE: usize = 4 * H;
const QR: usize = model::QR;
const KVR: usize = model::KVR;
const ROT: usize = model::ROT;
const NOPE: usize = model::NOPE;
const KEY_MLA: usize = model::KEY_MLA;
const KEY_LEN: usize = model::KEY_LEN;
const VAL_MLA: usize = model::VAL_MLA;
const HEADS_SPARSE: usize = model::HEADS_SPARSE;
const HEADS_SWA: usize = model::HEADS_SWA;
const EXPERTS: usize = model::EXPERTS;
const KX: usize = model::KX;
const M: usize = model::M;
const LATENT: usize = model::LATENT;
const DENSE_FFN: usize = model::DENSE_FFN;
const TOP_K: usize = model::TOP_K;
const KPOOL: usize = model::KPOOL;
const INDEXER_HEADS: usize = model::INDEXER_HEADS;
const INDEXER_KEY: usize = model::INDEXER_KEY;
const VOCAB: usize = model::VOCAB;
const BLOCKS: usize = model::BLOCKS;
const ENGRAM_COLS: usize = model::ENGRAM_COLS;
const ENGRAM_ROW: usize = model::ENGRAM_ROW;
const NORM_EPS: f32 = 1e-5;
const GIB: usize = 1 << 30;
const VT: usize = graph::VT;
const PVT: usize = graph::PVT;
const STAGE_SLOTS: usize = 32;
const LOGITS: usize = 262144; // floats per logits row, as qwen4/graph.rs and kernels/sample.h
const SAMPLE_ROWS: usize = 8; // most rows the sampling kernels draw in one launch

#[repr(C)] #[derive(Clone, Copy, Default)] struct Route { ids: [u32; 16], wts: [f32; 16] }
#[repr(C)] #[derive(Clone, Copy)] struct RmsArgs { x: Ptr, w: Ptr, y: Ptr, n: i32, rows: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPreArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPostArgs { st: Ptr, cur: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcHeadArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, y: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramNormArgs { rows: Ptr, norm: Ptr, valid: Ptr, y: Ptr, t: i32, row_stride: i32, row_bytes: i32, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramKvArgs { w: Ptr, s: Ptr, r: Ptr, bias: Ptr, kv: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct EngramDeltaArgs { st: Ptr, kv: Ptr, gate: Ptr, pre_gamma: Ptr, hc_scale: Ptr, valid: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteArgs { logits: Ptr, bias: Ptr, route: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Q8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8VecArgs { w: Ptr, s: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RopeArgs { x: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, stride: i32, off: i32, mrope: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MlaKvArgs { raw: Ptr, norm: Ptr, out: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, mrope: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AbsorbArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct GateArgs { a: Ptr, g: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnSwaArgs { q: Ptr, ring: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, pos: i32, start: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnSparseArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxStoreArgs { ik: Ptr, vw: Ptr, vs: Ptr, gw: Ptr, gs: Ptr, vf: Ptr, gf: Ptr, out: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct IdxPoolArgs { cache: Ptr, cells: Ptr, ape: Ptr, out: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PoolNormArgs { x: Ptr, w: Ptr, y: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxWArgs { w: Ptr, x: Ptr, out: Ptr, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxScoreArgs { q: Ptr, keys: Ptr, w: Ptr, mask: Ptr, out: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct TopkArgs { scores: Ptr, pools: Ptr, tail: Ptr, out: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct EmbedArgs { table: Ptr, y: Ptr, row: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct F32RowsArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AddArgs { a: Ptr, b: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, bias: Ptr, k: i32, rows: i32, t: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PF32Args { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PIhcPostArgs { st: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRopeArgs { x: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, stride: i32, off: i32, mrope: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAbsorbArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PKvStoreArgs { src: Ptr, dst: Ptr, pos0: i32, n: i32, slots: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSwaArgs { q: Ptr, ring: Ptr, fresh: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, starts: Ptr, pos0: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSparseArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PIdxStoreArgs { ik: Ptr, vw: Ptr, vs: Ptr, gw: Ptr, gs: Ptr, vf: Ptr, gf: Ptr, out: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PIdxWArgs { w: Ptr, x: Ptr, out: Ptr, scale: f32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PHeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32, scale: f32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Put4Args { x: Ptr, st: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SandwichArgs { x: Ptr, w: Ptr, st: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PSandwichArgs { x: Ptr, w: Ptr, st: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SampleA { logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, seq: u32, mode: i32, top_k: i32, inv_temp: f32, top_p: f32, min_p: f32, u: [f32; SAMPLE_ROWS] }
#[repr(C)] #[derive(Clone, Copy)] struct SampleTopArgs { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }
#[repr(C)] struct SampleOut { seq: u32, token: u32, overflow: u32, max_logit: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Experts1Args { w: [Ptr; KX], x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Experts2Args { w: [Ptr; KX], mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PExperts1Args { w: Ptr, x: Ptr, mid: Ptr, kind: i32, n: i32, toks: [i32; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct PExperts2Args { w: Ptr, mid: Ptr, y: Ptr, kind: i32, n: i32, dst: [i32; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct PGroup { w: Ptr, off: u32, cnt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGroups1Args { groups: Ptr, toks: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGroups2Args { groups: Ptr, dsts: Ptr, mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MixExpertArgs { gpu: Ptr, cpu: Ptr, wts: Ptr, y: Ptr, rows: i32, wt_stride: i32, masks: [u32; VT] }
#[derive(Clone, Copy)] enum Ask<'a> { No, Host, Gpu(&'a Sampling, &'a [f32]) }

macro_rules! kernels { ($($n:ident)*) => {
    #[derive(Clone, Copy)] struct Kernels { $($n: hip::Kernel,)* }
    impl Kernels { fn new(m: &Module) -> Kernels { Kernels { $($n: m.get(stringify!($n)),)* } } }
} }
kernels! {
    d_rms_norm d_q8 p_q8 d_rope p_rope d_add d_ihc_pre d_ihc_post p_ihc_post d_ihc_head d_sandwich p_sandwich
    d_q8_glu p_q8_glu d_routed_up d_routed_down d_f32_rows p_f32_rows d_route d_gate_mul d_absorb_q p_absorb_q
    d_mla_kv d_attn_swa p_attn_swa d_attn_sparse p_attn_sparse d_indexer_store p_indexer_store d_indexer_pool
    d_pool_norm d_indexer_weights p_indexer_weights d_indexer_score d_indexer_topk d_put4 d_embed d_engram_norm d_engram_kv
    d_engram_delta d_head_bf16 p_head_bf16 p_kv_store
    s_max s_sum s_gum s_pick t_hist t_pick t_count t_emit d_experts1 d_experts2 p_experts1 p_experts2 p_groups1 p_groups2 d_mix
}

/// Profiling counters of the host side of a pass, filled only while `profile` runs.
#[derive(Clone, Copy, Default)] struct Prof { launch: f64, sync: f64, copy: f64 }
static PROF_ON: AtomicBool = AtomicBool::new(false);
thread_local! { static PROF: std::cell::Cell<Prof> = const { std::cell::Cell::new(Prof { launch: 0.0, sync: 0.0, copy: 0.0 }) }; }
/// Stream whose queueing, copies and waits are timed while profiling.
#[derive(Clone, Copy)]
struct HS(Stream);
impl HS {
    #[inline] fn launch<A: Copy>(&self, k: hip::Kernel, groups: (u32, u32), local: u32, args: &A) {
        if !PROF_ON.load(Relaxed) { self.0.launch(k, groups, local, args); return; }
        let t = Instant::now();
        self.0.launch(k, groups, local, args);
        let d = t.elapsed().as_secs_f64();
        PROF.with(|c| { let mut p = c.get(); p.launch += d; c.set(p); });
    }
    #[inline] fn sync(&self) {
        if !PROF_ON.load(Relaxed) { self.0.sync(); return; }
        let t = Instant::now();
        self.0.sync();
        let d = t.elapsed().as_secs_f64();
        PROF.with(|c| { let mut p = c.get(); p.sync += d; c.set(p); });
    }
    #[inline] fn copy_h2d(&self, dst: Ptr, src: *const u8, n: usize) {
        if !PROF_ON.load(Relaxed) { self.0.copy_h2d(dst, src, n); return; }
        let t = Instant::now();
        self.0.copy_h2d(dst, src, n);
        let d = t.elapsed().as_secs_f64();
        PROF.with(|c| { let mut p = c.get(); p.copy += d; c.set(p); });
    }
    #[inline] fn copy_d2h(&self, dst: *mut u8, src: Ptr, n: usize) {
        if !PROF_ON.load(Relaxed) { self.0.copy_d2h(dst, src, n); return; }
        let t = Instant::now();
        self.0.copy_d2h(dst, src, n);
        let d = t.elapsed().as_secs_f64();
        PROF.with(|c| { let mut p = c.get(); p.copy += d; c.set(p); });
    }
    #[inline] fn zero(&self, dst: Ptr, n: usize) { self.0.zero(dst, n); }
}

thread_local! { static EXP_TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }

struct Scratch {
    st: Ptr, cur: Ptr, cur2: Ptr, xn: Ptr, mix1: Ptr, mix2: Ptr,
    qr_raw: Ptr, qr: Ptr, qraw: Ptr, qcur: Ptr, kvraw: Ptr,
    attn_lat: Ptr, gate_logits: Ptr, attn_out: Ptr, attn_post: Ptr,
    ffn_mid: Ptr, ffn_out: Ptr, ffn_post: Ptr, shared_mid: Ptr,
    lat_in: Ptr, lat_out: Ptr, routed_full: Ptr, shared_out: Ptr,
    route_logits: Ptr, route: Ptr, cur_h: Ptr, normed: Ptr, logits: Ptr,
    eng_norm: Ptr, eng_kv: Ptr, valid: Ptr, eng_rows: Ptr,
    idx_ik_raw: Ptr, idx_ik: Ptr, idx_q: Ptr, idx_w: Ptr,
    pool_raw: Ptr, pool_norm: Ptr, pool_cells: Ptr, pool_mask: Ptr, pool_pos: Ptr,
    tail: Ptr, scores: Ptr, selected: Ptr, kv_chunk: Ptr, chunk_pos: Ptr, chunk_start: Ptr, pic_buf: Ptr, swa_work: Ptr,
    red: Ptr, cand: Ptr, tok: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr,
    expert_mid: Ptr, expert_out: Ptr, host_out: Ptr,
    p_groups: Ptr, p_tok: Ptr, p_dst: Ptr, p_mid: Ptr,
}
fn alloc(own: &mut usize, n: usize) -> Ptr { let n = n.max(256); *own += n; hip::malloc(n) }
impl Scratch {
    fn new(max_pool: usize, near_bytes: usize) -> (Scratch, usize) {
        let mut own = 0usize;
        let tokens = PVT;
        let f = |own: &mut usize, n: usize| alloc(own, n * tokens * 4);
        let g = |own: &mut usize, n: usize| alloc(own, n * 4);
        let s = Scratch {
            st: f(&mut own, 4 * H), cur: f(&mut own, H), cur2: f(&mut own, H), xn: f(&mut own, H),
            mix1: f(&mut own, 8), mix2: f(&mut own, 8),
            qr_raw: f(&mut own, QR), qr: f(&mut own, QR), qraw: f(&mut own, HEADS_SWA * KEY_MLA), qcur: f(&mut own, HEADS_SWA * KEY_LEN), kvraw: f(&mut own, KEY_LEN),
            attn_lat: f(&mut own, HEADS_SWA * VAL_MLA), gate_logits: f(&mut own, HEADS_SWA * VAL_MLA), attn_out: f(&mut own, H), attn_post: f(&mut own, H),
            ffn_mid: f(&mut own, DENSE_FFN), ffn_out: f(&mut own, H), ffn_post: f(&mut own, H), shared_mid: f(&mut own, M),
            lat_in: f(&mut own, M), lat_out: f(&mut own, M), routed_full: f(&mut own, H), shared_out: f(&mut own, H),
            route_logits: f(&mut own, EXPERTS), route: alloc(&mut own, 128 * tokens), cur_h: f(&mut own, H), normed: f(&mut own, H), logits: alloc(&mut own, LOGITS * VT * 4),
            eng_norm: f(&mut own, 16 * ENGRAM_ROW), eng_kv: f(&mut own, 5 * H), valid: f(&mut own, 16), eng_rows: alloc(&mut own, near_bytes * tokens),
            idx_ik_raw: f(&mut own, INDEXER_KEY), idx_ik: f(&mut own, INDEXER_KEY), idx_q: f(&mut own, INDEXER_HEADS * INDEXER_KEY), idx_w: f(&mut own, INDEXER_HEADS),
            pool_raw: g(&mut own, max_pool * INDEXER_KEY), pool_norm: g(&mut own, max_pool * INDEXER_KEY),
            pool_cells: alloc(&mut own, max_pool * 4 * 4), pool_mask: g(&mut own, max_pool), pool_pos: alloc(&mut own, max_pool * 3 * 4),
            tail: alloc(&mut own, 16 * tokens), scores: g(&mut own, max_pool), selected: alloc(&mut own, TOP_K * 4 * tokens),
            kv_chunk: alloc(&mut own, KEY_LEN * 2 * tokens), chunk_pos: alloc(&mut own, tokens * 3 * 4),
            chunk_start: alloc(&mut own, tokens * 4), pic_buf: f(&mut own, H), swa_work: alloc(&mut own, HEADS_SWA * SWA_RING * 4),
            red: alloc(&mut own, VT * 512 * 4), cand: alloc(&mut own, VT * 2048 * 4), tok: alloc(&mut own, VT * 4),
            hist: alloc(&mut own, VT * 2048 * 4), meta: alloc(&mut own, VT * 16), cnt: alloc(&mut own, VT * 1024),
            expert_mid: alloc(&mut own, VT * M * 4), expert_out: alloc(&mut own, tokens * KX * LATENT * 4), host_out: alloc(&mut own, tokens * KX * LATENT * 4),
            p_groups: alloc(&mut own, EXPERTS * std::mem::size_of::<PGroup>()), p_tok: alloc(&mut own, tokens * KX * 4), p_dst: alloc(&mut own, tokens * KX * 4),
            p_mid: alloc(&mut own, tokens * KX * M * 4),
        };
        (s, own)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        for p in [self.st, self.cur, self.cur2, self.xn, self.mix1, self.mix2, self.qr_raw, self.qr, self.qraw, self.qcur, self.kvraw,
                  self.attn_lat, self.gate_logits, self.attn_out, self.attn_post, self.ffn_mid, self.ffn_out, self.ffn_post, self.shared_mid,
                  self.lat_in, self.lat_out, self.routed_full, self.shared_out, self.route_logits, self.route, self.cur_h, self.normed, self.logits,
                  self.eng_norm, self.eng_kv, self.valid, self.eng_rows, self.idx_ik_raw, self.idx_ik, self.idx_q, self.idx_w, self.pool_raw, self.pool_norm,
                  self.pool_cells, self.pool_mask, self.pool_pos, self.tail, self.scores, self.selected, self.kv_chunk, self.chunk_pos, self.chunk_start, self.pic_buf, self.swa_work,
                  self.red, self.cand, self.tok, self.hist, self.meta, self.cnt, self.expert_mid, self.expert_out, self.host_out,
                  self.p_groups, self.p_tok, self.p_dst, self.p_mid] { hip::free(p); }
    }
}

#[derive(Clone)]
struct Checkpoint { pos: usize, swa: Vec<u8>, swa_from: usize, sparse: Vec<u8>, indexer: Vec<u8>, next_pos: i32 }
impl Checkpoint { fn bytes(&self) -> usize { self.swa.len() + self.sparse.len() + self.indexer.len() } }
struct Parked { tokens: Vec<u32>, tpos: Vec<i32>, next_pos: i32, snap: Checkpoint, used: u64 }

/// One token's full pass through 42 trunk blocks, plus the Engram row fetch and optional output head.
pub struct Engine {
    m: Model,
    k: Module,
    kern: Kernels,
    s: Stream,
    opt: Options,
    pool: Pool,
    ctx: usize,
    layout: CacheLayout,
    swa: Ptr, sparse: Ptr, indexer: Ptr,
    turns_sparse: Ptr, turns_swa: Ptr,
    sc: Scratch,
    arena: Ptr,
    arena_len: usize,
    /// Fixed VRAM slots for experts copied from RAM before their kernels run.
    stage: Ptr,
    stage_size: usize,
    stage_ev: Event,
    swap_ev: Event,
    swap_pending: bool,
    ferry: Ferry,
    n_slots: usize,
    vram_slot: Vec<i32>,
    slot_expert: Vec<i32>,
    heat: Vec<f32>,
    copy: Stream,
    /// Every expert also keeps its RAM copy, so promoting one to VRAM needs no copy back.
    keep_ram: bool,
    gpu_us: f64,
    share: Option<(f32, f32, f32)>,
    /// Hidden states of the last processed pass, for the nextn draft head: [PVT][H].
    nextn_h: Ptr,
    nextn_pos: usize,
    draft_hidden: Ptr,
    draft_kv: Ptr,
    draft_idx: Ptr,
    last_n: usize,
    near_buf: usize,
    row_bytes: usize,
    own_vram: usize,
    lat_host: *mut f32,
    sample_out: *mut u8,
    draw_seq: std::cell::Cell<u32>,
    outs: *mut f32,
    route_host: *mut Route,
    /// Middle values of the CPU's routed experts, one M-wide row per (token, expert) pair.
    cpu_mid: Vec<f32>,
    chunk_groups: Vec<(usize, usize, usize)>,
    chunk_pairs: Vec<(usize, usize, usize)>,
    chunk_need: Vec<usize>,
    tokens: Vec<u32>,
    marks: Vec<Checkpoint>,
    parked: Vec<Parked>,
    splits: Vec<usize>,
    passing_n: usize,
    cancel: Arc<AtomicBool>,
    usual: Range<u32>,
    sources_text: Vec<Vec<u32>>,
    stats: Stats,
    times: [f64; 6],
    pictures: Vec<(usize, Arc<Picture>)>,
    eyes: Option<Eyes>,
    mrope: bool,
    tpos: Vec<i32>,
    next_pos: i32,
    clock: u64,
    profiling: bool,
    block_secs: [f64; BLOCKS],
    block_count: u64,
}
unsafe impl Send for Engine {}

impl Engine {
    pub fn new(mut m: Model, g: &Gguf, mut opt: Options) -> Result<Engine, String> {
        if opt.kv != crate::run::Kv::F16 { return Err(format!("--kv {}: Hy4 keeps its latent KV and indexer caches in f16 only", opt.kv.name())); }
        if opt.kv_spill != 0 { return Err("--kv-spill is not supported for Hy4 models".into()); }
        if opt.slots > 1 { return Err("--slots more than 1 is not supported for Hy4 yet".into()); }
        let k = Module::load(hip::gpu().hy4())?;
        let kern = Kernels::new(&k);
        let s = Stream::new();
        let copy = Stream::new();
        let stage_ev = Event::new();
        let swap_ev = Event::new();
        let ferry = Ferry::new();
        let mrope = m.rope_sections;
        let all = m.all();
        let sizes = m.places();
        let fit = match opt.ram { Some(room) => sizes.fit(room.saturating_sub(64 << 20)).min(all), None => all };
        let places = fit;
        let mut skip = vec![false; all];
        if places < all {
            if opt.ssd == Some(false) { return Err(format!("--ssd off: not enough RAM for all {all} experts ({:.1} GiB fit, {:.1} GiB are needed)", sizes.at(places) as f64 / GIB as f64, sizes.at(all) as f64 / GIB as f64)); }
            if places < KX * VT + 32 { return Err(format!("not enough RAM for the Hy4 experts: {:.1} GiB holds {places} places, and a prompt chunk needs at least {}", sizes.at(places) as f64 / GIB as f64, KX * VT + 32)); }
            let mut caps: Vec<usize> = (0..sizes.classes()).map(|c| sizes.count(c as u8, places)).collect();
            for e in 0..all { let c = m.class(e) as usize; if caps[c] > 0 { caps[c] -= 1; } else { skip[e] = true; } }
        }
        // Choose a context whose KV and indexer caches fit the free VRAM beside the weights and reserve.
        let free = hip::mem_info().0;
        let reserve = (opt.reserve.max(0.0) * GIB as f64) as usize;
        let ctx = opt.ctx.min(graph::context_limit(free, reserve, m.ctx)).max(1);
        let row_bytes = m.rows.row();
        let near_bytes = row_bytes * graph::ROWS_PER_TOKEN;
        let max_pool = ctx.div_ceil(KPOOL).max(1) + 1;
        let swa = hip::malloc(graph::SWA_BYTES);
        let sparse = hip::malloc(graph::sparse_bytes(ctx));
        let indexer = hip::malloc(graph::indexer_bytes(ctx));
        let layout = CacheLayout::new(swa, sparse, indexer, ctx);
        let (sc, sc_own) = Scratch::new(max_pool, near_bytes);
        s.zero(sc.hist, VT * 2048 * 4);
        let vac = vec![f32::NEG_INFINITY; LOGITS - VOCAB];
        for t in 0..VT { s.copy_h2d(sc.logits + ((t * LOGITS + VOCAB) * 4) as Ptr, vac.as_ptr() as _, vac.len() * 4); }
        let turns_sparse = hip::malloc(graph::ROPE_TURNS * 8);
        let turns_swa = hip::malloc(graph::ROPE_TURNS * 8);
        let ts = graph::rope_turns(model::ROPE_BASE);
        let tw = graph::rope_turns(model::ROPE_BASE_SWA);
        s.copy_h2d(turns_sparse, ts.as_ptr() as _, ts.len() * 8);
        s.copy_h2d(turns_swa, tw.as_ptr() as _, tw.len() * 8);
        // Pools: fixed cells 4g..4g+3, first positions 4g, and a zero mask. Only the tail changes per token.
        let cells: Vec<u32> = (0..max_pool).flat_map(|p| { let b = (p * KPOOL) as u32; [b, b + 1, b + 2, b + 3] }).collect();
        let pos3: Vec<i32> = (0..max_pool).flat_map(|p| [(p * KPOOL) as i32, 0, 0]).collect();
        s.copy_h2d(sc.pool_cells, cells.as_ptr() as _, cells.len() * 4);
        s.copy_h2d(sc.pool_pos, pos3.as_ptr() as _, pos3.len() * 4);
        s.zero(sc.pool_mask, max_pool * 4);
        let near_buf = hip::host_alloc(near_bytes * PVT, true) as usize;
        let nextn_h = hip::malloc(H * PVT * 4);
        let draft_hidden = hip::malloc(H * 4);
        let (draft_kv, draft_idx) = if m.nextn.is_some() {
            let kv = hip::malloc(ctx * KV_BYTES);
            let idx = hip::malloc(ctx * IDX_BYTES);
            s.zero(kv, ctx * KV_BYTES);
            s.zero(idx, ctx * IDX_BYTES);
            (kv, idx)
        } else { (0, 0) };
        s.sync();
        let draft_vram = H * PVT * 4 + H * 4 + if m.nextn.is_some() { ctx * (KV_BYTES + IDX_BYTES) } else { 0 };
        let stage_size = sizes.large();
        let stage_bytes = STAGE_SLOTS * stage_size;
        let own_vram = graph::SWA_BYTES + graph::sparse_bytes(ctx) + graph::indexer_bytes(ctx) + sc_own + graph::ROPE_TURNS * 16 + draft_vram + stage_bytes;
        if own_vram > free.saturating_sub(reserve) {
            return Err(format!("Hy4 needs {:.2} GiB of VRAM for a {ctx}-token context beside the weights and {:.2} GiB reserve, but only {:.2} GiB is free", own_vram as f64 / GIB as f64, reserve as f64 / GIB as f64, free as f64 / GIB as f64));
        }
        // Everything left beside the context and reserve is the expert arena; its slots follow the class pattern at page granularity.
        let arena_budget = free.saturating_sub(reserve + own_vram) & !((2 << 20) - 1);
        let n_slots = sizes.fit(arena_budget);
        let arena_len = sizes.at(n_slots);
        let arena = if arena_len > 0 { hip::try_malloc(arena_len).map_err(|e| format!("{e}: Hy4 expert arena of {:.1} GiB", arena_len as f64 / GIB as f64))? } else { 0 };
        let stage = hip::try_malloc(stage_bytes).map_err(|e| format!("{e}: Hy4 staging buffer of {:.1} MiB", stage_bytes as f64 / 1048576.0))?;
        let trunk_all = (model::MOE_COUNT * EXPERTS).min(all);
        let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); sizes.classes()];
        for e in 0..trunk_all {
            if !skip[e] && model::Model::gpu_kind(m.kinds[e / EXPERTS]) { by_class[m.class(e) as usize].push(e); }
        }
        for v in &mut by_class { v.sort_by(|&a, &b| model::prior(b).total_cmp(&model::prior(a)).then((a % EXPERTS).cmp(&(b % EXPERTS)).then(a.cmp(&b)))); }
        let mut next = vec![0usize; sizes.classes()];
        let mut slot_expert = vec![-1i32; n_slots];
        let mut vram_slot = vec![-1i32; all];
        let mut placed = 0usize;
        for s in 0..n_slots {
            let c = sizes.class(s) as usize;
            if next[c] < by_class[c].len() {
                let e = by_class[c][next[c]];
                next[c] += 1;
                slot_expert[s] = e as i32;
                vram_slot[e] = s as i32;
                placed += 1;
            }
        }
        // With room for every expert in RAM, keep the RAM copies of those also cached in VRAM: a swap then copies only the newcomer.
        let keep_ram = places == all;
        let direct = if keep_ram { vec![0 as Ptr; all] } else {
            let mut d = vec![0 as Ptr; all];
            for s in 0..n_slots { let e = slot_expert[s]; if e >= 0 { d[e as usize] = arena + sizes.at(s) as Ptr; } }
            d
        };
        m.load_experts(g, opt.threads.max(1), places, direct, &skip)?;
        if keep_ram && arena_len > 0 {
            for slot in 0..n_slots {
                let e = slot_expert[slot];
                if e >= 0 {
                    let e = e as usize;
                    let dst = arena + sizes.at(slot) as Ptr;
                    if m.store.is_locked(e) { copy.copy_h2d(dst, m.store.at(e), m.size(e)); }
                    else { ferry.copy_h2d(&copy, dst, m.store.at(e), m.size(e)); }
                }
            }
            copy.sync();
        }
        let any_ram = !m.store.on_ssd && (0..trunk_all).any(|e| m.store.has(e));
        let in_ram = (0..trunk_all).filter(|&e| m.store.has(e)).count();
        eprintln!("  Hy4 expert arena: {:.2} GiB, {n_slots} slots, {placed} experts in VRAM, {in_ram} in RAM{}", arena_len as f64 / GIB as f64, if keep_ram { " (all kept in RAM)" } else { "" });
        let own_vram = own_vram + arena_len;
        let pool = Pool::new(opt.threads.clamp(1, 16));
        if opt.cpu_pace.is_none() { opt.cpu_pace = Some(pace_cpu(&m, &pool)); }
        // Time the staged path itself: copy from RAM to VRAM, then the routed-expert kernels in VRAM.
        let gpu_us = if any_ram {
            let mut sets: Vec<[usize; KX]> = Vec::new();
            let mut kind = 0i32;
            for b in 0..model::MOE_COUNT {
                let k = m.kinds[b];
                if !model::Model::gpu_kind(k) { continue; }
                let mut ids = Vec::with_capacity(KX * 4);
                for e in b * EXPERTS..((b + 1) * EXPERTS).min(trunk_all) {
                    if m.store.has(e) && vram_slot[e] < 0 { ids.push(e); if ids.len() == KX * 4 { break; } }
                }
                if ids.len() == KX * 4 {
                    for c in ids.chunks_exact(KX) { let mut w = [0usize; KX]; w.copy_from_slice(c); sets.push(w); }
                    kind = model::Model::kernel_kind(k);
                    break;
                }
            }
            if sets.len() >= 2 {
                s.zero(sc.lat_in, LATENT * 4);
                s.sync();
                let mut w = [0 as Ptr; KX];
                for i in 0..KX { w[i] = stage + (i * stage_size) as Ptr; }
                let go = |set: &[usize; KX]| {
                    for i in 0..KX {
                        let e = set[i];
                        let dst = stage + (i * stage_size) as Ptr;
                        if m.store.is_locked(e) { copy.copy_h2d(dst, m.store.at(e), m.size(e)); }
                        else { ferry.copy_h2d(&copy, dst, m.store.at(e), m.size(e)); }
                    }
                    copy.sync();
                    s.launch(kern.d_experts1, ((M / 32) as u32, KX as u32), 192, &Experts1Args { w, x: sc.lat_in, mid: sc.expert_mid, kind });
                    s.launch(kern.d_experts2, ((LATENT / 64) as u32, KX as u32), 192, &Experts2Args { w, mid: sc.expert_mid, y: sc.expert_out, kind });
                    s.sync();
                };
                go(&sets[0]);
                let t = Instant::now();
                for set in &sets[1..] { go(set); }
                t.elapsed().as_secs_f64() * 1e6 / ((sets.len() - 1) * KX) as f64
            } else { 0.0 }
        } else { 0.0 };
        let share = if any_ram && !m.store.on_ssd {
            let pace = opt.cpu_pace.unwrap_or((1.0, 1.0)).0;
            let cpu_us = m.timed().map_or(128.21, |x| x.0) * pace;
            let mut sh = Some((cpu_us as f32, gpu_us as f32, 0.0f32));
            if let Ok(v) = std::env::var("PYROCLAST_SHARE") {
                let p: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                sh = match v.as_str() { "0" | "off" => None, _ if p.len() >= 3 => Some((p[0], p[1], p[2])), _ => sh };
            }
            sh
        } else { None };
        Ok(Engine {
            m, k, kern, s, opt, pool, ctx, layout, swa, sparse, indexer, turns_sparse, turns_swa, sc,
            arena, arena_len, stage, stage_size, stage_ev, swap_ev, swap_pending: false, ferry, n_slots, vram_slot, slot_expert, heat: vec![0.0; all], copy, keep_ram, gpu_us, share,
            nextn_h, nextn_pos: 0, draft_hidden, draft_kv, draft_idx, last_n: 0, near_buf, row_bytes, own_vram,
            lat_host: hip::host_alloc(PVT * LATENT * 4, true) as *mut f32, outs: hip::host_alloc(PVT * KX * LATENT * 4, true) as *mut f32, route_host: hip::host_alloc(PVT * 128, true) as *mut Route,
            cpu_mid: vec![0.0; PVT * KX * M],
            sample_out: unsafe { let p = hip::host_alloc(VT * 64, true); std::ptr::write_bytes(p, 0, VT * 64); p }, draw_seq: std::cell::Cell::new(0),
            chunk_groups: vec![], chunk_pairs: vec![], chunk_need: vec![],
            tokens: vec![], marks: vec![], parked: vec![], splits: vec![], passing_n: 0,
            cancel: Arc::new(AtomicBool::new(false)), usual: 0..0, sources_text: vec![], stats: Stats::default(),
            times: [0.0; 6], pictures: vec![], eyes: None, mrope, tpos: vec![], next_pos: 0, clock: 0, profiling: false, block_secs: [0.0; BLOCKS], block_count: 0,
        })
    }

    /// Mode for Hy4: M-RoPE when the file declares sections or a prompt carries pictures; text-only runs on a file without
    /// section metadata keep the reference's normal consecutive-pair RoPE.
    fn want_mrope(&self) -> bool { self.m.rope_sections || !self.pictures.is_empty() }
    fn sync_mode(&mut self) {
        let want = self.want_mrope();
        if want != self.mrope { self.mrope = want; self.reset(); self.parked.clear(); }
    }
    fn picture_at(&self, idx: usize) -> Option<(&Picture, usize)> {
        self.pictures.iter().find_map(|(at, p)| (idx >= *at && idx < *at + p.tokens()).then_some((p.as_ref(), idx - *at)))
    }
    /// Positions [t, y, x] for `toks` starting at token index `pos0`, and the next temporal clock.
    /// Picture tokens share the starting temporal coordinate and advance the clock by max(ow+1, oh).
    fn positions_for(&self, toks: &[u32], pos0: usize) -> (Vec<[i32; 3]>, i32) {
        let mut out = Vec::with_capacity(toks.len());
        let mut next = self.next_pos;
        for (i, &t) in toks.iter().enumerate() {
            let abs = pos0 + i;
            if let Some((p, loc)) = self.picture_at(abs) {
                out.push(graph::picture_position(next, p.gw, p.gh, loc));
                if loc + 1 == p.tokens() { next += graph::picture_advance(p.gw, p.gh); }
            } else {
                if t >> 31 == 1 { panic!("Hy4 picture token at {abs} has no picture span"); }
                out.push([next, next, next]);
                next += 1;
            }
        }
        (out, next)
    }
    /// First token index of the temporal SWA window for each token of a chunk (monotonic positions).
    fn swa_starts(&self, pos_info: &[[i32; 3]], pos0: usize) -> Vec<i32> {
        let window = model::SWA as i32;
        let mut out = Vec::with_capacity(pos_info.len());
        for i in 0..pos_info.len() {
            let t = pos_info[i][0];
            let thresh = t - (window - 1);
            let mut start = self.tpos.partition_point(|&x| x < thresh);
            if start == self.tpos.len() {
                start = pos0 + pos_info[..=i].partition_point(|p| p[0] < thresh);
            }
            if start > pos0 + i { start = pos0 + i; }
            let n = pos0 + i - start + 1;
            assert!(n <= SWA_RING, "Hy4 SWA window holds {n} tokens, more than {SWA_RING}");
            out.push(start as i32);
        }
        out
    }
    fn update_pool_pos(&self, pos_info: &[[i32; 3]], pos0: usize) {
        for (i, p) in pos_info.iter().enumerate() {
            let abs = pos0 + i;
            if abs % KPOOL == 0 {
                let group = abs / KPOOL;
                self.s.copy_h2d(self.sc.pool_pos + (group * 3 * 4) as Ptr, p.as_ptr() as _, 12);
            }
        }
    }
    fn read_picture(&mut self, p: &Picture) -> Result<(), String> {
        if p.seen().is_some() { return Ok(()); }
        let eyes = self.eyes.as_ref().ok_or("there is no Hy4 picture reader loaded")?;
        let need = Eyes::room(p);
        let at = hip::try_malloc(need).map_err(|e| format!("a Hy4 picture needs {:.2} GiB of free VRAM: {e}", need as f64 / GIB as f64))?;
        let copy = Stream::new();
        let ferry = Ferry::new();
        self.s.sync();
        eyes.read(p, at, self.s, copy, &ferry);
        self.s.sync();
        hip::free(at);
        Ok(())
    }

    fn next_seq(&self) -> u32 { let seq = self.draw_seq.get().wrapping_add(1).max(1); self.draw_seq.set(seq); seq }
    /// Launches the sampling kernels for `n` rows starting at `row0`; the tokens wait in `sample_out` after a sync.
    fn draw(&self, row0: usize, n: usize, sp: &Sampling, us: &[f32], seq: u32) {
        let (k, sc, s) = (self.kern, &self.sc, HS(self.s));
        let mode = draw_mode(sp);
        for off in (0..n).step_by(SAMPLE_ROWS) {
            let m = (n - off).min(SAMPLE_ROWS);
            let r = row0 + off;
            let mut u = [0f32; SAMPLE_ROWS];
            for i in 0..m { u[i] = us.get(off + i).copied().unwrap_or(0.0); }
            let lg = sc.logits + (r * LOGITS * 4) as Ptr;
            let a = SampleA {
                logits: lg, red: sc.red + (r * 512 * 4) as Ptr, list: sc.cand + (r * 2048 * 4) as Ptr,
                token: sc.tok + (r * 4) as Ptr, out: unsafe { self.sample_out.add(r * 64) } as Ptr, seq, mode,
                top_k: sp.top_k, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 1.0 }, top_p: sp.top_p, min_p: sp.min_p, u,
            };
            let tn = m as u32;
            s.launch(k.s_max, (64, tn), 256, &a);
            if mode == 0 {
                s.launch(k.s_sum, (64, tn), 256, &a);
                let mut tp = SampleTopArgs {
                    v: lg, hist: sc.hist + (r * 2048 * 4) as Ptr, meta: sc.meta + (r * 16) as Ptr, cnt: sc.cnt + (r * 1024) as Ptr,
                    out: sc.cand + (r * 2048 * 4) as Ptr, stride: LOGITS as i32, n0: LOGITS as i32, inc: 0, level: 0,
                };
                let g = ((LOGITS as u32).div_ceil(8192), tn);
                for level in 0..3 { tp.level = level; s.launch(k.t_hist, g, 256, &tp); s.launch(k.t_pick, (1, tn), 32, &tp); }
                s.launch(k.t_count, g, 256, &tp);
                s.launch(k.t_emit, g, 256, &tp);
            } else if mode == 2 {
                s.launch(k.s_gum, (64, tn), 256, &a);
            }
            s.launch(k.s_pick, (1, tn), 256, &a);
        }
    }
    /// Reads the token drawn for `row` after a sync; None means the nucleus was wider than the 2048 candidates.
    fn drawn(&self, row: usize, _seq: u32) -> Option<u32> {
        let o = unsafe { &*(self.sample_out.add(row * 64) as *const SampleOut) };
        if unsafe { std::ptr::read_volatile(&o.overflow) } != 0 { None } else { Some(unsafe { std::ptr::read_volatile(&o.token) }) }
    }
    /// Device address of an expert's resident VRAM slot, or 0 when it must be staged or the CPU has it alone.
    fn expert_ptr(&self, eid: usize) -> Ptr {
        if eid < self.vram_slot.len() {
            let s = self.vram_slot[eid];
            if s >= 0 { return self.arena + self.m.store.sizes.at(s as usize) as Ptr; }
        }
        0
    }
    /// Copies one expert's bytes into VRAM through the copy engine, never by a compute kernel reading host memory.
    fn copy_expert(&self, stream: &Stream, dst: Ptr, eid: usize) {
        let (src, n) = (self.m.store.at(eid), self.m.size(eid));
        if self.m.store.is_locked(eid) { stream.copy_h2d(dst, src, n); }
        else { self.ferry.copy_h2d(stream, dst, src, n); }
    }
    /// Computes the CPU's routed experts in parts, so every thread helps with each expert instead of waiting for one.
    fn cpu_experts(&self, tasks: &[(usize, usize, usize)], mid: *mut f32) {
        let n = tasks.len();
        if n == 0 { return; }
        let (par, pieces) = (super::maths::PARTS, super::maths::PIECES);
        let tp = tasks.as_ptr() as usize;
        let mid = mid as usize;
        let model = &self.m;
        self.pool.run(n * par, &|j| unsafe {
            let p = j / par;
            let q = j % par;
            let (eid, xp, _) = *(tp as *const (usize, usize, usize)).add(p);
            super::maths::layer1(model.weights(eid), xp as *const f32, q * M / par, (q + 1) * M / par, (mid + p * M * 4) as *mut f32);
        });
        self.pool.run(n * pieces, &|j| unsafe {
            let p = j / pieces;
            let q = j % pieces;
            let (eid, _, yp) = *(tp as *const (usize, usize, usize)).add(p);
            super::maths::layer2(model.weights(eid), (mid + p * M * 4) as *const f32, q, yp as *mut f32);
        });
    }
    /// Which ranks of a token's route the GPU computes (VRAM slots and, when the split pays, page-locked RAM place); also how many go to the CPU.
    fn score(&self, e: usize) -> f32 { self.heat[e] + 0.04 * model::prior(e) }
    fn route_mask(&self, layer_base: usize, ids: &[u32; KX]) -> (u32, u64) {
        let (mut mask, mut cold, mut can) = (0u32, 0usize, 0usize);
        let mut cand = [0usize; KX];
        for k in 0..KX {
            let eid = layer_base + ids[k] as usize;
            if eid < self.vram_slot.len() && self.vram_slot[eid] >= 0 { mask |= 1 << k; continue; }
            cold += 1;
            if self.share.is_some() && self.m.store.has(eid) { cand[can] = k; can += 1; }
        }
        let mut take = 0usize;
        if let Some((cpu, gpu, _)) = self.share {
            // The CPU only takes experts when one of its experts is cheaper than one staged for the GPU;
            // otherwise both would fight over the same memory bandwidth and the GPU alone is faster.
            if cpu < gpu {
                while take < can && gpu * (take + 1) as f32 <= cpu * (cold - take) as f32 { take += 1; }
            } else {
                take = can;
            }
            for j in 0..take { mask |= 1 << cand[j]; }
        }
        (mask, cold as u64)
    }
    /// Swap the coldest VRAM slots for hotter RAM experts of the same class.
    fn rebalance(&mut self) {
        if self.swap_pending { self.swap_ev.wait(); self.swap_pending = false; }
        if self.opt.swaps == 0 || self.n_slots == 0 { return; }
        let cap = if self.keep_ram { self.opt.swaps } else { self.opt.swaps.min(16) };
        if !self.keep_ram { self.s.sync(); }
        let classes = self.m.store.sizes.classes();
        let trunk_all = (model::MOE_COUNT * EXPERTS).min(self.m.all());
        let mut hot: Vec<Vec<(f32, usize)>> = vec![Vec::new(); classes];
        for e in 0..trunk_all {
            if self.vram_slot[e] < 0 && model::Model::gpu_kind(self.m.kinds[e / EXPERTS]) && self.m.store.has(e) {
                hot[self.m.class(e) as usize].push((self.score(e), e));
            }
        }
        let mut cold: Vec<Vec<(f32, usize)>> = vec![Vec::new(); classes];
        for s in 0..self.n_slots {
            let e = self.slot_expert[s];
            if e >= 0 { cold[self.m.store.sizes.class(s) as usize].push((self.score(e as usize), s)); }
        }
        for (h, c) in hot.iter_mut().zip(cold.iter_mut()) {
            let nh = cap.min(h.len());
            if h.len() > nh {
                h.select_nth_unstable_by(nh, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                h.truncate(nh);
            }
            let nc = cap.min(c.len());
            if c.len() > nc {
                c.select_nth_unstable_by(nc, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                c.truncate(nc);
            }
            h.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            c.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        let mut done = 0usize;
        for class in 0..classes {
            let mut hi = 0usize;
            let mut ci = 0usize;
            while done < cap && hi < hot[class].len() && ci < cold[class].len() {
                let (hh, hot_e) = hot[class][hi];
                let (ch, s) = cold[class][ci];
                if hh < ch * 1.25 + 0.008 { break; }
                let old = self.slot_expert[s];
                if old < 0 || self.vram_slot[hot_e] >= 0 || !self.m.store.has(hot_e) { hi += 1; continue; }
                let old = old as usize;
                let hot_size = self.m.size(hot_e);
                let slot_ptr = self.arena + self.m.store.sizes.at(s) as Ptr;
                if self.keep_ram {
                    // The old expert keeps its RAM copy; copy only the newcomer over the VRAM slot on the copy stream.
                    self.copy_expert(&self.copy, slot_ptr, hot_e);
                } else {
                    let old_size = self.m.size(old);
                    let Some((p_old, dst_old, _)) = self.m.store.take(class as u8) else { break; };
                    let Some(src) = self.m.store.seat(hot_e) else { self.m.store.give_back(class as u8, p_old); hi += 1; continue; };
                    self.copy.copy_d2h(dst_old, slot_ptr, old_size);
                    self.copy.copy_h2d(slot_ptr, src, hot_size);
                    self.copy.sync();
                    self.m.store.put(old, p_old);
                    self.m.store.release(hot_e);
                }
                self.slot_expert[s] = hot_e as i32;
                self.vram_slot[old] = -1;
                self.vram_slot[hot_e] = s as i32;
                self.stats.swaps += 1;
                done += 1;
                hi += 1;
                ci += 1;
            }
        }
        if self.keep_ram && done > 0 {
            self.copy.record(self.swap_ev);
            self.swap_pending = true;
        }
    }

    /// One token through block 42 (nextn/MTP): takes the trunk hidden state of the previous token and the next token,
    /// writes the draft head's attention/indexer caches at `pos`, and leaves the normalized draft hidden state in `draft_hidden`.
    fn nextn_step(&self, hidden: Ptr, token: u32, pos: usize, temporal: i32, want_logits: bool) -> Option<Vec<f32>> {
        let model = &self.m;
        let nx = model.nextn.as_ref().expect("nextn block is not loaded");
        let sc = &self.sc;
        let s = HS(self.s);
        let kern = self.kern;
        let dkv = self.draft_kv;
        let didx = self.draft_idx;
        let dh_out = self.draft_hidden;
        let mrope = self.mrope as i32;
        let turns = self.turns_sparse;
        let p3 = [temporal, temporal, temporal];
        let (e_ptr, h_ptr) = (sc.cur2, sc.cur_h);
        let cur = sc.cur;
        s.launch(kern.d_embed, (1, 1), 128, &EmbedArgs { table: model.embed_dev, y: sc.st, row: token });
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.st, w: nx.enorm, y: e_ptr, n: H as i32, rows: 1, eps: NORM_EPS });
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: hidden, w: nx.hnorm, y: h_ptr, n: H as i32, rows: 1, eps: NORM_EPS });
        s.launch(kern.d_q8, ((H / 8) as u32, 1), 256, &Q8Args { w: nx.join_e.w, s: nx.join_e.s, x: e_ptr, y: cur, k: H as i32, rows: H as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_q8, ((H / 8) as u32, 1), 256, &Q8Args { w: nx.join_h.w, s: nx.join_h.s, x: h_ptr, y: cur, k: H as i32, rows: H as i32, scale: 1.0, bias: cur });
        let att = &nx.attn;
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: cur, w: att.norm, y: sc.xn, n: H as i32, rows: 1, eps: NORM_EPS });
        s.launch(kern.d_q8, ((QR / 8) as u32, 1), 256, &Q8Args { w: att.q_a.w, s: att.q_a.s, x: sc.xn, y: sc.qr_raw, k: H as i32, rows: QR as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.qr_raw, w: att.q_a_norm, y: sc.qr, n: QR as i32, rows: 1, eps: NORM_EPS });
        let qrows = HEADS_SPARSE * KEY_MLA;
        s.launch(kern.d_q8, ((qrows / 8) as u32, 1), 256, &Q8Args { w: att.q_b.w, s: att.q_b.s, x: sc.qr, y: sc.qraw, k: QR as i32, rows: qrows as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_rope, (HEADS_SPARSE as u32, 1), 32, &RopeArgs { x: sc.qraw, turns, pos: 0, p0: p3[0], p1: p3[1], p2: p3[2], n: HEADS_SPARSE as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope });
        s.launch(kern.d_absorb_q, ((HEADS_SPARSE * (KVR / 8)) as u32, 1), 256, &AbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: HEADS_SPARSE as i32 });
        s.launch(kern.d_q8, ((KEY_LEN / 8) as u32, 1), 256, &Q8Args { w: att.kv_a_mqa.w, s: att.kv_a_mqa.s, x: sc.xn, y: sc.kvraw, k: H as i32, rows: KEY_LEN as i32, scale: 1.0, bias: 0 });
        let kv_dst = dkv + (pos * KV_BYTES) as Ptr;
        s.launch(kern.d_mla_kv, (1, 1), 256, &MlaKvArgs { raw: sc.kvraw, norm: att.kv_a_norm, out: kv_dst, turns, pos: 0, p0: p3[0], p1: p3[1], p2: p3[2], n: 1, mrope });
        let ix = att.indexer.as_ref().expect("nextn block has an indexer");
        let sel = (pos / KPOOL) as i32;
        s.launch(kern.d_q8, ((INDEXER_HEADS * INDEXER_KEY / 8) as u32, 1), 256, &Q8Args { w: ix.attn_q_b.w, s: ix.attn_q_b.s, x: sc.qr, y: sc.idx_q, k: QR as i32, rows: (INDEXER_HEADS * INDEXER_KEY) as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_rope, (INDEXER_HEADS as u32, 1), 32, &RopeArgs { x: sc.idx_q, turns, pos: 0, p0: p3[0], p1: p3[1], p2: p3[2], n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope });
        s.launch(kern.d_q8, ((INDEXER_KEY / 8) as u32, 1), 256, &Q8Args { w: ix.attn_k.w, s: ix.attn_k.s, x: sc.xn, y: sc.idx_ik_raw, k: H as i32, rows: INDEXER_KEY as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.idx_ik_raw, w: ix.k_norm, y: sc.idx_ik, n: INDEXER_KEY as i32, rows: 1, eps: NORM_EPS });
        s.launch(kern.d_indexer_store, ((2 * INDEXER_KEY / 8) as u32, 1), 256, &IdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, out: didx + (pos * IDX_BYTES) as Ptr });
        let iw_scale = 1.0f32 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt();
        s.launch(kern.d_indexer_weights, (1, 1), 256, &IdxWArgs { w: ix.proj, x: sc.xn, out: sc.idx_w, scale: iw_scale });
        if pos % KPOOL == 0 { s.copy_h2d(sc.pool_pos + ((pos / KPOOL) * 3 * 4) as Ptr, p3.as_ptr() as _, 12); }
        let b0 = ((pos / KPOOL) * KPOOL) as u32;
        let tail: [u32; 4] = [b0, (b0 + 1).min(pos as u32), (b0 + 2).min(pos as u32), (b0 + 3).min(pos as u32)];
        s.copy_h2d(sc.tail, tail.as_ptr() as _, 16);
        if sel > 0 {
            let g = sel as u32;
            s.launch(kern.d_indexer_pool, (g.div_ceil(8), 1), 256, &IdxPoolArgs { cache: didx, cells: sc.pool_cells, ape: ix.comp_ape, out: sc.pool_raw, n: sel });
            s.launch(kern.d_pool_norm, (g.div_ceil(8), 1), 256, &PoolNormArgs { x: sc.pool_raw, w: ix.comp_norm, y: sc.pool_norm, n: sel });
            s.launch(kern.d_rope, (g, 1), 32, &RopeArgs { x: sc.pool_norm, turns, pos: sc.pool_pos, p0: 0, p1: 0, p2: 0, n: sel, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope });
            s.launch(kern.d_indexer_score, (g.div_ceil(8), 1), 256, &IdxScoreArgs { q: sc.idx_q, keys: sc.pool_norm, w: sc.idx_w, mask: sc.pool_mask, out: sc.scores, n: sel });
        }
        s.launch(kern.d_indexer_topk, (1, 1), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail, out: sc.selected, n: sel });
        s.launch(kern.d_attn_sparse, (HEADS_SPARSE as u32, 1), 256, &AttnSparseArgs { q: sc.qcur, cache: dkv, cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32 });
        let vdim = HEADS_SPARSE * VAL_MLA;
        s.launch(kern.d_q8, ((vdim / 8) as u32, 1), 256, &Q8Args { w: att.gate.w, s: att.gate.s, x: sc.xn, y: sc.gate_logits, k: H as i32, rows: vdim as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_gate_mul, (vdim.div_ceil(256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: vdim as i32 });
        s.launch(kern.d_q8, ((H / 8) as u32, 1), 256, &Q8Args { w: att.output.w, s: att.output.s, x: sc.attn_lat, y: sc.attn_out, k: vdim as i32, rows: H as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.attn_out, w: att.post_norm, y: sc.attn_post, n: H as i32, rows: 1, eps: NORM_EPS });
        s.launch(kern.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: cur, b: sc.attn_post, n: H as i32 });
        let moe = &nx.moe;
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: cur, w: nx.ffn_norm, y: sc.xn, n: H as i32, rows: 1, eps: NORM_EPS });
        s.launch(kern.d_f32_rows, ((EXPERTS / 8) as u32, 1), 256, &F32RowsArgs { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32 });
        s.launch(kern.d_route, (1, 1), 32, &RouteArgs { logits: sc.route_logits, bias: moe.bias, route: sc.route, t: 1 });
        s.launch(kern.d_routed_down, ((LATENT / 8) as u32, 1), 256, &Q8VecArgs { w: moe.routed_down.w, s: moe.routed_down.s, x: sc.xn, y: sc.lat_in });
        s.sync();
        let mut rbytes = vec![0u8; 128];
        let mut lat_bytes = vec![0u8; LATENT * 4];
        s.copy_d2h(rbytes.as_mut_ptr(), sc.route, 128);
        s.copy_d2h(lat_bytes.as_mut_ptr(), sc.lat_in, LATENT * 4);
        s.sync();
        let mut route = Route::default();
        unsafe { std::ptr::copy_nonoverlapping(rbytes.as_ptr(), &mut route as *mut Route as *mut u8, 128); }
        let mut lat_host = vec![0f32; LATENT];
        for (i, b4) in lat_bytes.chunks_exact(4).enumerate() { lat_host[i] = f32::from_le_bytes(b4.try_into().unwrap()); }
        let mut outs = vec![0f32; KX * LATENT];
        let out_base = outs.as_mut_ptr() as usize;
        let xptr = lat_host.as_ptr() as usize;
        let kx_ids = route.ids;
        let layer_base = (model.kinds.len() - 1) * EXPERTS;
        if model.store.on_ssd {
            let need: Vec<usize> = kx_ids.iter().map(|&e| layer_base + e as usize).collect();
            model.ensure_loaded(&need).expect("loading Hy4 nextn experts from the SSD");
        }
        let pool = &self.pool;
        pool.run(KX, &|i| {
            let eid = layer_base + kx_ids[i] as usize;
            let out_ptr = (out_base + i * LATENT * 4) as *mut f32;
            let e = model.weights(eid);
            EXP_TMP.with(|c| {
                let mut tmp = c.borrow_mut();
                unsafe { super::maths::expert_one(e, xptr as *const f32, out_ptr, &mut tmp); }
            });
        });
        let mut moe_out = vec![0f32; LATENT];
        for i in 0..KX {
            let w = route.wts[i];
            let src = &outs[i * LATENT..(i + 1) * LATENT];
            for (o, &v) in moe_out.iter_mut().zip(src) { *o += w * v; }
        }
        s.copy_h2d(sc.lat_out, moe_out.as_ptr() as _, LATENT * 4);
        s.launch(kern.d_routed_up, ((H / 8) as u32, 1), 256, &Q8VecArgs { w: moe.routed_up.w, s: moe.routed_up.s, x: sc.lat_out, y: sc.routed_full });
        s.launch(kern.d_q8_glu, ((M / 8) as u32, 1), 256, &Q8GluArgs { gw: moe.shared_gate.w, gs: moe.shared_gate.s, uw: moe.shared_up.w, us: moe.shared_up.s, x: sc.xn, mid: sc.shared_mid, k: H as i32, rows: M as i32 });
        s.launch(kern.d_q8, ((H / 8) as u32, 1), 256, &Q8Args { w: moe.shared_down.w, s: moe.shared_down.s, x: sc.shared_mid, y: sc.shared_out, k: M as i32, rows: H as i32, scale: 1.0, bias: 0 });
        s.launch(kern.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.routed_full, b: sc.shared_out, n: H as i32 });
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.routed_full, w: nx.post_ffw_norm, y: sc.ffn_post, n: H as i32, rows: 1, eps: NORM_EPS });
        s.launch(kern.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: cur, b: sc.ffn_post, n: H as i32 });
        s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: cur, w: nx.head_norm, y: dh_out, n: H as i32, rows: 1, eps: NORM_EPS });
        if want_logits {
            s.launch(kern.d_head_bf16, (VOCAB.div_ceil(8) as u32, 1), 256, &HeadArgs { w: model.head.w, x: dh_out, y: sc.logits, k: H as i32, rows: VOCAB as i32, scale: 1.0 });
            s.sync();
            let mut v = vec![0f32; VOCAB];
            s.copy_d2h(v.as_mut_ptr() as *mut u8, sc.logits, VOCAB * 4);
            s.sync();
            Some(v)
        } else { None }
    }

    /// Runs the nextn block over the `c` just-processed tokens' hidden states (in `nextn_h`) and their following tokens.
    fn prime_draft(&self, pos0: usize, c: usize, next_tok: u32) {
        if self.m.nextn.is_none() || c == 0 { return; }
        let _hot = Hot::new(&self.pool);
        for j in 0..c {
            let p = pos0 + j;
            let tok = if p + 1 < self.tokens.len() { self.tokens[p + 1] } else { next_tok };
            let temporal = self.tpos[p];
            let hidden = self.nextn_h + ((j * H * 4) as Ptr);
            let _ = self.nextn_step(hidden, tok, p, temporal, false);
        }
    }

    /// Lists up to `most` draft guesses after `input`, replaying the pairs of the last trunk pass first.
    fn draft_guesses(&self, input: u32, most: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(most);
        if most == 0 || self.last_n == 0 || self.m.nextn.is_none() { return out; }
        let _hot = Hot::new(&self.pool);
        let l = self.tokens.len();
        let c = self.last_n.min(l).min(VT);
        if c == 0 { return out; }
        let pos_for = |p: usize| -> i32 {
            if p < self.tpos.len() { self.tpos[p] } else { self.next_pos + (p - l) as i32 }
        };
        let mut logits = None;
        for j in 0..c {
            let p = l - c + j;
            let tok = if p + 1 < l { self.tokens[p + 1] } else { input };
            let row = p.checked_sub(self.nextn_pos).expect("draft hidden state before the last pass");
            let hidden = self.nextn_h + ((row * H * 4) as Ptr);
            logits = self.nextn_step(hidden, tok, p, pos_for(p), j + 1 == c);
        }
        let mut logits = logits;
        loop {
            let lg = logits.take().expect("draft logits after the last pair");
            let mut best = (f32::NEG_INFINITY, 0u32);
            for (i, &v) in lg.iter().enumerate() { if v > best.0 { best = (v, i as u32); } }
            out.push(best.1);
            if out.len() == most { break; }
            let p = l - 1 + out.len();
            logits = self.nextn_step(self.draft_hidden, best.1, p, pos_for(p), true);
        }
        out
    }

    fn process(&mut self, tok: u32, want: Ask) -> (Option<Vec<f32>>, Option<u32>) {
        let _hot = Hot::new(&self.pool);
        let seq = self.next_seq();
        let pos = self.tokens.len();
        if pos >= self.ctx { panic!("Hy4 context is full: {} tokens", self.ctx); }
        let (posv, new_pos) = self.positions_for(&[tok], pos);
        let p3 = posv[0];
        let (mrope, start) = (self.mrope as i32, self.swa_starts(&posv, pos)[0]);
        self.update_pool_pos(&posv, pos);
        let lat_host = unsafe { std::slice::from_raw_parts_mut(self.lat_host, LATENT) };
        let outs = unsafe { std::slice::from_raw_parts_mut(self.outs, KX * LATENT) };
        let route_host = self.route_host;
        let model = &self.m;
        let sc = &self.sc;
        let nextn_h = self.nextn_h;
        let s = HS(self.s);
        let kern = self.kern;
        let layout = self.layout;
        let t_start = Instant::now();
        // Engram rows for this token: current and two previous history tokens.
        let near = [Some(tok), pos.checked_sub(1).map(|p| self.tokens[p]), pos.checked_sub(2).map(|p| self.tokens[p])];
        let (rows, valid) = graph::row_ids(&model.table, near);
        let row_bytes = self.row_bytes;
        let near_bytes = row_bytes * graph::ROWS_PER_TOKEN;
        let engram_kind = if model.table_ty == crate::gguf::IQ4_NL { 1 } else { 0 };
        let batch = model.rows.fetch(&rows, Some(self.near_buf as *mut u8));
        if tok >> 31 == 0 {
            s.launch(kern.d_embed, (1, 1), 128, &EmbedArgs { table: model.embed_dev, y: sc.st, row: tok });
        } else {
            let (pic, loc) = self.picture_at(pos).expect("Hy4 picture token has no picture span");
            let seen = pic.seen().expect("picture read before the prompt");
            let row = &seen[loc * H..(loc + 1) * H];
            s.copy_h2d(sc.pic_buf, row.as_ptr() as _, H * 4);
            s.launch(kern.d_put4, (1, 1), 256, &Put4Args { x: sc.pic_buf, st: sc.st, t: 1 });
        }
        s.copy_h2d(sc.valid, valid.as_ptr() as _, 16 * 4);
        // Tail pool of the current group: the members already present, the rest repeated as the current cell.
        let group = pos / KPOOL;
        let b0 = (group * KPOOL) as u32;
        let tail: [u32; 4] = [b0, (b0 + 1).min(pos as u32), (b0 + 2).min(pos as u32), (b0 + 3).min(pos as u32)];
        s.copy_h2d(sc.tail, tail.as_ptr() as _, 16);
        batch.wait();
        s.copy_h2d(sc.eng_rows, self.near_buf as *const u8, near_bytes);
        let mut cpu_us = 0u64;
        let mut used: Vec<usize> = Vec::with_capacity((BLOCKS - 1) * KX);
        let mut cold_total = 0u64;
        for b in 0..BLOCKS {
            let tb = Instant::now();
            let blk = &model.blocks[b];
            let sparse = model::is_sparse(b);
            let heads = model::head_count(b);
            let turns = if sparse { self.turns_sparse } else { self.turns_swa };
            if let Some(eng) = &blk.engram {
                let mi = model::engram_index(b).unwrap();
                let rows_ptr = sc.eng_rows + (mi * ENGRAM_COLS * row_bytes) as Ptr;
                s.launch(kern.d_engram_norm, (1, 1), 256, &EngramNormArgs { rows: rows_ptr, norm: eng.lookup_norm, valid: sc.valid, y: sc.eng_norm, t: 1, row_stride: near_bytes as i32, row_bytes: row_bytes as i32, kind: engram_kind });
                s.launch(kern.d_engram_kv, ((5 * H / 8) as u32, 1), 256, &EngramKvArgs { w: eng.kv.w, s: eng.kv.s, r: sc.eng_norm, bias: eng.kv_b, kv: sc.eng_kv });
                s.launch(kern.d_engram_delta, (1, 1), 256, &EngramDeltaArgs { st: sc.st, kv: sc.eng_kv, gate: eng.gate, pre_gamma: eng.pre_gamma, hc_scale: eng.hc_scale, valid: sc.valid, t: 1 });
            }
            // Attention half.
            let hc = &blk.hc_attn;
            s.launch(kern.d_ihc_pre, (1, 1), 256, &IhcPreArgs { h: sc.st, f: hc.func, scale: hc.scale, base: hc.base, cur: sc.cur, mix: sc.mix1, n: H as i32, t: 1 });
            s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.cur, w: blk.attn.norm, y: sc.xn, n: H as i32, rows: 1, eps: NORM_EPS });
            let att = &blk.attn;
            s.launch(kern.d_q8, ((QR / 8) as u32, 1), 256, &Q8Args { w: att.q_a.w, s: att.q_a.s, x: sc.xn, y: sc.qr_raw, k: H as i32, rows: QR as i32, scale: 1.0, bias: 0 });
            s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.qr_raw, w: att.q_a_norm, y: sc.qr, n: QR as i32, rows: 1, eps: NORM_EPS });
            let qrows = heads * KEY_MLA;
            s.launch(kern.d_q8, ((qrows / 8) as u32, 1), 256, &Q8Args { w: att.q_b.w, s: att.q_b.s, x: sc.qr, y: sc.qraw, k: QR as i32, rows: qrows as i32, scale: 1.0, bias: 0 });
            s.launch(kern.d_rope, (heads as u32, 1), 32, &RopeArgs { x: sc.qraw, turns, pos: 0, p0: p3[0], p1: p3[1], p2: p3[2], n: heads as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope });
            s.launch(kern.d_absorb_q, ((heads * (KVR / 8)) as u32, 1), 256, &AbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32 });
            s.launch(kern.d_q8, ((KEY_LEN / 8) as u32, 1), 256, &Q8Args { w: att.kv_a_mqa.w, s: att.kv_a_mqa.s, x: sc.xn, y: sc.kvraw, k: H as i32, rows: KEY_LEN as i32, scale: 1.0, bias: 0 });
            let kv_dst = if sparse { layout.sparse_slot(b, pos).unwrap() } else { layout.swa_slot(b, pos).unwrap() };
            s.launch(kern.d_mla_kv, (1, 1), 256, &MlaKvArgs { raw: sc.kvraw, norm: att.kv_a_norm, out: kv_dst, turns, pos: 0, p0: p3[0], p1: p3[1], p2: p3[2], n: 1, mrope });
            if !sparse {
                s.launch(kern.d_attn_swa, (HEADS_SWA as u32, 1), 256, &AttnSwaArgs { q: sc.qcur, ring: layout.swa_base(b).unwrap(), sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, work: sc.swa_work, pos: pos as i32, start });
            } else {
                let ix = att.indexer.as_ref().expect("sparse block has an indexer");
                let sel = (pos / KPOOL) as i32;
                s.launch(kern.d_q8, ((INDEXER_HEADS * INDEXER_KEY / 8) as u32, 1), 256, &Q8Args { w: ix.attn_q_b.w, s: ix.attn_q_b.s, x: sc.qr, y: sc.idx_q, k: QR as i32, rows: (INDEXER_HEADS * INDEXER_KEY) as i32, scale: 1.0, bias: 0 });
                s.launch(kern.d_rope, (INDEXER_HEADS as u32, 1), 32, &RopeArgs { x: sc.idx_q, turns, pos: 0, p0: p3[0], p1: p3[1], p2: p3[2], n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope });
                s.launch(kern.d_q8, ((INDEXER_KEY / 8) as u32, 1), 256, &Q8Args { w: ix.attn_k.w, s: ix.attn_k.s, x: sc.xn, y: sc.idx_ik_raw, k: H as i32, rows: INDEXER_KEY as i32, scale: 1.0, bias: 0 });
                s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.idx_ik_raw, w: ix.k_norm, y: sc.idx_ik, n: INDEXER_KEY as i32, rows: 1, eps: NORM_EPS });
                s.launch(kern.d_indexer_store, ((2 * INDEXER_KEY / 8) as u32, 1), 256, &IdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: layout.indexer_slot(b, pos).unwrap() });
                let iw_scale = 1.0f32 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt();
                s.launch(kern.d_indexer_weights, (1, 1), 256, &IdxWArgs { w: ix.proj, x: sc.xn, out: sc.idx_w, scale: iw_scale });
                if sel > 0 {
                    let g = sel as u32;
                    let idx_base = layout.indexer_slot(b, 0).unwrap();
                    s.launch(kern.d_indexer_pool, (g.div_ceil(8), 1), 256, &IdxPoolArgs { cache: idx_base, cells: sc.pool_cells, ape: ix.comp_ape, out: sc.pool_raw, n: sel });
                    s.launch(kern.d_pool_norm, (g.div_ceil(8), 1), 256, &PoolNormArgs { x: sc.pool_raw, w: ix.comp_norm, y: sc.pool_norm, n: sel });
                    s.launch(kern.d_rope, (g, 1), 32, &RopeArgs { x: sc.pool_norm, turns, pos: sc.pool_pos, p0: 0, p1: 0, p2: 0, n: sel, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope });
                    s.launch(kern.d_indexer_score, (g.div_ceil(8), 1), 256, &IdxScoreArgs { q: sc.idx_q, keys: sc.pool_norm, w: sc.idx_w, mask: sc.pool_mask, out: sc.scores, n: sel });
                }
                s.launch(kern.d_indexer_topk, (1, 1), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail, out: sc.selected, n: sel });
                s.launch(kern.d_attn_sparse, (HEADS_SPARSE as u32, 1), 256, &AttnSparseArgs { q: sc.qcur, cache: layout.sparse_slot(b, 0).unwrap(), cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32 });
            }
            let vdim = heads * VAL_MLA;
            s.launch(kern.d_q8, ((vdim / 8) as u32, 1), 256, &Q8Args { w: att.gate.w, s: att.gate.s, x: sc.xn, y: sc.gate_logits, k: H as i32, rows: vdim as i32, scale: 1.0, bias: 0 });
            s.launch(kern.d_gate_mul, (vdim.div_ceil(256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: vdim as i32 });
            s.launch(kern.d_q8, ((H / 8) as u32, 1), 256, &Q8Args { w: att.output.w, s: att.output.s, x: sc.attn_lat, y: sc.attn_out, k: vdim as i32, rows: H as i32, scale: 1.0, bias: 0 });
            s.launch(kern.d_sandwich, (1, 1), 256, &SandwichArgs { x: sc.attn_out, w: att.post_norm, st: sc.st, post: sc.mix1 + 16, n: H as i32, t: 1 });
            // FFN half.
            let hf = &blk.hc_ffn;
            s.launch(kern.d_ihc_pre, (1, 1), 256, &IhcPreArgs { h: sc.st, f: hf.func, scale: hf.scale, base: hf.base, cur: sc.cur2, mix: sc.mix2, n: H as i32, t: 1 });
            s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.cur2, w: blk.ffn_norm, y: sc.xn, n: H as i32, rows: 1, eps: NORM_EPS });
            let ffn_src;
            match &blk.ffn {
                Ffn::Dense { gate, up, down } => {
                    s.launch(kern.d_q8_glu, ((DENSE_FFN / 8) as u32, 1), 256, &Q8GluArgs { gw: gate.w, gs: gate.s, uw: up.w, us: up.s, x: sc.xn, mid: sc.ffn_mid, k: H as i32, rows: DENSE_FFN as i32 });
                    s.launch(kern.d_q8, ((H / 8) as u32, 1), 256, &Q8Args { w: down.w, s: down.s, x: sc.ffn_mid, y: sc.ffn_out, k: DENSE_FFN as i32, rows: H as i32, scale: 1.0, bias: 0 });
                    ffn_src = sc.ffn_out;
                }
                Ffn::Moe(moe) => {
                    s.launch(kern.d_f32_rows, ((EXPERTS / 8) as u32, 1), 256, &F32RowsArgs { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32 });
                    s.launch(kern.d_route, (1, 1), 32, &RouteArgs { logits: sc.route_logits, bias: moe.bias, route: sc.route, t: 1 });
                    s.launch(kern.d_routed_down, ((LATENT / 8) as u32, 1), 256, &Q8VecArgs { w: moe.routed_down.w, s: moe.routed_down.s, x: sc.xn, y: sc.lat_in });
                    // The route and the latent input come to the processor; 16 experts run in parallel on the CPU.
                    s.copy_d2h(route_host as *mut u8, sc.route, 128);
                    s.copy_d2h(lat_host.as_mut_ptr() as *mut u8, sc.lat_in, LATENT * 4);
                    s.sync();
                    let route = unsafe { *route_host };
                    let tc = Instant::now();
                    let out_base = outs.as_mut_ptr() as usize;
                    let xptr = lat_host.as_ptr() as usize;
                    let ids = route.ids;
                    let layer_base = (b - 1) * EXPERTS;
                    let kind = model::Model::kernel_kind(model.kinds[b - 1]);
                    let (mask, cold_cpu) = self.route_mask(layer_base, &ids);
                    cold_total += cold_cpu;
                    let mut wp = [0 as Ptr; KX];
                    let mut whot = [0 as Ptr; KX];
                    let mut tasks = [(0usize, 0usize, 0usize); KX];
                    let mut ncpu = 0usize;
                    let mut staged = 0usize;
                    for k in 0..KX {
                        let eid = layer_base + ids[k] as usize;
                        used.push(eid);
                        if mask & (1 << k) != 0 {
                            let ptr = self.expert_ptr(eid);
                            if ptr != 0 { wp[k] = ptr; whot[k] = ptr; }
                            else {
                                if !self.m.store.has(eid) { self.m.ensure_loaded(&[eid]).expect("loading a Hy4 expert from the SSD"); }
                                assert!(staged < STAGE_SLOTS, "Hy4 staging buffer overflow in decode");
                                let dst = self.stage + (staged * self.stage_size) as Ptr;
                                self.copy_expert(&self.copy, dst, eid);
                                wp[k] = dst;
                                staged += 1;
                            }
                        } else {
                            tasks[ncpu] = (eid, xptr, out_base + k * LATENT * 4);
                            ncpu += 1;
                        }
                    }
                    if staged > 0 { self.copy.record(self.stage_ev); }
                    // The shared expert and resident experts run on the GPU while the copy engine fills the staging slots.
                    s.launch(kern.d_q8_glu, ((M / 8) as u32, 1), 256, &Q8GluArgs { gw: moe.shared_gate.w, gs: moe.shared_gate.s, uw: moe.shared_up.w, us: moe.shared_up.s, x: sc.xn, mid: sc.shared_mid, k: H as i32, rows: M as i32 });
                    s.launch(kern.d_q8, ((H / 8) as u32, 1), 256, &Q8Args { w: moe.shared_down.w, s: moe.shared_down.s, x: sc.shared_mid, y: sc.shared_out, k: M as i32, rows: H as i32, scale: 1.0, bias: 0 });
                    if whot.iter().any(|&p| p != 0) {
                        if self.swap_pending { self.s.wait_event(self.swap_ev); self.swap_pending = false; }
                        s.launch(kern.d_experts1, ((M / 32) as u32, KX as u32), 192, &Experts1Args { w: whot, x: sc.lat_in, mid: sc.expert_mid, kind });
                        s.launch(kern.d_experts2, ((LATENT / 64) as u32, KX as u32), 192, &Experts2Args { w: whot, mid: sc.expert_mid, y: sc.expert_out, kind });
                    }
                    if staged > 0 {
                        self.s.wait_event(self.stage_ev);
                        self.swap_pending = false;
                        let mut wcold = [0 as Ptr; KX];
                        for k in 0..KX { if wp[k] != 0 && whot[k] == 0 { wcold[k] = wp[k]; } }
                        s.launch(kern.d_experts1, ((M / 32) as u32, KX as u32), 192, &Experts1Args { w: wcold, x: sc.lat_in, mid: sc.expert_mid, kind });
                        s.launch(kern.d_experts2, ((LATENT / 64) as u32, KX as u32), 192, &Experts2Args { w: wcold, mid: sc.expert_mid, y: sc.expert_out, kind });
                    }
                    let model_ref = &self.m;
                    if model_ref.store.on_ssd && ncpu > 0 {
                        let need: Vec<usize> = tasks[..ncpu].iter().map(|&(eid, _, _)| eid).collect();
                        model_ref.ensure_loaded(&need).expect("loading Hy4 experts from the SSD");
                    }
                    if ncpu > 0 {
                        let mid = self.cpu_mid.as_mut_ptr();
                        self.cpu_experts(&tasks[..ncpu], mid);
                    }
                    let mut masks = [0u32; VT];
                    masks[0] = mask;
                    s.copy_h2d(sc.host_out, outs.as_ptr() as *const u8, KX * LATENT * 4);
                    s.launch(kern.d_mix, (LATENT.div_ceil(256) as u32, 1), 256, &MixExpertArgs { gpu: sc.expert_out, cpu: sc.host_out, wts: sc.route + 64, y: sc.lat_out, rows: 1, wt_stride: 0, masks });
                    cpu_us += tc.elapsed().as_micros() as u64;
                    s.launch(kern.d_routed_up, ((H / 8) as u32, 1), 256, &Q8VecArgs { w: moe.routed_up.w, s: moe.routed_up.s, x: sc.lat_out, y: sc.routed_full });
                    s.launch(kern.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.routed_full, b: sc.shared_out, n: H as i32 });
                    ffn_src = sc.routed_full;
                }
            }
            s.launch(kern.d_sandwich, (1, 1), 256, &SandwichArgs { x: ffn_src, w: blk.post_ffw_norm, st: sc.st, post: sc.mix2 + 16, n: H as i32, t: 1 });
            if self.profiling { s.sync(); }
            let dt = tb.elapsed().as_secs_f64();
            if self.profiling { self.block_secs[b] += dt; }
        }
        let mut host_logits = None;
        let mut drawn_tok = None;
        let gpu = match want { Ask::Gpu(sp, us) => Some((sp, us)), _ => None };
        let want_logits = !matches!(want, Ask::No);
        if want_logits || model.nextn.is_some() {
            let hm = &model.head_hc;
            let hptr = if model.nextn.is_some() { nextn_h } else { sc.normed };
            s.launch(kern.d_ihc_head, (1, 1), 256, &IhcHeadArgs { h: sc.st, f: hm.func, scale: hm.scale, base: hm.base, y: sc.cur_h, n: H as i32, t: 1 });
            s.launch(kern.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.cur_h, w: model.output_norm, y: hptr, n: H as i32, rows: 1, eps: NORM_EPS });
            if want_logits {
                s.launch(kern.d_head_bf16, (VOCAB.div_ceil(8) as u32, 1), 256, &HeadArgs { w: model.head.w, x: hptr, y: sc.logits, k: H as i32, rows: VOCAB as i32, scale: 1.0 });
                if let Some((sp, us)) = gpu {
                    self.draw(0, 1, sp, us, seq);
                    s.sync();
                    drawn_tok = self.drawn(0, seq);
                    if drawn_tok.is_none() {
                        let mut v = vec![0f32; VOCAB];
                        s.copy_d2h(v.as_mut_ptr() as *mut u8, sc.logits, VOCAB * 4);
                        s.sync();
                        host_logits = Some(v);
                    }
                } else {
                    s.sync();
                    let mut v = vec![0f32; VOCAB];
                    s.copy_d2h(v.as_mut_ptr() as *mut u8, sc.logits, VOCAB * 4);
                    s.sync();
                    host_logits = Some(v);
                }
            } else { s.sync(); }
        } else {
            s.sync();
        }
        self.tokens.push(tok);
        self.tpos.push(p3[0]);
        self.next_pos = new_pos;
        self.nextn_pos = pos;
        self.last_n = if model.nextn.is_some() { 1 } else { 0 };
        let total = t_start.elapsed().as_secs_f64();
        let decay = 1.0 - 1.0 / self.opt.memory.max(1.0);
        for h in &mut self.heat { *h *= decay; }
        for e in used { self.heat[e] += 1.0 - decay; }
        self.stats.passes += 1;
        let moe_lookups = ((BLOCKS - 1) * KX) as u64;
        self.stats.lookups += moe_lookups;
        self.stats.cold += cold_total;
        self.stats.reads += cold_total;
        self.stats.cpu_us += cpu_us;
        self.times[2] += cpu_us as f64 / 1e6;
        self.times[4] += total;
        self.times[5] += total;
        self.block_count += 1;
        drop(_hot);
        let every = std::env::var("PYROCLAST_HY4_REBALANCE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        if every > 0 && self.stats.passes % every as u64 == 0 { self.rebalance(); }
        (host_logits, drawn_tok)
    }

    fn process_chunk(&mut self, toks: &[u32], want: Ask) -> (Vec<Vec<f32>>, Vec<Option<u32>>) {
        let _hot = Hot::new(&self.pool);
        let seq = self.next_seq();
        let t_len = toks.len();
        assert!((2..=PVT).contains(&t_len), "Hy4 prompt chunks hold 2 to {PVT} tokens");
        let pos0 = self.tokens.len();
        if pos0 + t_len > self.ctx { panic!("Hy4 context is full: {} tokens, chunk at {pos0} of {t_len}", self.ctx); }
        let lat_host = unsafe { std::slice::from_raw_parts_mut(self.lat_host, PVT * LATENT) };
        let outs = unsafe { std::slice::from_raw_parts_mut(self.outs, PVT * KX * LATENT) };
        let route_host = self.route_host;
        let mut groups = std::mem::take(&mut self.chunk_groups);
        let mut pairs = std::mem::take(&mut self.chunk_pairs);
        let mut need = std::mem::take(&mut self.chunk_need);
        let (posv, new_pos) = self.positions_for(toks, pos0);
        let starts = self.swa_starts(&posv, pos0);
        self.update_pool_pos(&posv, pos0);
        let mrope = self.mrope as i32;
        let model = &self.m;
        let sc = &self.sc;
        let nextn_h = self.nextn_h;
        let s = HS(self.s);
        let kern = self.kern;
        let layout = self.layout;
        let t_start = Instant::now();
        let pos_host: Vec<i32> = posv.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let start_host: Vec<i32> = starts.clone();
        let mut tails = Vec::with_capacity(t_len * 4);
        for i in 0..t_len {
            let pos = pos0 + i;
            let b0 = (pos / KPOOL * KPOOL) as u32;
            tails.extend_from_slice(&[b0, (b0 + 1).min(pos as u32), (b0 + 2).min(pos as u32), (b0 + 3).min(pos as u32)]);
        }
        let mut nears = Vec::with_capacity(t_len);
        for i in 0..t_len {
            let p = pos0 + i;
            let at = |q: usize| if q >= pos0 { toks[q - pos0] } else { self.tokens[q] };
            nears.push([Some(toks[i]), p.checked_sub(1).map(at), p.checked_sub(2).map(at)]);
        }
        let (row_ids, valids) = graph::many_ids(&model.table, &nears);
        let flat_valid: Vec<f32> = valids.iter().flat_map(|v| v.iter().copied()).collect();
        let row_bytes = self.row_bytes;
        let near_bytes = row_bytes * graph::ROWS_PER_TOKEN;
        let engram_kind = if model.table_ty == crate::gguf::IQ4_NL { 1 } else { 0 };
        let batch = model.rows.fetch(&row_ids, Some(self.near_buf as *mut u8));
        for i in 0..t_len {
            if toks[i] >> 31 == 0 {
                s.launch(kern.d_embed, (1, 1), 128, &EmbedArgs { table: model.embed_dev, y: sc.st + (i * 4 * H * 4) as Ptr, row: toks[i] });
            }
        }
        for (at, pic) in &self.pictures {
            let (from, to) = (pos0.max(*at), (pos0 + t_len).min(*at + pic.tokens()));
            if from >= to { continue; }
            let seen = pic.seen().expect("picture read before the prompt");
            let rows = &seen[(from - *at) * H..(to - *at) * H];
            s.copy_h2d(sc.pic_buf, rows.as_ptr() as _, rows.len() * 4);
            s.launch(kern.d_put4, ((to - from) as u32, 1), 256, &Put4Args { x: sc.pic_buf, st: sc.st + ((from - pos0) * WIDE * 4) as Ptr, t: (to - from) as i32 });
        }
        s.copy_h2d(sc.valid, flat_valid.as_ptr() as _, t_len * 16 * 4);
        s.copy_h2d(sc.tail, tails.as_ptr() as _, t_len * 16);
        s.copy_h2d(sc.chunk_pos, pos_host.as_ptr() as _, t_len * 3 * 4);
        s.copy_h2d(sc.chunk_start, start_host.as_ptr() as _, t_len * 4);
        batch.wait();
        s.copy_h2d(sc.eng_rows, self.near_buf as *const u8, t_len * near_bytes);
        let mut cpu_us = 0u64;
        let mut cold_total = 0u64;
        let mut cpu_tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(PVT * KX);
        let mut gpu_groups: Vec<PGroup> = Vec::with_capacity(EXPERTS);
        let mut gpu_toks: Vec<i32> = Vec::with_capacity(PVT * KX);
        let mut gpu_dsts: Vec<i32> = Vec::with_capacity(PVT * KX);
        let mut hot_pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(PVT * KX);
        let mut cold_pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(PVT * KX);
        for b in 0..BLOCKS {
            let blk = &model.blocks[b];
            let sparse = model::is_sparse(b);
            let heads = model::head_count(b);
            let turns = if sparse { self.turns_sparse } else { self.turns_swa };
            if let Some(eng) = &blk.engram {
                let mi = model::engram_index(b).unwrap();
                let rows_ptr = sc.eng_rows + (mi * ENGRAM_COLS * row_bytes) as Ptr;
                s.launch(kern.d_engram_norm, (t_len as u32, 1), 256, &EngramNormArgs { rows: rows_ptr, norm: eng.lookup_norm, valid: sc.valid, y: sc.eng_norm, t: t_len as i32, row_stride: near_bytes as i32, row_bytes: row_bytes as i32, kind: engram_kind });
                s.launch(kern.p_q8, ((5 * H / 8) as u32, 1), 256, &P8Args { w: eng.kv.w, s: eng.kv.s, x: sc.eng_norm, y: sc.eng_kv, bias: eng.kv_b, k: eng.kv.k as i32, rows: eng.kv.n as i32, t: t_len as i32, scale: 1.0 });
                s.launch(kern.d_engram_delta, (t_len as u32, 1), 256, &EngramDeltaArgs { st: sc.st, kv: sc.eng_kv, gate: eng.gate, pre_gamma: eng.pre_gamma, hc_scale: eng.hc_scale, valid: sc.valid, t: t_len as i32 });
            }
            let hc = &blk.hc_attn;
            s.launch(kern.d_ihc_pre, (t_len as u32, 1), 256, &IhcPreArgs { h: sc.st, f: hc.func, scale: hc.scale, base: hc.base, cur: sc.cur, mix: sc.mix1, n: H as i32, t: t_len as i32 });
            s.launch(kern.d_rms_norm, (t_len as u32, 1), 256, &RmsArgs { x: sc.cur, w: blk.attn.norm, y: sc.xn, n: H as i32, rows: t_len as i32, eps: NORM_EPS });
            let att = &blk.attn;
            s.launch(kern.p_q8, ((QR / 8) as u32, 1), 256, &P8Args { w: att.q_a.w, s: att.q_a.s, x: sc.xn, y: sc.qr_raw, bias: 0, k: H as i32, rows: QR as i32, t: t_len as i32, scale: 1.0 });
            s.launch(kern.d_rms_norm, (t_len as u32, 1), 256, &RmsArgs { x: sc.qr_raw, w: att.q_a_norm, y: sc.qr, n: QR as i32, rows: t_len as i32, eps: NORM_EPS });
            let qrows = heads * KEY_MLA;
            s.launch(kern.p_q8, ((qrows / 8) as u32, 1), 256, &P8Args { w: att.q_b.w, s: att.q_b.s, x: sc.qr, y: sc.qraw, bias: 0, k: QR as i32, rows: qrows as i32, t: t_len as i32, scale: 1.0 });
            s.launch(kern.p_rope, (heads as u32, t_len as u32), 32, &PRopeArgs { x: sc.qraw, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: heads as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: t_len as i32 });
            s.launch(kern.p_absorb_q, ((heads * (KVR / 8)) as u32, t_len as u32), 256, &PAbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32, t: t_len as i32 });
            s.launch(kern.p_q8, ((KEY_LEN / 8) as u32, 1), 256, &P8Args { w: att.kv_a_mqa.w, s: att.kv_a_mqa.s, x: sc.xn, y: sc.kvraw, bias: 0, k: H as i32, rows: KEY_LEN as i32, t: t_len as i32, scale: 1.0 });
            s.launch(kern.d_mla_kv, (t_len as u32, 1), 256, &MlaKvArgs { raw: sc.kvraw, norm: att.kv_a_norm, out: sc.kv_chunk, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: t_len as i32, mrope });
            if !sparse {
                s.launch(kern.p_attn_swa, (HEADS_SWA as u32, 1), 256, &PAttnSwaArgs { q: sc.qcur, ring: layout.swa_base(b).unwrap(), fresh: sc.kv_chunk, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: sc.chunk_start, pos0: pos0 as i32, t: t_len as i32 });
                let total = (t_len * KEY_LEN) as u32;
                s.launch(kern.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: layout.swa_base(b).unwrap(), pos0: pos0 as i32, n: t_len as i32, slots: graph::SWA_RING as i32 });
            } else {
                let ix = att.indexer.as_ref().expect("sparse block has an indexer");
                s.launch(kern.p_q8, ((INDEXER_HEADS * INDEXER_KEY / 8) as u32, 1), 256, &P8Args { w: ix.attn_q_b.w, s: ix.attn_q_b.s, x: sc.qr, y: sc.idx_q, bias: 0, k: QR as i32, rows: (INDEXER_HEADS * INDEXER_KEY) as i32, t: t_len as i32, scale: 1.0 });
                s.launch(kern.p_rope, (INDEXER_HEADS as u32, t_len as u32), 32, &PRopeArgs { x: sc.idx_q, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope, t: t_len as i32 });
                s.launch(kern.p_q8, ((INDEXER_KEY / 8) as u32, 1), 256, &P8Args { w: ix.attn_k.w, s: ix.attn_k.s, x: sc.xn, y: sc.idx_ik_raw, bias: 0, k: H as i32, rows: INDEXER_KEY as i32, t: t_len as i32, scale: 1.0 });
                s.launch(kern.d_rms_norm, (t_len as u32, 1), 256, &RmsArgs { x: sc.idx_ik_raw, w: ix.k_norm, y: sc.idx_ik, n: INDEXER_KEY as i32, rows: t_len as i32, eps: NORM_EPS });
                s.launch(kern.p_indexer_store, ((2 * INDEXER_KEY / 8) as u32, t_len as u32), 256, &PIdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: layout.indexer_slot(b, pos0).unwrap(), t: t_len as i32 });
                let iw_scale = 1.0f32 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt();
                s.launch(kern.p_indexer_weights, (1, t_len as u32), 256, &PIdxWArgs { w: ix.proj, x: sc.xn, out: sc.idx_w, scale: iw_scale, t: t_len as i32 });
                let max_sel = (pos0 + t_len - 1) / KPOOL;
                if max_sel > 0 {
                    let g = max_sel as u32;
                    let idx_base = layout.indexer_slot(b, 0).unwrap();
                    s.launch(kern.d_indexer_pool, (g.div_ceil(8), 1), 256, &IdxPoolArgs { cache: idx_base, cells: sc.pool_cells, ape: ix.comp_ape, out: sc.pool_raw, n: max_sel as i32 });
                    s.launch(kern.d_pool_norm, (g.div_ceil(8), 1), 256, &PoolNormArgs { x: sc.pool_raw, w: ix.comp_norm, y: sc.pool_norm, n: max_sel as i32 });
                    s.launch(kern.d_rope, (g, 1), 32, &RopeArgs { x: sc.pool_norm, turns, pos: sc.pool_pos, p0: 0, p1: 0, p2: 0, n: max_sel as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope });
                }
                for i in 0..t_len {
                    let sel = ((pos0 + i) / KPOOL) as i32;
                    if sel > 0 {
                        let g = sel as u32;
                        s.launch(kern.d_indexer_score, (g.div_ceil(8), 1), 256, &IdxScoreArgs { q: sc.idx_q + (i * INDEXER_HEADS * INDEXER_KEY * 4) as Ptr, keys: sc.pool_norm, w: sc.idx_w + (i * INDEXER_HEADS * 4) as Ptr, mask: sc.pool_mask, out: sc.scores, n: sel });
                    }
                    s.launch(kern.d_indexer_topk, (1, 1), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail + (i * 16) as Ptr, out: sc.selected + (i * TOP_K * 4) as Ptr, n: sel });
                }
                let total = (t_len * KEY_LEN) as u32;
                s.launch(kern.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: layout.sparse_slot(b, 0).unwrap(), pos0: pos0 as i32, n: t_len as i32, slots: 0 });
                s.launch(kern.p_attn_sparse, (HEADS_SPARSE as u32, 1), 256, &PAttnSparseArgs { q: sc.qcur, cache: layout.sparse_slot(b, 0).unwrap(), cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, t: t_len as i32 });
            }
            let vdim = heads * VAL_MLA;
            s.launch(kern.p_q8, ((vdim / 8) as u32, 1), 256, &P8Args { w: att.gate.w, s: att.gate.s, x: sc.xn, y: sc.gate_logits, bias: 0, k: H as i32, rows: vdim as i32, t: t_len as i32, scale: 1.0 });
            let flat = vdim * t_len;
            s.launch(kern.d_gate_mul, (flat.div_ceil(256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: flat as i32 });
            s.launch(kern.p_q8, ((H / 8) as u32, 1), 256, &P8Args { w: att.output.w, s: att.output.s, x: sc.attn_lat, y: sc.attn_out, bias: 0, k: vdim as i32, rows: H as i32, t: t_len as i32, scale: 1.0 });
            s.launch(kern.p_sandwich, (t_len as u32, 1), 256, &PSandwichArgs { x: sc.attn_out, w: att.post_norm, st: sc.st, mix: sc.mix1, n: H as i32, t: t_len as i32 });
            let hf = &blk.hc_ffn;
            s.launch(kern.d_ihc_pre, (t_len as u32, 1), 256, &IhcPreArgs { h: sc.st, f: hf.func, scale: hf.scale, base: hf.base, cur: sc.cur2, mix: sc.mix2, n: H as i32, t: t_len as i32 });
            s.launch(kern.d_rms_norm, (t_len as u32, 1), 256, &RmsArgs { x: sc.cur2, w: blk.ffn_norm, y: sc.xn, n: H as i32, rows: t_len as i32, eps: NORM_EPS });
            let ffn_src;
            match &blk.ffn {
                Ffn::Dense { gate, up, down } => {
                    s.launch(kern.p_q8_glu, ((DENSE_FFN / 8) as u32, 1), 256, &P8GluArgs { gw: gate.w, gs: gate.s, uw: up.w, us: up.s, x: sc.xn, mid: sc.ffn_mid, k: H as i32, rows: DENSE_FFN as i32, t: t_len as i32 });
                    s.launch(kern.p_q8, ((H / 8) as u32, 1), 256, &P8Args { w: down.w, s: down.s, x: sc.ffn_mid, y: sc.ffn_out, bias: 0, k: DENSE_FFN as i32, rows: H as i32, t: t_len as i32, scale: 1.0 });
                    ffn_src = sc.ffn_out;
                }
                Ffn::Moe(moe) => {
                    s.launch(kern.p_f32_rows, ((EXPERTS / 8) as u32, 1), 256, &PF32Args { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32, t: t_len as i32 });
                    s.launch(kern.d_route, (t_len as u32, 1), 32, &RouteArgs { logits: sc.route_logits, bias: moe.bias, route: sc.route, t: t_len as i32 });
                    s.launch(kern.p_q8, ((LATENT / 8) as u32, 1), 256, &P8Args { w: moe.routed_down.w, s: moe.routed_down.s, x: sc.xn, y: sc.lat_in, bias: 0, k: H as i32, rows: LATENT as i32, t: t_len as i32, scale: 1.0 });
                    s.copy_d2h(route_host as *mut u8, sc.route, t_len * 128);
                    s.copy_d2h(lat_host.as_mut_ptr() as *mut u8, sc.lat_in, t_len * LATENT * 4);
                    s.sync();
                    let routes = unsafe { std::slice::from_raw_parts(route_host, t_len) };
                    s.launch(kern.p_q8_glu, ((M / 8) as u32, 1), 256, &P8GluArgs { gw: moe.shared_gate.w, gs: moe.shared_gate.s, uw: moe.shared_up.w, us: moe.shared_up.s, x: sc.xn, mid: sc.shared_mid, k: H as i32, rows: M as i32, t: t_len as i32 });
                    s.launch(kern.p_q8, ((H / 8) as u32, 1), 256, &P8Args { w: moe.shared_down.w, s: moe.shared_down.s, x: sc.shared_mid, y: sc.shared_out, bias: 0, k: M as i32, rows: H as i32, t: t_len as i32, scale: 1.0 });
                    let tc = Instant::now();
                    let out_base = outs.as_mut_ptr() as usize;
                    let x_base = lat_host.as_ptr() as usize;
                    let layer_base = (b - 1) * EXPERTS;
                    let mut masks = vec![0u32; t_len];
                    for i in 0..t_len {
                        let (m, c) = self.route_mask(layer_base, &routes[i].ids);
                        masks[i] = m;
                        cold_total += c;
                    }
                    pairs.clear();
                    hot_pairs.clear();
                    cold_pairs.clear();
                    for i in 0..t_len { for kk in 0..KX {
                        let eid = layer_base + routes[i].ids[kk] as usize;
                        if masks[i] >> kk & 1 != 0 {
                            if self.expert_ptr(eid) != 0 { hot_pairs.push((eid, i, kk)); } else { cold_pairs.push((eid, i, kk)); }
                        } else { pairs.push((eid, i, kk)); }
                    } }
                    pairs.sort_unstable();
                    hot_pairs.sort_unstable();
                    cold_pairs.sort_unstable();
                    groups.clear();
                    let mut at = 0;
                    while at < pairs.len() {
                        let eid = pairs[at].0;
                        let mut end = at + 1;
                        while end < pairs.len() && pairs[end].0 == eid { end += 1; }
                        groups.push((eid, at, end));
                        at = end;
                    }
                    let keep = (1.0 - 1.0 / self.opt.memory.max(1.0)).powi(t_len as i32);
                    let mut counts = [0u16; EXPERTS];
                    for i in 0..t_len { for kk in 0..KX { counts[routes[i].ids[kk] as usize] += 1; } }
                    for e in 0..EXPERTS {
                        self.heat[layer_base + e] = self.heat[layer_base + e] * keep + (1.0 - keep) * (counts[e] as f32 / t_len as f32);
                    }
                    let kind = model::Model::kernel_kind(model.kinds[b - 1]);
                    gpu_groups.clear();
                    gpu_toks.clear();
                    gpu_dsts.clear();
                    let mut hstart = 0usize;
                    while hstart < hot_pairs.len() {
                        let eid = hot_pairs[hstart].0;
                        let mut hend = hstart + 1;
                        while hend < hot_pairs.len() && hot_pairs[hend].0 == eid { hend += 1; }
                        gpu_groups.push(PGroup { w: self.expert_ptr(eid), off: gpu_toks.len() as u32, cnt: (hend - hstart) as u32 });
                        for &(_, t, kk) in &hot_pairs[hstart..hend] {
                            gpu_toks.push(t as i32);
                            gpu_dsts.push((t * KX + kk) as i32);
                        }
                        hstart = hend;
                    }
                    if !gpu_groups.is_empty() {
                        if self.swap_pending { self.s.wait_event(self.swap_ev); self.swap_pending = false; }
                        s.copy_h2d(sc.p_groups, gpu_groups.as_ptr() as *const u8, gpu_groups.len() * std::mem::size_of::<PGroup>());
                        s.copy_h2d(sc.p_tok, gpu_toks.as_ptr() as *const u8, gpu_toks.len() * 4);
                        s.copy_h2d(sc.p_dst, gpu_dsts.as_ptr() as *const u8, gpu_dsts.len() * 4);
                        let ng = gpu_groups.len() as u32;
                        s.launch(kern.p_groups1, ((M / 32) as u32, ng), 192, &PGroups1Args { groups: sc.p_groups, toks: sc.p_tok, x: sc.lat_in, mid: sc.p_mid, kind });
                        s.launch(kern.p_groups2, ((LATENT / 64) as u32, ng), 192, &PGroups2Args { groups: sc.p_groups, dsts: sc.p_dst, mid: sc.p_mid, y: sc.expert_out, kind });
                        if !cold_pairs.is_empty() { s.sync(); }
                    }
                    let mut cstart = 0usize;
                    while cstart < cold_pairs.len() {
                        gpu_groups.clear();
                        gpu_toks.clear();
                        gpu_dsts.clear();
                        let mut staged = 0usize;
                        while cstart < cold_pairs.len() && staged < STAGE_SLOTS {
                            let eid = cold_pairs[cstart].0;
                            let mut cend = cstart + 1;
                            while cend < cold_pairs.len() && cold_pairs[cend].0 == eid { cend += 1; }
                            if !self.m.store.has(eid) { self.m.ensure_loaded(&[eid]).expect("loading a Hy4 expert from the SSD"); }
                            let dst = self.stage + (staged * self.stage_size) as Ptr;
                            self.copy_expert(&self.s, dst, eid);
                            gpu_groups.push(PGroup { w: dst, off: gpu_toks.len() as u32, cnt: (cend - cstart) as u32 });
                            for &(_, t, kk) in &cold_pairs[cstart..cend] {
                                gpu_toks.push(t as i32);
                                gpu_dsts.push((t * KX + kk) as i32);
                            }
                            staged += 1;
                            cstart = cend;
                        }
                        s.copy_h2d(sc.p_groups, gpu_groups.as_ptr() as *const u8, gpu_groups.len() * std::mem::size_of::<PGroup>());
                        s.copy_h2d(sc.p_tok, gpu_toks.as_ptr() as *const u8, gpu_toks.len() * 4);
                        s.copy_h2d(sc.p_dst, gpu_dsts.as_ptr() as *const u8, gpu_dsts.len() * 4);
                        let ng = gpu_groups.len() as u32;
                        s.launch(kern.p_groups1, ((M / 32) as u32, ng), 192, &PGroups1Args { groups: sc.p_groups, toks: sc.p_tok, x: sc.lat_in, mid: sc.p_mid, kind });
                        s.launch(kern.p_groups2, ((LATENT / 64) as u32, ng), 192, &PGroups2Args { groups: sc.p_groups, dsts: sc.p_dst, mid: sc.p_mid, y: sc.expert_out, kind });
                        s.sync();
                    }
                    let model_ref = &self.m;
                    if model_ref.store.on_ssd && !groups.is_empty() {
                        need.clear();
                        need.extend(groups.iter().map(|g| g.0));
                        model_ref.ensure_loaded(&need).expect("loading Hy4 experts from the SSD");
                    }
                    if !pairs.is_empty() {
                        cpu_tasks.clear();
                        for &(eid, t, kk) in &pairs {
                            cpu_tasks.push((eid, x_base + t * LATENT * 4, out_base + (t * KX + kk) * LATENT * 4));
                        }
                        let mid = self.cpu_mid.as_mut_ptr();
                        self.cpu_experts(&cpu_tasks, mid);
                    }
                    if !pairs.is_empty() { s.copy_h2d(sc.host_out, outs.as_ptr() as *const u8, t_len * KX * LATENT * 4); }
                    for g0 in (0..t_len).step_by(VT) {
                        let m = (t_len - g0).min(VT);
                        let mut mg = [0u32; VT];
                        mg[..m].copy_from_slice(&masks[g0..g0 + m]);
                        s.launch(kern.d_mix, (LATENT.div_ceil(256) as u32, m as u32), 256, &MixExpertArgs {
                            gpu: sc.expert_out + (g0 * KX * LATENT * 4) as Ptr, cpu: sc.host_out + (g0 * KX * LATENT * 4) as Ptr,
                            wts: sc.route + (g0 * 128 + 64) as Ptr, y: sc.lat_out + (g0 * LATENT * 4) as Ptr,
                            rows: m as i32, wt_stride: 32, masks: mg,
                        });
                    }
                    cpu_us += tc.elapsed().as_micros() as u64;
                    s.launch(kern.p_q8, ((H / 8) as u32, 1), 256, &P8Args { w: moe.routed_up.w, s: moe.routed_up.s, x: sc.lat_out, y: sc.routed_full, bias: 0, k: LATENT as i32, rows: H as i32, t: t_len as i32, scale: 1.0 });
                    let flat = H * t_len;
                    s.launch(kern.d_add, (flat.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.routed_full, b: sc.shared_out, n: flat as i32 });
                    ffn_src = sc.routed_full;
                }
            }
            s.launch(kern.p_sandwich, (t_len as u32, 1), 256, &PSandwichArgs { x: ffn_src, w: blk.post_ffw_norm, st: sc.st, mix: sc.mix2, n: H as i32, t: t_len as i32 });
        }
        let mut host_logits = Vec::new();
        let mut drawn = Vec::new();
        let gpu = match want { Ask::Gpu(sp, us) => Some((sp, us)), _ => None };
        let want_logits = !matches!(want, Ask::No);
        if want_logits || model.nextn.is_some() {
            let hm = &model.head_hc;
            let hptr = if model.nextn.is_some() { nextn_h } else { sc.normed };
            s.launch(kern.d_ihc_head, (t_len as u32, 1), 256, &IhcHeadArgs { h: sc.st, f: hm.func, scale: hm.scale, base: hm.base, y: sc.cur_h, n: H as i32, t: t_len as i32 });
            s.launch(kern.d_rms_norm, (t_len as u32, 1), 256, &RmsArgs { x: sc.cur_h, w: model.output_norm, y: hptr, n: H as i32, rows: t_len as i32, eps: NORM_EPS });
            if want_logits {
                if gpu.is_some() { drawn.reserve(t_len); } else { host_logits.reserve(t_len); }
                for g0 in (0..t_len).step_by(VT) {
                    let g = (t_len - g0).min(VT);
                    s.launch(kern.p_head_bf16, (VOCAB.div_ceil(8) as u32, 1), 256, &PHeadArgs { w: model.head.w, x: hptr + (g0 * H * 4) as Ptr, y: sc.logits, k: H as i32, rows: VOCAB as i32, t: g as i32, scale: 1.0, stride: LOGITS as i32 });
                    if let Some((sp, us)) = gpu {
                        self.draw(0, g, sp, &us[g0..g0 + g], seq);
                        s.sync();
                        let local: Vec<Option<u32>> = (0..g).map(|i| self.drawn(i, seq)).collect();
                        if local.iter().any(|d| d.is_none()) {
                            host_logits.resize(t_len, Vec::new());
                            for (i, d) in local.iter().enumerate() {
                                if d.is_none() {
                                    let mut v = vec![0f32; VOCAB];
                                    s.copy_d2h(v.as_mut_ptr() as *mut u8, sc.logits + (i * LOGITS * 4) as Ptr, VOCAB * 4);
                                    host_logits[g0 + i] = v;
                                }
                            }
                            s.sync();
                        }
                        drawn.extend(local);
                    } else {
                        s.sync();
                        for i in 0..g {
                            let mut v = vec![0f32; VOCAB];
                            s.copy_d2h(v.as_mut_ptr() as *mut u8, sc.logits + (i * LOGITS * 4) as Ptr, VOCAB * 4);
                            host_logits.push(v);
                        }
                        s.sync();
                    }
                }
            } else { s.sync(); }
        } else {
            s.sync();
        }
        self.chunk_groups = groups;
        self.chunk_pairs = pairs;
        self.chunk_need = need;
        self.tokens.extend_from_slice(toks);
        self.tpos.extend(posv.iter().map(|p| p[0]));
        self.next_pos = new_pos;
        self.nextn_pos = pos0;
        self.last_n = if model.nextn.is_some() { t_len } else { 0 };
        let total = t_start.elapsed().as_secs_f64();
        self.stats.passes += 1;
        let moe_lookups = ((BLOCKS - 1) * KX) as u64 * t_len as u64;
        self.stats.lookups += moe_lookups;
        self.stats.cold += cold_total;
        self.stats.reads += cold_total;
        self.stats.cpu_us += cpu_us;
        self.times[2] += cpu_us as f64 / 1e6;
        self.times[4] += total;
        self.times[5] += total;
        self.block_count += t_len as u64;
        (host_logits, drawn)
    }

    fn snapshot(&self, pos: usize) -> Checkpoint {
        self.s.sync();
        // Only the rows still visible to a future temporal position are kept: for text this is the last 511 tokens,
        // inside a picture it can be thousands of equal-position tokens.
        let threshold = self.next_pos - (model::SWA as i32 - 1);
        let swa_from = self.tpos.partition_point(|&t| t < threshold).min(pos);
        let count = pos - swa_from;
        assert!(count <= SWA_RING, "Hy4 checkpoint SWA rows {count} exceed the {SWA_RING}-slot ring");
        let mut swa = vec![0u8; SWA_LAYERS * count * KV_BYTES];
        for l in 0..SWA_LAYERS {
            let base = self.swa + (l * SWA_RING * KV_BYTES) as Ptr;
            let dst = &mut swa[l * count * KV_BYTES..(l + 1) * count * KV_BYTES];
            let first = swa_from & (SWA_RING - 1);
            let n1 = (SWA_RING - first).min(count);
            if n1 > 0 { self.s.copy_d2h(dst.as_mut_ptr() as *mut u8, base + (first * KV_BYTES) as Ptr, n1 * KV_BYTES); }
            if count > n1 { self.s.copy_d2h(dst[n1 * KV_BYTES..].as_mut_ptr() as *mut u8, base, (count - n1) * KV_BYTES); }
        }
        let mut sparse = vec![0u8; SPARSE_LAYERS * pos * KV_BYTES];
        for l in 0..SPARSE_LAYERS {
            let dst = &mut sparse[l * pos * KV_BYTES..(l + 1) * pos * KV_BYTES];
            self.s.copy_d2h(dst.as_mut_ptr() as *mut u8, self.sparse + (l * self.ctx * KV_BYTES) as Ptr, pos * KV_BYTES);
        }
        let mut indexer = vec![0u8; SPARSE_LAYERS * pos * IDX_BYTES];
        for l in 0..SPARSE_LAYERS {
            let dst = &mut indexer[l * pos * IDX_BYTES..(l + 1) * pos * IDX_BYTES];
            self.s.copy_d2h(dst.as_mut_ptr() as *mut u8, self.indexer + (l * self.ctx * IDX_BYTES) as Ptr, pos * IDX_BYTES);
        }
        self.s.sync();
        Checkpoint { pos, swa, swa_from, sparse, indexer, next_pos: self.next_pos }
    }
    fn restore(&self, cp: &Checkpoint) {
        let pos = cp.pos;
        let count = cp.swa.len() / (SWA_LAYERS * KV_BYTES);
        for l in 0..SWA_LAYERS {
            let src = &cp.swa[l * count * KV_BYTES..(l + 1) * count * KV_BYTES];
            let base = self.swa + (l * SWA_RING * KV_BYTES) as Ptr;
            let first = cp.swa_from & (SWA_RING - 1);
            let n1 = (SWA_RING - first).min(count);
            if n1 > 0 { self.s.copy_h2d(base + (first * KV_BYTES) as Ptr, src.as_ptr() as _, n1 * KV_BYTES); }
            if count > n1 { self.s.copy_h2d(base, src[n1 * KV_BYTES..].as_ptr() as _, (count - n1) * KV_BYTES); }
        }
        if pos > 0 {
            for l in 0..SPARSE_LAYERS {
                let src = &cp.sparse[l * pos * KV_BYTES..(l + 1) * pos * KV_BYTES];
                self.s.copy_h2d(self.sparse + (l * self.ctx * KV_BYTES) as Ptr, src.as_ptr() as _, src.len());
                let isrc = &cp.indexer[l * pos * IDX_BYTES..(l + 1) * pos * IDX_BYTES];
                self.s.copy_h2d(self.indexer + (l * self.ctx * IDX_BYTES) as Ptr, isrc.as_ptr() as _, isrc.len());
            }
        }
        self.s.sync();
    }
    fn mark(&mut self, _base: bool) {
        let pos = self.tokens.len();
        if pos == 0 || self.marks.last().is_some_and(|m| m.pos >= pos) { return; }
        let cp = self.snapshot(pos);
        if self.marks.len() >= self.opt.checkpoints.max(1) { self.marks.remove(0); }
        self.marks.push(cp);
    }
    fn go_back(&mut self, same: usize) {
        while self.marks.last().is_some_and(|m| m.pos > same) { self.marks.pop(); }
        if let Some(cp) = self.marks.last() {
            let pos = cp.pos;
            let cp = Checkpoint { pos, swa: cp.swa.clone(), swa_from: cp.swa_from, sparse: cp.sparse.clone(), indexer: cp.indexer.clone(), next_pos: cp.next_pos };
            self.restore(&cp);
            self.tokens.truncate(cp.pos);
            self.tpos.truncate(cp.pos);
            self.next_pos = cp.next_pos;
        } else {
            self.tokens.clear();
            self.tpos.clear();
            self.next_pos = 0;
            self.marks.clear();
        }
        self.last_n = 0;
    }
    /// The nextn caches are a shadow of the trunk; on any branch change they start again from zero.
    fn clear_draft(&mut self) {
        self.last_n = 0;
        if self.draft_kv != 0 { self.s.zero(self.draft_kv, self.ctx * KV_BYTES); self.s.zero(self.draft_idx, self.ctx * IDX_BYTES); }
    }
    fn keeps(tokens: &[u32], marks: &[Checkpoint], ids: &[u32]) -> usize {
        if ids.len() < 2 { return 0; }
        let want = ids.len() - 1;
        let same = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(want);
        if same == tokens.len() { same } else { marks.iter().filter(|m| m.pos <= same).map(|m| m.pos).max().unwrap_or(0) }
    }
    fn set_aside(&mut self) -> bool {
        if self.tokens.is_empty() { return false; }
        let cp = self.snapshot(self.tokens.len());
        let need = cp.bytes() + self.tokens.len() * 8;
        if need > self.opt.park { return false; }
        self.parked.retain(|p| !self.tokens.starts_with(&p.tokens));
        while self.parked.iter().map(|p| p.snap.bytes() + p.tokens.len() * 8).sum::<usize>() + need > self.opt.park {
            if let Some(i) = (0..self.parked.len()).min_by_key(|&i| self.parked[i].used) { self.parked.remove(i); } else { break; }
        }
        self.clock += 1;
        self.parked.push(Parked { tokens: self.tokens.clone(), tpos: self.tpos.clone(), next_pos: self.next_pos, snap: cp, used: self.clock });
        true
    }
    fn bring_back(&mut self, p: Parked) {
        self.restore(&p.snap);
        self.tokens = p.tokens;
        self.tpos = p.tpos;
        self.next_pos = p.next_pos;
        self.marks.clear();
        self.clear_draft();
    }
    // sampling on the host
    fn sample(&self, logits: &mut [f32], sp: &Sampling, input: u32, pos: usize, answer: &[u32], rules: Option<&mut Rules>) -> u32 {
        if let Some(r) = rules { r.mask(logits); }
        if sp.penalty.repeat != 1.0 || sp.penalty.frequency != 0.0 || sp.penalty.presence != 0.0 {
            let mut near = std::collections::HashMap::<u32, u32>::new();
            let start = self.tokens.len().saturating_sub(sp.penalty.window);
            for &t in &self.tokens[start..] { if self.usual.is_empty() || self.usual.contains(&t) { *near.entry(t).or_insert(0) += 1; } }
            if self.usual.is_empty() || self.usual.contains(&input) { *near.entry(input).or_insert(0) += 1; }
            let mut said = std::collections::HashMap::<u32, u32>::new();
            for &t in answer { if self.usual.is_empty() || self.usual.contains(&t) { *said.entry(t).or_insert(0) += 1; } }
            for (t, &n) in &said {
                if sp.penalty.frequency != 0.0 || sp.penalty.presence != 0.0 {
                    let l = &mut logits[*t as usize];
                    if l.is_finite() { *l -= sp.penalty.frequency * n as f32 + sp.penalty.presence; }
                }
            }
            if sp.penalty.repeat != 1.0 {
                for &t in near.keys() {
                    let l = &mut logits[t as usize];
                    if l.is_finite() { *l = if *l > 0.0 { *l / sp.penalty.repeat } else { *l * sp.penalty.repeat }; }
                }
            }
        }
        let u = uniform(sp.seed, pos);
        pick(logits, sp, u)
    }
    /// One token through the decode path; with `gpu`, the sampler draws on the GPU without copying the logits.
    fn token_of(&mut self, input: u32, sp: &Sampling, rules: &mut Option<&mut Rules>, answer: &[u32], gpu: bool) -> u32 {
        let pos = self.tokens.len();
        let (logits, drawn) = if gpu {
            let u = [uniform(sp.seed, pos)];
            self.process(input, Ask::Gpu(sp, &u))
        } else {
            self.process(input, Ask::Host)
        };
        let pos = self.tokens.len() - 1;
        match drawn {
            Some(t) => t,
            None => {
                let mut lg = logits.expect("logits for sampling");
                self.sample(&mut lg, sp, input, pos, answer, rules.as_deref_mut())
            }
        }
    }
    /// A chunk pass that returns either host logits or GPU-drawn tokens for every row.
    fn tokens_of(&mut self, rows: &[u32], sp: &Sampling, gpu: bool) -> (Vec<Vec<f32>>, Vec<Option<u32>>) {
        let pos0 = self.tokens.len();
        if gpu {
            let us: Vec<f32> = (0..rows.len()).map(|i| uniform(sp.seed, pos0 + i)).collect();
            self.process_chunk(rows, Ask::Gpu(sp, &us))
        } else {
            self.process_chunk(rows, Ask::Host)
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.s.sync();
        self.copy.sync();
        self.stage_ev.free();
        self.swap_ev.free();
        hip::free(self.swa); hip::free(self.sparse); hip::free(self.indexer);
        hip::free(self.turns_sparse); hip::free(self.turns_swa);
        hip::free(self.nextn_h); hip::free(self.draft_hidden);
        if self.draft_kv != 0 { hip::free(self.draft_kv); hip::free(self.draft_idx); }
        hip::host_free(self.near_buf as *mut u8);
        hip::host_free(self.sample_out);
        hip::host_free(self.lat_host as *mut u8);
        hip::host_free(self.outs as *mut u8);
        hip::host_free(self.route_host as *mut u8);
        if self.arena != 0 { hip::free(self.arena); }
        if self.stage != 0 { hip::free(self.stage); }
    }
}

/// How a token is drawn: 0 among the likeliest, 1 the best one, 2 among all (s_gum).
/// s_gum covers the full vocabulary when min_p is 0; with min_p > 0, s_pick applies the same nucleus cutoff as host pick.
fn draw_mode(sp: &Sampling) -> i32 { if sp.temp <= 0.0 { 1 } else if sp.top_p >= 1.0 && sp.top_k <= 0 && sp.min_p <= 0.0 { 2 } else { 0 } }
fn default_pen(sp: &Sampling) -> bool { sp.penalty.repeat == 1.0 && sp.penalty.frequency == 0.0 && sp.penalty.presence == 0.0 }
fn uniform(seed: u64, pos: usize) -> f32 {
    let mut x = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add((pos as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((x ^ (x >> 31)) >> 40) as f32 + 0.5) / 16777216.0
}
/// Microseconds per expert with one token and with thirty-two, as the processor of this PC takes them; printed by `PYROCLAST_PACE`.
pub fn pace_cpu(m: &Model, pool: &Pool) -> (f64, f64) {
    const N: usize = 96;
    let any: Vec<usize> = (0..m.all()).filter(|&e| m.store.has(e)).collect();
    let Some(usual) = m.timed().filter(|_| any.len() >= N) else { return (1.0, 1.0) };
    let x: Vec<Vec<f32>> = (0..32).map(|t| (0..LATENT).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
    let mut next = 0usize;
    pool.hot(true);
    let mut run = |tokens: usize| {
        let first = next;
        next += N;
        let t = Instant::now();
        pool.run(N, &|j| unsafe {
            thread_local! { static TMP: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((vec![], vec![])) }; }
            TMP.with(|v| {
                let (tmp, out) = &mut *v.borrow_mut();
                out.resize(32 * LATENT, 0.0);
                let (from, to): (Vec<_>, Vec<_>) = (0..tokens).map(|t| (x[t].as_ptr(), out.as_mut_ptr().add(t * LATENT))).unzip();
                super::maths::expert(m.weights(any[(first + j) * 97 % any.len()]), &from, &to, tmp);
            });
        });
        t.elapsed().as_secs_f64() * 1e6 / N as f64
    };
    let mut best = |tokens: usize| (0..8).map(|_| run(tokens)).fold(f64::MAX, f64::min);
    let (one, many) = (best(1), best(32));
    pool.hot(false);
    if std::env::var_os("PYROCLAST_PACE").is_some() { eprintln!("  timed: {one:.2} us per expert with 1 token, {many:.2} with 32"); }
    let pace = |us: f64, usual: f64| if (usual * 0.7..usual * 1.4).contains(&us) { 1.0 } else { us / usual };
    (pace(one, usual.0), pace(many, usual.1))
}
pub(crate) fn pick(lg: &[f32], sp: &Sampling, u: f32) -> u32 {
    let m = lg.iter().copied().fold(f32::MIN, f32::max);
    if sp.temp <= 0.0 { return lg.iter().position(|&x| x == m).unwrap_or(0) as u32; }
    let mut v: Vec<(f32, u32)> = lg.iter().enumerate().filter(|x| *x.1 > f32::NEG_INFINITY).map(|(i, &x)| (((x - m) / sp.temp).exp(), i as u32)).collect();
    if v.is_empty() { return 0; }
    v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let z: f64 = v.iter().map(|x| x.0 as f64).sum();
    let mut cum = 0f64;
    let mut n = 0;
    while n < v.len() && v[n].0 >= sp.min_p && !(sp.top_k > 0 && n >= sp.top_k as usize) { cum += v[n].0 as f64; n += 1; if cum >= sp.top_p as f64 * z { break; } }
    let mut r = u as f64 * cum;
    for x in &v[..n.max(1)] { r -= x.0 as f64; if r < 0.0 { return x.1; } }
    v[n.max(1) - 1].1
}

impl crate::run::Engine for Engine {
    fn prepare(&mut self, ids: &[u32]) -> (usize, usize) {
        if ids.is_empty() { return (0, 0); }
        self.sync_mode();
        let want = ids.len() - 1;
        let same = self.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(want);
        if self.tokens.len() > same { self.go_back(same); }
        let reused = self.tokens.len();
        let splits: Vec<usize> = self.splits.drain(..).collect();
        let per_chunk = self.keep_ram;
        let mut at = reused;
        while at < want && !self.cancel.load(Relaxed) {
            let next_split = splits.iter().copied().filter(|&s| s > at && s <= want).min();
            let mut take = (want - at).min(PVT);
            if let Some(s) = next_split { take = take.min(s - at); }
            if take >= 2 {
                let chunk = ids[at..at + take].to_vec();
                let before = self.tokens.len();
                let _ = self.process_chunk(&chunk, Ask::No);
                at += take;
                self.prime_draft(before, take, ids[at]);
            } else {
                let tok = ids[at];
                let before = self.tokens.len();
                let _ = self.process(tok, Ask::No);
                at += 1;
                self.prime_draft(before, 1, ids[at]);
            }
            if splits.contains(&self.tokens.len()) { self.mark(false); }
            if per_chunk && self.tokens.len() > reused { self.rebalance(); }
        }
        if !per_chunk && self.tokens.len() > reused { self.rebalance(); }
        self.mark(false);
        (reused, self.tokens.len() - reused)
    }
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) {
        let gpu = rules.is_none() && default_pen(sp);
        if self.m.nextn.is_none() || self.opt.guess == 0 {
            let mut input = first;
            let mut answer: Vec<u32> = Vec::new();
            for _ in 0..max {
                if self.tokens.len() >= self.ctx { break; }
                let tok = self.token_of(input, sp, &mut rules, &answer, gpu);
                if let Some(r) = rules.as_deref_mut() { r.take(tok); }
                if !f(tok) { break; }
                answer.push(tok);
                input = tok;
            }
            return;
        }
        let mut answer: Vec<u32> = Vec::new();
        let mut got = 0usize;
        let mut input = first;
        if self.tokens.len() >= self.ctx { return; }
        let tok = self.token_of(input, sp, &mut rules, &answer, gpu);
        if let Some(r) = rules.as_deref_mut() { r.take(tok); }
        if !f(tok) { return; }
        answer.push(tok);
        got += 1;
        input = tok;
        while got < max && self.tokens.len() < self.ctx {
            let remaining = max - got;
            let cap = (self.ctx - self.tokens.len()).min(VT);
            let max_k = if remaining <= 1 || cap <= 1 { 0 } else { (remaining - 1).min(self.opt.guess).min(VT - 1).min(cap - 1) };
            if max_k == 0 {
                let tok = self.token_of(input, sp, &mut rules, &answer, gpu);
                if let Some(r) = rules.as_deref_mut() { r.take(tok); }
                if !f(tok) { break; }
                answer.push(tok);
                got += 1;
                input = tok;
                continue;
            }
            let guesses = self.draft_guesses(input, max_k);
            let k = guesses.len();
            let n = 1 + k;
            let pos0 = self.tokens.len();
            let old_next = self.next_pos;
            let (logits, drawn) = if n >= 2 {
                let mut rows = Vec::with_capacity(n);
                rows.push(input);
                rows.extend_from_slice(&guesses);
                self.tokens_of(&rows, sp, gpu)
            } else {
                let u = [uniform(sp.seed, pos0)];
                let (l, d) = if gpu { self.process(input, Ask::Gpu(sp, &u)) } else { self.process(input, Ask::Host) };
                (l.map(|x| vec![x]).unwrap_or_default(), d.map(|x| vec![Some(x)]).unwrap_or_default())
            };
            self.tokens.truncate(pos0);
            let mut accepted = 0usize;
            let mut next_input = input;
            let mut stop = false;
            for i in 0..n {
                let row_tok = if i == 0 { input } else { guesses[i - 1] };
                self.tokens.push(row_tok);
                let pos = self.tokens.len() - 1;
                let tok = match drawn.get(i).copied().flatten() {
                    Some(t) => t,
                    None => {
                        let mut lg = logits[i].clone();
                        self.sample(&mut lg, sp, row_tok, pos, &answer, rules.as_deref_mut())
                    }
                };
                if let Some(r) = rules.as_deref_mut() { r.take(tok); }
                answer.push(tok);
                got += 1;
                let matched = i < k && tok == guesses[i];
                let go = f(tok);
                if matched && go && got < max {
                    accepted = i + 1;
                    continue;
                }
                accepted = i + 1;
                next_input = tok;
                stop = !go || got >= max;
                break;
            }
            self.tokens.truncate(pos0 + accepted);
            self.tpos.truncate(pos0 + accepted);
            self.next_pos = old_next + accepted as i32;
            self.last_n = accepted;
            self.stats.guesses += k as u64;
            self.stats.right += accepted.saturating_sub(1) as u64;
            input = next_input;
            if stop { break; }
        }
    }
    fn feed(&mut self, ids: &[u32], n: usize, mut logits: Option<&mut dyn FnMut(&[f32])>) {
        self.sync_mode();
        let step = n.max(1).min(PVT);
        let mut at = 0;
        while at < ids.len() {
            let take = (ids.len() - at).min(step);
            if take >= 2 {
                let chunk = &ids[at..at + take];
                let (out, _) = self.process_chunk(chunk, if logits.is_some() { Ask::Host } else { Ask::No });
                if let Some(f) = logits.as_deref_mut() { for l in &out { f(l); } }
            } else {
                let tok = ids[at];
                let (l, _) = self.process(tok, if logits.is_some() { Ask::Host } else { Ask::No });
                if let (Some(f), Some(l)) = (logits.as_deref_mut(), l) { f(&l); }
            }
            at += take;
        }
    }
    fn prefill(&mut self, ids: &[u32]) {
        self.sync_mode();
        let mut at = 0;
        while at < ids.len() {
            let take = (ids.len() - at).min(PVT);
            if take >= 2 {
                let _ = self.process_chunk(&ids[at..at + take], Ask::No);
            } else {
                let _ = self.process(ids[at], Ask::No);
            }
            at += take;
        }
    }
    fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32])) {
        self.sync_mode();
        let mut at = 0;
        while at < ids.len() {
            let take = (ids.len() - at).min(PVT);
            let need = at + take > from;
            if take >= 2 {
                let chunk = &ids[at..at + take];
                let (out, _) = self.process_chunk(chunk, if need { Ask::Host } else { Ask::No });
                for (i, l) in out.iter().enumerate() { if at + i >= from { f(l); } }
            } else {
                let want = at >= from;
                let (l, _) = self.process(ids[at], if want { Ask::Host } else { Ask::No });
                if let Some(l) = l { if want { f(&l); } }
            }
            at += take;
        }
    }
    fn reset(&mut self) {
        self.s.sync();
        self.tokens.clear();
        self.tpos.clear();
        self.next_pos = 0;
        self.marks.clear();
        self.splits.clear();
        self.clear_draft();
    }
    fn switch_to(&mut self, ids: &[u32]) -> bool {
        if self.opt.park == 0 { return false; }
        let here = Self::keeps(&self.tokens, &self.marks, ids);
        let common = |t: &[u32]| t.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let fork = self.parked.iter().map(|p| common(&p.tokens)).chain(std::iter::once(common(&self.tokens))).max().unwrap_or(0);
        if fork + 1024 < ids.len() && self.splits.iter().all(|s| s.abs_diff(fork) > 512) { self.splits.push(fork); }
        if self.tokens.len() >= 1024 && self.tokens.len() - here > self.tokens.len() / 4 { self.set_aside(); }
        let want = ids.len().saturating_sub(1);
        let best = self.parked.iter().enumerate().map(|(i, p)| {
            let same = p.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(want);
            let k = if same == p.tokens.len() { same } else { 0 };
            (k, i)
        }).max_by_key(|x| x.0);
        if let Some((keep, i)) = best.filter(|&(k, _)| k > here + 1024) {
            let p = self.parked.remove(i);
            let _ = keep;
            self.bring_back(p);
            return true;
        }
        false
    }
    fn split_at(&mut self, pos: usize) { if pos >= 1024 { self.splits.push(pos); } }
    fn passing(&mut self, n: usize) { self.passing_n = n; }
    fn width(&self) -> usize { H }
    fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> {
        let total: usize = pictures.iter().map(|(_, p)| p.tokens()).sum();
        if total + model::SWA > SWA_RING { return Err(format!("Hy4 SWA can hold at most {} picture tokens in one prompt window, got {total}", SWA_RING - model::SWA)); }
        if pictures.is_empty() { return Ok(()); }
        if self.eyes.is_none() {
            let f = file.ok_or("there is no Hy4 picture reader: use --eyes FILE")?;
            self.eyes = Some(Eyes::load(f)?);
        }
        for (_, p) in pictures { self.read_picture(p)?; }
        Ok(())
    }
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>) { self.pictures = p; self.sync_mode(); }
    fn set_cancel(&mut self, c: Arc<AtomicBool>) { self.cancel = c; }
    fn set_usual(&mut self, usual: Range<u32>) { self.usual = usual; }
    fn set_memory(&mut self, tokens: f32) { self.opt.memory = tokens; }
    fn sources(&mut self, all: Vec<Vec<u32>>) { self.sources_text = all; }
    fn tokens(&self) -> &[u32] { &self.tokens }
    fn opt(&mut self) -> &mut Options { &mut self.opt }
    fn times(&mut self) -> &mut [f64; 6] { &mut self.times }
    fn stats(&self) -> Stats { self.stats }
    fn trust(&self) -> String {
        if self.m.nextn.is_some() { "nextn draft on (guesses checked by same; topology follows AngelSpec MTP, no llama.cpp reference)".into() }
        else { "nextn draft off".into() }
    }
    fn pcie(&self) -> f64 { self.gpu_us }
    fn max_ctx(&self) -> usize { self.ctx }
    fn vram_bytes(&self) -> usize { self.m.vram + self.own_vram }
    fn vram_experts(&self) -> usize { self.slot_expert.iter().filter(|&&e| e >= 0).count() }
    fn all_experts(&self) -> usize { self.m.all() }
    fn lookups(&self) -> usize { (BLOCKS - 1) * KX }
    fn widest(&self) -> usize { VT }
    fn verify_indexer(&mut self) -> Result<String, String> { verify_indexer() }
    fn verify_sampler(&mut self) -> Result<String, String> {
        let mut x = 1u64;
        let mut rnd = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 40) as f32 / 16777216.0 };
        const NR: usize = 8;
        let mut flat = vec![f32::NEG_INFINITY; NR * LOGITS];
        for r in 0..NR {
            for i in 0..VOCAB {
                let q = rnd();
                flat[r * LOGITS + i] = 24.0 * q * q * q * q * q * q * q * q - 8.0 * rnd();
            }
        }
        let host_rows: Vec<&[f32]> = (0..NR).map(|r| &flat[r * LOGITS..r * LOGITS + VOCAB]).collect();
        self.s.copy_h2d(self.sc.logits, flat.as_ptr() as _, flat.len() * 4);
        self.s.sync();
        let mut told = Vec::new();
        for (name, temp, top_p, top_k, min_p) in [("nucleus", 0.7, 0.95, 0, 0.005), ("top 40", 1.0, 0.9, 40, 0.005), ("greedy", 0.0, 1.0, 0, 0.005), ("all", 1.0, 1.0, 0, 0.0)] {
            let sp = Sampling { temp, top_p, min_p, top_k, seed: 1, penalty: Default::default() };
            let us: Vec<f32> = (0..NR).map(|_| 0.001 + 0.998 * rnd()).collect();
            let seq = self.next_seq();
            self.draw(0, NR, &sp, &us, seq);
            self.s.sync();
            let batched: Vec<Option<u32>> = (0..NR).map(|r| self.drawn(r, seq)).collect();
            for r in 0..NR {
                let seq1 = self.next_seq();
                self.draw(r, 1, &sp, &us[r..r + 1], seq1);
                self.s.sync();
                if self.drawn(r, seq1) != batched[r] { return Err(format!("{name}: a row alone draws another token")); }
            }
            if batched.iter().any(|t| t.is_none()) { return Err(format!("{name}: the GPU nucleus overflowed for {} of {NR} rows", batched.iter().filter(|t| t.is_none()).count())); }
            let gpu: Vec<u32> = batched.iter().map(|t| t.unwrap()).collect();
            if gpu.iter().any(|&t| t as usize >= VOCAB) { return Err(format!("{name}: a token lies past the vocabulary")); }
            let host: Vec<u32> = (0..NR).map(|r| pick(host_rows[r], &sp, us[r])).collect();
            let agree = gpu.iter().zip(&host).filter(|(a, b)| a == b).count();
            if name == "greedy" && agree != NR { return Err(format!("{name}: GPU drew {gpu:?}, host pick {host:?}")); }
            if name == "nucleus" && !gpu.iter().zip(&host).all(|(a, b)| a == b) {
                let bad = gpu.iter().zip(&host).position(|(a, b)| a != b).unwrap();
                return Err(format!("{name}: row {bad}, GPU drew {} and host pick {} on the same logits", gpu[bad], host[bad]));
            }
            if name == "top 40" && !gpu.iter().zip(&host).all(|(a, b)| a == b) {
                let bad = gpu.iter().zip(&host).position(|(a, b)| a != b).unwrap();
                return Err(format!("{name}: row {bad}, GPU drew {} and host pick {} on the same logits", gpu[bad], host[bad]));
            }
            if name == "all" { told.push(format!("{name}: batch and single rows agree, host pick agrees {agree}/{NR} (Gumbel-max coupling)")); }
            else { told.push(format!("{name}: GPU equals host pick on {agree}/{NR} rows, batched and single agree")); }
        }
        Ok(told.join("; "))
    }
    fn verify_experts(&mut self) -> Result<String, String> {
        if !self.m.store.summed() { return Ok("set PYROCLAST_SUMS to check the experts".into()); }
        let mut n = 0usize;
        for e in 0..self.m.all() {
            let bytes = unsafe { std::slice::from_raw_parts(self.m.expert(e), self.m.size(e)) };
            if !self.m.store.right(e, bytes) { return Err(format!("expert {e} has other bytes in RAM")); }
            n += 1;
        }
        Ok(format!("all {n} experts have the bytes of the file"))
    }
    fn profile(&mut self) {
        self.reset();
        let ids = [1u32, 2, 3, 4];
        self.prepare(&ids[..3]);
        self.block_secs = [0.0; BLOCKS];
        self.block_count = 0;
        self.stats.cpu_us = 0;
        self.times = [0.0; 6];
        PROF.with(|c| c.set(Prof::default()));
        self.profiling = true;
        PROF_ON.store(true, Relaxed);
        let t = Instant::now();
        let (logits, _) = self.process(ids[3], Ask::Host);
        PROF_ON.store(false, Relaxed);
        self.profiling = false;
        let host = PROF.with(|c| c.get());
        let total = t.elapsed().as_secs_f64() * 1e3;
        let cpu = self.stats.cpu_us as f64 / 1e3;
        let sp = Sampling { temp: 0.7, top_p: 0.95, min_p: 0.005, top_k: 0, seed: 1, penalty: Default::default() };
        let sampling = if let Some(l) = &logits { let ts = Instant::now(); let _ = pick(l, &sp, uniform(sp.seed, 0)); ts.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        println!("profile: one Hy4 token in {:.1} ms, CPU experts {:.2} ms, other {:.2} ms, {} block passes", total, cpu, total - cpu, self.block_count);
        println!("  times: wait {:.2}, plan {:.2}, cpu {:.2}, end {:.2}, all {:.2}", self.times[0], self.times[1], self.times[2], self.times[4], self.times[5]);
        println!("  host breakdown: launch {:.2} ms, copy {:.2} ms, sync {:.2} ms, sampling {:.2} ms (host pick, temp 0.7, top_p 0.95, min_p 0.005)", host.launch * 1e3, host.copy * 1e3, host.sync * 1e3, sampling);
        let mut top: Vec<(usize, f64)> = self.block_secs.iter().enumerate().map(|(i, &v)| (i, v * 1e3)).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("  slowest blocks (ms): {:?}", top.iter().take(8).map(|(b, ms)| (*b, (*ms * 10.0).round() / 10.0)).collect::<Vec<_>>());
    }
    fn timeline(&mut self) {
        let n = self.block_count.max(1) as f64;
        println!("Hy4 timeline over {} passes, average block times (us):", self.block_count);
        for b in 0..BLOCKS {
            let us = self.block_secs[b] * 1e6 / n;
            if b % 6 == 0 { println!("  block {b:2} {us:8.1} us{}", if model::is_sparse(b) { " (sparse)" } else { "" }); }
        }
    }
}

pub fn verify_indexer() -> Result<String, String> { super::test::verify_indexer() }
