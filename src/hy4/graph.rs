// Hy4.1 flash on the GPU: its kernels, buffers, attention, indexer, Engram and expert launches.
// Part of the shared engine (src/engine.rs); see mod.rs.
use super::model::{self, Ffn, Head, Model};
use super::table::Table as EngramTable;
use crate::gguf;
use crate::mem::Vram;
use crate::rows::Batch as Fetched;
use std::cell::{Cell, RefCell};

pub const NEAR_BYTES: usize = ENGRAM_MODULES * ENGRAM_COLS * ENGRAM_ROW;
pub const ROWS_PER_TOKEN: usize = ENGRAM_MODULES * ENGRAM_COLS;
pub const LOOKAHEAD: usize = 32;
/// Decode verification pass width and the kernel argument arrays' token limit.
pub const VT: usize = 16;
/// Prompt tokens processed in one chunked pass, so each expert weight is read for many tokens.
pub const PVT: usize = 128;
pub type NearWords = [Option<u32>; ENGRAM_NGRAM];

const IMG: u32 = crate::tok::hy4::IMAGE_PAD;
const MOE: usize = MOE_COUNT;
const XI: usize = LATENT;
const XO: usize = LATENT;
const XM: usize = M;
const LOGITS: usize = 262144;
const AHEAD_TOKENS: usize = usize::MAX;
const FORESEEN: usize = 0;
const WARM: usize = 0;
const WARMED: f32 = 1.0;
const TURNS: bool = false;
const HINT: usize = 0;
const SSD_CHUNK: usize = PVT;
const MAX_PARTS: usize = 40;
const RING_DIV: usize = 32; // tokens per extra staging-ring part, see `lent`
fn prompt_c(t: usize, chunk: usize) -> usize { t.min(chunk) }
const ABATCH: usize = 128;
const TOPN: usize = 2048;
const PICKS: usize = 512;
const OFFER: usize = 16384;
const SHARES: bool = true; // the GPU helps with experts that are not in VRAM
const DRAFT_WORTH: f32 = 0.5;
const DRAFT_LEAVES: bool = false;
const DRAFTS: usize = 3;
const PACE: [(f32, f32); 2] = [(1.0, 35.0), (2.0, 50.0)];
const SLOW: f32 = 400.0;
const RING: usize = VT + 1;
const FEW_STATES: usize = RING;
const ROOMY: usize = 0;
const ONE_STATE: bool = true;
const SHOWN: usize = 0;
const STATE: usize = 8;
const XT: (usize, u32) = (128, 192);
const XG: (u32, u32) = ((XM / 32) as u32, (LATENT / 64) as u32);
const LAT_F32: bool = true;
const MAIL: usize = 8192;
const ROUTE: usize = 4 + KX * 12;
const KV_BLOCK: usize = 4096;
const KV_IDX_BLOCK: usize = 0;
fn kv_block(kv: Kv) -> Result<usize, String> { if kv == Kv::F16 { Ok(KV_BLOCK) } else { Err(format!("--kv {}: Hy4 keeps its latent KV and indexer caches in f16 only", kv.name())) } }
fn kv_kv_block(_: Kv) -> usize { 0 }
fn kv_kv_layer(_: Kv) -> usize { 0 }
fn kv_stage_layer(_: Kv) -> usize { 0 }
struct SpillKernels;
impl SpillKernels { fn new(_: &Module) -> SpillKernels { SpillKernels } }
fn touch(m: &Model, e: usize, p: usize, _: usize) {
    for i in (0..m.size(e)).step_by(64) { unsafe { std::ptr::read_volatile((p + i) as *const u8) }; }
}

kernels! {
    d_table d_token d_copy d_flag d_stamp s_adjust s_max s_gum s_sum s_pick t_hist t_pick t_count t_emit m_sum m_pick
    d_rms_norm d_q8 p_q8 d_rope p_rope d_add d_ihc_pre d_ihc_post d_ihc_head d_sandwich p_sandwich
    d_q8_glu p_q8_glu d_routed_up d_routed_down d_f32_rows p_f32_rows d_gate_mul
    d_absorb_q p_absorb_q d_mla_kv d_attn_swa p_attn_swa p_attn_swa_long d_attn_sparse p_attn_sparse
    d_indexer_store p_indexer_store d_indexer_pool d_pool_norm d_indexer_weights p_indexer_weights d_indexer_score d_indexer_topk
    d_put4 d_embed d_engram_norm d_engram_kv d_engram_delta d_head_bf16 p_head_bf16 p_kv_store
    d_route_shared d_route_share d_experts_shared1 d_experts_shared2 d_merge_shared
    p_route_shared p_groups_s1 p_groups_s2 p_merge_shared
    d_embed_any p_any p_any_glu d_head_any p_head_any
    p_absorb_q_any p_attn_swa_any p_attn_swa_long_any p_attn_sparse_any
    d_experts_shared1_any d_experts_shared2_any p_groups_s1_any p_groups_s2_any
}

struct Batched;
impl Batched { fn new(_: &Module) -> Batched { Batched } }

/// VRAM scratch. All buffers and the per-chat context caches live in Vram from startup.
#[derive(Clone, Copy, Default)]
struct Scratch {
    // shared engine fields
    hist: Ptr, meta: Ptr, cnt: Ptr, red: Ptr, vocab: Ptr, token: Ptr, list: Ptr, groups: Ptr, tasks: Ptr, xa: Ptr, lat: Ptr,
    // caches and constants
    ctx: usize, swa: Ptr, sparse: Ptr, indexer: Ptr, turns_sparse: Ptr, turns_swa: Ptr,
    // model buffers
    st: Ptr, cur: Ptr, cur2: Ptr, xn: Ptr, mix1: Ptr, mix2: Ptr,
    qr_raw: Ptr, qr: Ptr, qraw: Ptr, qcur: Ptr, kvraw: Ptr,
    attn_lat: Ptr, gate_logits: Ptr, attn_out: Ptr,
    ffn_mid: Ptr, ffn_out: Ptr, shared_mid: Ptr,
    latf: Ptr, lat_out: Ptr, routed_full: Ptr, shared_out: Ptr,
    route_logits: Ptr, route: Ptr, cur_h: Ptr,
    eng_norm: Ptr, eng_kv: Ptr, valid: Ptr, eng_rows: Ptr,
    idx_ik_raw: Ptr, idx_ik: Ptr, idx_q: Ptr, idx_w: Ptr,
    pool_raw: Ptr, pool_norm: Ptr, pool_cells: Ptr, pool_mask: Ptr, pool_pos: Ptr,
    tail: Ptr, scores: Ptr, selected: Ptr, kv_chunk: Ptr, chunk_pos: Ptr, chunk_start: Ptr, pic_buf: Ptr, swa_work: Ptr,
    expert_mid: Ptr, expert_out: Ptr, part: Ptr,
}
impl Scratch {
    fn fixed(_: &mut Vram) -> Scratch { Scratch::default() }
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        let init = ctx != 0;
        let n = if init { VT } else { c.max(1) };
        let g = |get: &mut dyn FnMut(usize) -> Ptr, words: usize| get(words * 4);
        let max_pool = ctx.div_ceil(KPOOL).max(1) + 1;
        let (swa, sparse, indexer, turns_sparse, turns_swa, pool_cells, pool_mask, pool_pos, pool_raw, pool_norm, swa_work) = if init {
            let turns_sparse = get(ROPE_TURNS * 8);
            let turns_swa = get(ROPE_TURNS * 8);
            let pool_cells = g(get, max_pool * 4);
            let pool_pos = g(get, max_pool * 3);
            let pool_mask = g(get, max_pool);
            let pool_raw = g(get, max_pool * INDEXER_KEY);
            let pool_norm = g(get, max_pool * INDEXER_KEY);
            let swa_work = g(get, HEADS_SWA * SWA_RING);
            (get(SWA_LAYERS * ctx * KV_BYTES), get(SPARSE_LAYERS * ctx * KV_BYTES), get(SPARSE_LAYERS * ctx * IDX_BYTES), turns_sparse, turns_swa, pool_cells, pool_mask, pool_pos, pool_raw, pool_norm, swa_work)
        } else {
            (self.swa, self.sparse, self.indexer, self.turns_sparse, self.turns_swa, self.pool_cells, self.pool_mask, self.pool_pos, self.pool_raw, self.pool_norm, self.swa_work)
        };
        let maxp = if init { ctx } else { self.ctx }.div_ceil(KPOOL).max(1) + 1;
        let (hist, meta, cnt, red, vocab, token, list, groups, tasks, route, expert_out) = if init {
            (get(ABATCH * 2048 * 4), get(ABATCH * 16), get(ABATCH * 1024), get(VT * 2048), get(VT * LOGITS * 4), get(256),
             get(VT * TOPN * 4), get(1 << 20), get(TASKS * 4 + 4096), get(VT * ROUTE), g(get, VT * KX * LATENT))
        } else {
            (self.hist, self.meta, self.cnt, self.red, self.vocab, self.token, self.list, self.groups, self.tasks, self.route, self.expert_out)
        };
        let latf = g(get, n * LATENT);
        let s = Scratch {
            hist, meta, cnt, red, vocab, token, list, groups, tasks, xa: g(get, n * H), lat: latf,
            ctx: if init { ctx } else { self.ctx }, swa, sparse, indexer, turns_sparse, turns_swa,
            st: g(get, n * 4 * H), cur: g(get, n * H), cur2: g(get, n * H), xn: g(get, n * H),
            mix1: g(get, n * 8), mix2: g(get, n * 8),
            qr_raw: g(get, n * QR), qr: g(get, n * QR), qraw: g(get, n * HEADS_SWA * KEY_MLA), qcur: g(get, n * HEADS_SWA * KEY_LEN), kvraw: g(get, n * KEY_LEN),
            attn_lat: g(get, n * HEADS_SWA * VAL_MLA), gate_logits: g(get, n * HEADS_SWA * VAL_MLA), attn_out: g(get, n * H),
            ffn_mid: g(get, n * DENSE_FFN), ffn_out: g(get, n * H), shared_mid: g(get, n * M),
            latf, lat_out: g(get, n * LATENT), routed_full: g(get, n * H), shared_out: g(get, n * H),
            route_logits: g(get, n * EXPERTS), route, cur_h: g(get, n * H),
            eng_norm: g(get, n * 16 * ENGRAM_ROW), eng_kv: g(get, n * 5 * H), valid: g(get, n * 16), eng_rows: get(n * NEAR_BYTES),
            idx_ik_raw: g(get, n * INDEXER_KEY), idx_ik: g(get, n * INDEXER_KEY), idx_q: g(get, n * INDEXER_HEADS * INDEXER_KEY), idx_w: g(get, n * INDEXER_HEADS),
            pool_raw, pool_norm, pool_cells, pool_mask, pool_pos,
            tail: g(get, n * 4), scores: g(get, maxp * n), selected: g(get, n * TOP_K), kv_chunk: get(n * KEY_LEN * 2), chunk_pos: g(get, n * 3), chunk_start: g(get, n),
            pic_buf: g(get, n * H), swa_work,
            expert_mid: g(get, n * KX * M), expert_out, part: g(get, n * KX * LATENT),
            ..Scratch::default()
        };
        if init {
            let strm = Stream::new();
            let ts = rope_turns(model::ROPE_BASE);
            let tw = rope_turns(model::ROPE_BASE_SWA);
            strm.copy_h2d(turns_sparse, ts.as_ptr() as _, ts.len() * 8);
            strm.copy_h2d(turns_swa, tw.as_ptr() as _, tw.len() * 8);
            let cells: Vec<u32> = (0..max_pool).flat_map(|p| { let b = (p * KPOOL) as u32; [b, b + 1, b + 2, b + 3] }).collect();
            strm.copy_h2d(pool_cells, cells.as_ptr() as _, cells.len() * 4);
            let pos3 = vec![0i32; max_pool * 3];
            strm.copy_h2d(pool_pos, pos3.as_ptr() as _, pos3.len() * 4);
            strm.zero(pool_mask, max_pool);
            strm.sync();
        }
        s
    }
    fn size(self, c: usize) -> usize {
        let mut at = 0usize;
        self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0);
        at
    }
}
/// Host buffer for Engram row fetches, owned by the shared engine's `near` field.
struct Near { buf: *mut u8, slots: usize, now: RefCell<Vec<u32>> }
unsafe impl Send for Near {}
impl Near {
    fn new(_: &Model, chunk: usize) -> Near {
        let slots = chunk.max(VT);
        Near { buf: hip::host_alloc(slots * NEAR_BYTES, true), slots, now: RefCell::new(vec![]) }
    }
}
impl Drop for Near { fn drop(&mut self) { hip::host_free(self.buf); } }

/// Per-chat Hy4 position state. The context caches themselves are position-indexed in Scratch.
#[derive(Default)]
struct Own { tpos: RefCell<Vec<i32>>, next_pos: Cell<i32> }
impl Own { fn new(_: &mut Vram) -> Own { Own::default() } }
impl Engine {
    fn swap_own(&mut self, _: &mut Own) {}
    fn past(&self, _: &Own) -> Ptr { 0 }
    fn shares(&self) -> bool { false }
    fn step_by_step(&self) -> bool { true }
    fn for_draft(&self) -> Ptr { self.sc.xa }
    fn soon(&mut self, _: &[u32]) {}
    fn now_too(&mut self, _: &[u32]) {}
    fn near_over(&mut self) {}
    fn near_next(&mut self, _: &[u32], _: Option<usize>) {}
    fn complete(&self) -> bool { true }
    fn tokens_after(&self, t: usize) -> usize { t }
    fn prompt_pairs(&mut self, _: &[u32], _: usize, _: usize) {}
    fn profile_decode(&mut self) { println!("no timings of single kernels for this model"); }
    pub fn profile_prefill(&mut self) {}
    fn forget(&mut self) { let own = &self.chats[self.cur].own; own.tpos.borrow_mut().clear(); own.next_pos.set(0); }
    fn now(&mut self, ids: &[u32]) { *self.near.now.borrow_mut() = ids.to_vec(); }
    fn draft_catch_up(&mut self, _: u32) {}
    fn draft(&mut self, _: u32, _: usize, _: (f32, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) { (p(self.h_ids) + 32, vec![]) }
    fn restored(&self) { self.sync_pos(); }
    fn turned(&mut self) { self.sync_pos(); }
    fn share_test(&self) -> Result<String, String> { super::test::verify_share() }
    pub fn verify_indexer(&self) -> Result<String, String> { super::test::verify_indexer() }
}

#[repr(C)] #[derive(Clone, Copy)] struct RmsArgs { x: Ptr, w: Ptr, y: Ptr, n: i32, rows: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPreArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPostArgs { st: Ptr, cur: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcHeadArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, y: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramNormArgs { rows: Ptr, norm: Ptr, valid: Ptr, y: Ptr, t: i32, row_stride: i32, row_bytes: i32, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramKvArgs { w: Ptr, s: Ptr, r: Ptr, bias: Ptr, kv: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct EngramDeltaArgs { st: Ptr, kv: Ptr, gate: Ptr, pre_gamma: Ptr, hc_scale: Ptr, valid: Ptr, t: i32 }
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
#[repr(C)] #[derive(Clone, Copy)] struct IdxScoreArgs { q: Ptr, keys: Ptr, w: Ptr, mask: Ptr, out: Ptr, n: i32, pos0: i32, t: i32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct TopkArgs { scores: Ptr, pools: Ptr, tail: Ptr, out: Ptr, n: i32, pos0: i32, t: i32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct EmbedArgs { table: Ptr, y: Ptr, row: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct F32RowsArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AddArgs { a: Ptr, b: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, bias: Ptr, k: i32, rows: i32, t: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAnyArgs { w: Ptr, x: Ptr, y: Ptr, bias: Ptr, fmt: u32, k: i32, rows: i32, t: i32, stride: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAnyGluArgs { gw: Ptr, uw: Ptr, x: Ptr, mid: Ptr, gfmt: u32, ufmt: u32, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HeadAnyArgs { w: Ptr, x: Ptr, y: Ptr, fmt: u32, k: i32, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PHeadAnyArgs { w: Ptr, x: Ptr, y: Ptr, fmt: u32, k: i32, rows: i32, t: i32, scale: f32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EmbedAnyArgs { table: Ptr, y: Ptr, row: u32, fmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAbsorbAnyArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32, t: i32, kfmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSwaAnyArgs { q: Ptr, ring: Ptr, fresh: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, starts: Ptr, pos0: i32, t: i32, vfmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSparseAnyArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32, t: i32, vfmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PF32Args { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PSandwichArgs { x: Ptr, w: Ptr, st: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRopeArgs { x: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, stride: i32, off: i32, mrope: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAbsorbArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PKvStoreArgs { src: Ptr, dst: Ptr, pos0: i32, n: i32, slots: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSwaArgs { q: Ptr, ring: Ptr, fresh: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, starts: Ptr, pos0: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSparseArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PIdxStoreArgs { ik: Ptr, vw: Ptr, vs: Ptr, gw: Ptr, gs: Ptr, vf: Ptr, gf: Ptr, out: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PIdxWArgs { w: Ptr, x: Ptr, out: Ptr, scale: f32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PHeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32, scale: f32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Put4Args { x: Ptr, st: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteSharedArgs { logits: Ptr, bias: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteShareArgs { logits: Ptr, bias: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32, cpu: f32, gpu: f32, begin: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertsShared1Args { arena: Ptr, ram: Ptr, route: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertsShared2Args { arena: Ptr, ram: Ptr, route: Ptr, mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MergeSharedArgs { route: Ptr, gpu: Ptr, cpu: Ptr, flag: Ptr, y: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRouteSArgs { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PGroupsS1Args { groups: Ptr, tasks: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGroupsS2Args { groups: Ptr, tasks: Ptr, mid: Ptr, part: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PMergeSArgs { wts: Ptr, on: Ptr, part: Ptr, cpu: Ptr, y: Ptr }

// ---------------------------------------------------------------- Engram rows, cache positions, layout helpers
pub fn row_ids(table: &EngramTable, near: NearWords) -> ([u32; ROWS_PER_TOKEN], [f32; ENGRAM_COLS]) {
    let (ids, valid) = table.all(near);
    let mut flat = [0u32; ROWS_PER_TOKEN];
    for m in 0..ENGRAM_MODULES { flat[m * ENGRAM_COLS..(m + 1) * ENGRAM_COLS].copy_from_slice(&ids[m]); }
    (flat, valid)
}
pub fn many_ids(table: &EngramTable, nears: &[NearWords]) -> (Vec<u32>, Vec<[f32; ENGRAM_COLS]>) {
    let mut ids = Vec::with_capacity(nears.len() * ROWS_PER_TOKEN);
    let mut valids = Vec::with_capacity(nears.len());
    for &w in nears { let (a, v) = row_ids(table, w); ids.extend_from_slice(&a); valids.push(v); }
    (ids, valids)
}
pub const KV_F16: usize = KEY_LEN;
pub const KV_BYTES: usize = KEY_LEN * 2;
pub const SWA_RING: usize = 16384;
pub const SWA_LAYERS: usize = BLOCKS - INDEXER_LAYERS.len();
pub const SPARSE_LAYERS: usize = INDEXER_LAYERS.len();
pub const IDX_F16: usize = 2 * INDEXER_KEY;
pub const IDX_BYTES: usize = IDX_F16 * 2;
pub const SWA_BYTES: usize = SWA_LAYERS * SWA_RING * KV_BYTES;
pub const ROPE_TURNS: usize = ROT / 2;
pub fn swa_index(il: usize) -> Option<usize> { if il >= BLOCKS || INDEXER_LAYERS.contains(&il) { return None; } Some((0..il).filter(|&b| !INDEXER_LAYERS.contains(&b)).count()) }
pub fn sparse_index(il: usize) -> Option<usize> { INDEXER_LAYERS.iter().position(|&b| b == il) }
pub fn swa_visible(pos: usize) -> (usize, usize) { let n = (pos + 1).min(SWA); (pos + 1 - n, n) }
pub fn swa_slot(pos: usize) -> usize { pos % SWA_RING }
pub fn picture_position(base: i32, ow: usize, oh: usize, i: usize) -> [i32; 3] { assert!(i < (ow + 1) * oh); let nx = ow + 1; [base, base + (i / nx) as i32, base + (i % nx) as i32] }
pub fn picture_advance(ow: usize, oh: usize) -> i32 { (ow + 1).max(oh) as i32 }
pub fn sparse_bytes(ctx: usize) -> usize { SPARSE_LAYERS * ctx * KV_BYTES }
pub fn indexer_bytes(ctx: usize) -> usize { SPARSE_LAYERS * ctx * IDX_BYTES }
/// Bytes per token of the full linear SWA + sparse + indexer cache.
pub const CACHE_PER_TOKEN: usize = BLOCKS * KV_BYTES + SPARSE_LAYERS * IDX_BYTES;
pub fn context_limit(free: usize, reserve: usize, model_ctx: usize) -> usize {
    let avail = free.saturating_sub(reserve).saturating_sub(1 << 30);
    (avail / (CACHE_PER_TOKEN + 512)).max(1).min(model_ctx)
}
pub fn rope_turns(base: f64) -> Vec<f64> { (0..ROPE_TURNS).map(|i| base.powf(-2.0 * i as f64 / ROT as f64) / (2.0 * std::f64::consts::PI)).collect() }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLayout { pub swa: Ptr, pub sparse: Ptr, pub indexer: Ptr, pub ctx: usize }
impl CacheLayout {
    pub fn new(swa: Ptr, sparse: Ptr, indexer: Ptr, ctx: usize) -> CacheLayout { CacheLayout { swa, sparse, indexer, ctx } }
    pub fn swa_base(&self, il: usize) -> Option<Ptr> { swa_index(il).map(|i| self.swa + (i * SWA_RING * KV_BYTES) as Ptr) }
    pub fn swa_slot(&self, il: usize, pos: usize) -> Option<Ptr> { self.swa_base(il).map(|b| b + (swa_slot(pos) * KV_BYTES) as Ptr) }
    pub fn sparse_slot(&self, il: usize, pos: usize) -> Option<Ptr> { sparse_index(il).map(|i| { assert!(pos < self.ctx); self.sparse + ((i * self.ctx + pos) * KV_BYTES) as Ptr }) }
    pub fn indexer_slot(&self, il: usize, pos: usize) -> Option<Ptr> { sparse_index(il).map(|i| { assert!(pos < self.ctx); self.indexer + ((i * self.ctx + pos) * IDX_BYTES) as Ptr }) }
}

pub struct LookNear { ring: *mut u8, slots: usize, at: Cell<usize> }
unsafe impl Send for LookNear {}
unsafe impl Sync for LookNear {}
impl LookNear {
    pub fn new(slots: usize) -> LookNear { assert!(slots > 0); let ring = hip::host_alloc(slots * NEAR_BYTES, true); LookNear { ring, slots, at: Cell::new(0) } }
    pub fn slot(&self) -> *mut u8 { let i = self.at.get(); self.at.set((i + 1) % self.slots); unsafe { self.ring.add(i * NEAR_BYTES) } }
    pub fn bytes(&self) -> *mut u8 { self.ring }
    pub fn fetch(&self, rows: &crate::rows::Rows, table: &EngramTable, near: NearWords) -> (Arc<Fetched>, [f32; ENGRAM_COLS], *mut u8) {
        let p = self.slot(); let (ids, valid) = row_ids(table, near); (rows.fetch(&ids, Some(p)), valid, p)
    }
    pub fn fetch_into(&self, rows: &crate::rows::Rows, table: &EngramTable, near: NearWords, to: *mut u8) -> (Arc<Fetched>, [f32; ENGRAM_COLS]) {
        let (ids, valid) = row_ids(table, near); (rows.fetch(&ids, Some(to)), valid)
    }
    pub fn fetch_many(&self, rows: &crate::rows::Rows, table: &EngramTable, nears: &[NearWords], to: *mut u8) -> (Arc<Fetched>, Vec<[f32; ENGRAM_COLS]>) {
        let (ids, valids) = many_ids(table, nears); (rows.fetch(&ids, Some(to)), valids)
    }
}
impl Drop for LookNear { fn drop(&mut self) { hip::host_free(self.ring); } }
pub fn chunk(tokens: usize) -> *mut u8 { hip::host_alloc(tokens * NEAR_BYTES, true) }
pub fn chunk_free(p: *mut u8) { hip::host_free(p); }

impl Engine {
    fn sync_pos(&self) {
        let own = &self.chats[self.cur].own;
        let len = self.tokens.len();
        let mut tpos = own.tpos.borrow_mut();
        if tpos.len() > len { tpos.truncate(len); }
        if tpos.len() != len { let (v, next) = self.build_positions(&self.tokens); *tpos = v.into_iter().map(|p| p[0]).collect(); own.next_pos.set(next); }
        else if len == 0 { own.next_pos.set(0); }
        else {
            let last = len - 1;
            let next = if let Some((p, loc)) = self.picture_at(last) {
                if loc + 1 == p.tokens() { tpos[last] + picture_advance(p.gw, p.gh) } else { tpos[last] }
            } else { tpos[last] + 1 };
            own.next_pos.set(next);
        }
    }
    fn build_positions(&self, toks: &[u32]) -> (Vec<[i32; 3]>, i32) {
        let mut out = Vec::with_capacity(toks.len());
        let mut next = 0i32;
        for (abs, &t) in toks.iter().enumerate() {
            if let Some((p, loc)) = self.picture_at(abs) {
                out.push(picture_position(next, p.gw, p.gh, loc));
                if loc + 1 == p.tokens() { next += picture_advance(p.gw, p.gh); }
            } else {
                if t >> 31 == 1 { panic!("Hy4 picture token at {abs} has no picture span"); }
                out.push([next, next, next]); next += 1;
            }
        }
        (out, next)
    }
    fn picture_at(&self, idx: usize) -> Option<(&crate::picture::Picture, usize)> {
        self.pictures.iter().find_map(|(at, p)| (idx >= *at && idx < *at + p.tokens()).then_some((p.as_ref(), idx - *at)))
    }
    fn positions_for(&self, toks: &[u32], pos0: usize) -> (Vec<[i32; 3]>, i32) {
        self.sync_pos();
        let own = &self.chats[self.cur].own;
        let mut next = own.next_pos.get();
        let mut out = Vec::with_capacity(toks.len());
        for (i, &t) in toks.iter().enumerate() {
            let abs = pos0 + i;
            if let Some((p, loc)) = self.picture_at(abs) {
                out.push(picture_position(next, p.gw, p.gh, loc));
                if loc + 1 == p.tokens() { next += picture_advance(p.gw, p.gh); }
            } else {
                if t >> 31 == 1 { panic!("Hy4 picture token at {abs} has no picture span"); }
                out.push([next, next, next]); next += 1;
            }
        }
        (out, next)
    }
    fn swa_starts(&self, pos_hist: &[i32], pos_info: &[[i32; 3]], pos0: usize) -> Vec<i32> {
        let window = SWA as i32;
        let mut out = Vec::with_capacity(pos_info.len());
        for i in 0..pos_info.len() {
            let t = pos_info[i][0];
            let thresh = t - (window - 1);
            let mut start = pos_hist.partition_point(|&x| x < thresh);
            if start == pos_hist.len() { start = pos0 + pos_info[..=i].partition_point(|p| p[0] < thresh); }
            if start > pos0 + i { start = pos0 + i; }
            out.push(start as i32);
        }
        out
    }
    fn update_pool_pos(&self, pos_info: &[[i32; 3]], pos0: usize) {
        for (i, p) in pos_info.iter().enumerate() {
            let abs = pos0 + i;
            if abs % KPOOL == 0 {
                let group = abs / KPOOL;
                self.main.copy_h2d(self.sc.pool_pos + (group * 3 * 4) as Ptr, p.as_ptr() as _, 12);
            }
        }
    }
    fn swa_base(&self, il: usize) -> Ptr { self.sc.swa + (swa_index(il).unwrap() * self.sc.ctx * KV_BYTES) as Ptr }
    fn sparse_base(&self, il: usize) -> Ptr { self.sc.sparse + (sparse_index(il).unwrap() * self.sc.ctx * KV_BYTES) as Ptr }
    fn indexer_base(&self, il: usize) -> Ptr { self.sc.indexer + (sparse_index(il).unwrap() * self.sc.ctx * IDX_BYTES) as Ptr }
    fn append_positions(&self, posv: &[[i32; 3]], next: i32) {
        let own = &self.chats[self.cur].own;
        let mut tpos = own.tpos.borrow_mut();
        for p in posv { tpos.push(p[0]); }
        own.next_pos.set(next);
    }

    fn gemv(&self, m: &Head, x: Ptr, y: Ptr, t: usize) {
        if m.fmt == 0 {
            if t == 1 {
                self.main.launch(self.k.d_head_bf16, (m.n.div_ceil(8) as u32, 1), 256, &HeadArgs { w: m.w, x, y, k: m.k as i32, rows: m.n as i32, scale: 1.0 });
            } else {
                self.main.launch(self.k.p_head_bf16, (m.n.div_ceil(8) as u32, 1), 256, &PHeadArgs { w: m.w, x, y, k: m.k as i32, rows: m.n as i32, t: t as i32, scale: 1.0, stride: LOGITS as i32 });
            }
        } else if t == 1 {
            self.main.launch(self.k.d_head_any, (m.n.div_ceil(8) as u32, 1), 256, &HeadAnyArgs { w: m.w, x, y, fmt: m.fmt, k: m.k as i32, rows: m.n as i32, scale: 1.0 });
        } else {
            self.main.launch(self.k.p_head_any, (m.n.div_ceil(8) as u32, 1), 256, &PHeadAnyArgs { w: m.w, x, y, fmt: m.fmt, k: m.k as i32, rows: m.n as i32, t: t as i32, scale: 1.0, stride: LOGITS as i32 });
        }
    }
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups(n0 + inc * (t - 1), 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(self.k.t_hist, g, 256, &a);
            self.main.launch(self.k.t_pick, (1, t as u32), 32, &a);
        }
        self.main.launch(self.k.t_count, g, 256, &a);
        self.main.launch(self.k.t_emit, g, 256, &a);
    }
    fn hidden(&self, t: usize) {
        let model = &self.m;
        let sc = &self.sc;
        let hm = &model.head_hc;
        self.main.launch(self.k.d_ihc_head, (t as u32, 1), 256, &IhcHeadArgs { h: sc.st, f: hm.func, scale: hm.scale, base: hm.base, y: sc.cur_h, n: H as i32, t: t as i32 });
        self.main.launch(self.k.d_rms_norm, (t as u32, 1), 256, &RmsArgs { x: sc.cur_h, w: model.output_norm, y: sc.xa, n: H as i32, rows: t as i32, eps: NORM_EPS as f32 });
    }
    fn expert_shape(&self, _: usize) -> (usize, u32, Kernel, Kernel) { (XT.0, XT.1, self.k.p_groups_s1, self.k.p_groups_s2) }
    fn run_experts(&self, layer: usize, b: &Batch, _: (usize, u32, Kernel, Kernel)) {
        let n = (b.g1 - b.g0) as u32;
        if n == 0 { return; }
        let (sc, m) = (&self.sc, &self.m);
        let groups = sc.groups + (b.g0 * 16) as Ptr;
        let tasks = sc.tasks + (b.t0 * 4) as Ptr;
        let kind = model::Model::kernel_kind(m.kinds[layer]);
        if model::Model::is_any_kind(m.kinds[layer]) {
            self.main.launch(self.k.p_groups_s1_any, (XM.div_ceil(32) as u32, n), 192, &PGroupsS1Args { groups, tasks, x: sc.latf, mid: sc.expert_mid, kind });
            self.main.launch(self.k.p_groups_s2_any, (LATENT.div_ceil(64) as u32, n), 192, &PGroupsS2Args { groups, tasks, mid: sc.expert_mid, part: sc.part, kind });
        } else {
            self.main.launch(self.k.p_groups_s1, (XM.div_ceil(32) as u32, n), 192, &PGroupsS1Args { groups, tasks, x: sc.latf, mid: sc.expert_mid, kind });
            self.main.launch(self.k.p_groups_s2, (LATENT.div_ceil(64) as u32, n), 192, &PGroupsS2Args { groups, tasks, mid: sc.expert_mid, part: sc.part, kind });
        }
    }

    /// Runs all 42 blocks for `toks` starting at token position `pos0`.
    /// `decode`: routed experts go through the shared mailbox service; otherwise through `self.experts()`.
    fn eval_batch(&mut self, toks: &[u32], pos0: usize, decode: bool) {
        let n = toks.len();
        assert!(n >= 1 && n <= 16384, "Hy4 batch holds 1 to 16384 tokens");
        self.sync_pos();
        let own = &self.chats[self.cur].own;
        let pos_hist = own.tpos.borrow().clone();
        let (posv, new_pos) = self.positions_for(toks, pos0);
        let starts = self.swa_starts(&pos_hist, &posv, pos0);
        self.update_pool_pos(&posv, pos0);
        let model = self.m.clone();
        let sc = self.sc;
        let (s, k) = (self.main, self.k);
        let proj = |m: &model::Mat, x: Ptr, y: Ptr, bias: Ptr, width: usize, rows: usize, t: usize| {
            if m.fmt == 0 {
                s.launch(k.p_q8, (rows.div_ceil(16) as u32, 1), 256, &P8Args { w: m.w, s: m.s, x, y, bias, k: width as i32, rows: rows as i32, t: t as i32, scale: 1.0 });
            } else {
                s.launch(k.p_any, (rows.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: m.w, x, y, bias, fmt: m.fmt, k: width as i32, rows: rows as i32, t: t as i32, stride: rows as i32, scale: 1.0 });
            }
        };
        let glu = |g: &model::Mat, u: &model::Mat, x: Ptr, mid: Ptr, width: usize, rows: usize, t: usize| {
            if g.fmt == 0 && u.fmt == 0 {
                s.launch(k.p_q8_glu, (rows.div_ceil(8) as u32, 1), 256, &P8GluArgs { gw: g.w, gs: g.s, uw: u.w, us: u.s, x, mid, k: width as i32, rows: rows as i32, t: t as i32 });
            } else {
                s.launch(k.p_any_glu, (rows.div_ceil(8) as u32, 1), 256, &PAnyGluArgs { gw: g.w, uw: u.w, x, mid, gfmt: g.fmt, ufmt: u.fmt, k: width as i32, rows: rows as i32, t: t as i32 });
            }
        };
        let mrope = (model.rope_sections || !self.pictures.is_empty()) as i32;
        let pos_host: Vec<i32> = posv.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let start_host: Vec<i32> = starts.clone();
        let mut tails = Vec::with_capacity(n * 4);
        let mut nears = Vec::with_capacity(n);
        for i in 0..n {
            let abs = pos0 + i;
            let b0 = (abs / KPOOL * KPOOL) as u32;
            tails.extend_from_slice(&[b0, (b0 + 1).min(abs as u32), (b0 + 2).min(abs as u32), (b0 + 3).min(abs as u32)]);
            let prev = |q: usize| if q >= pos0 { toks[q - pos0] } else { self.tokens[q] };
            nears.push([Some(toks[i]), abs.checked_sub(1).map(prev), abs.checked_sub(2).map(prev)]);
        }
        let row_bytes = model.rows.row();
        let near_bytes = row_bytes * ROWS_PER_TOKEN;
        let (row_ids, valids) = many_ids(&model.table, &nears);
        let flat_valid: Vec<f32> = valids.iter().flat_map(|v| v.iter().copied()).collect();
        let batch = model.rows.fetch(&row_ids, Some(self.near.buf));
        for i in 0..n {
            let tok = toks[i];
            if tok >> 31 == 0 {
                let y = sc.st + (i * 4 * H * 4) as Ptr;
                if model.embed_fmt == 0 {
                    s.launch(k.d_embed, (1, 1), 128, &EmbedArgs { table: model.embed_dev, y, row: tok });
                } else {
                    s.launch(k.d_embed_any, (1, 1), 128, &EmbedAnyArgs { table: model.embed_dev, y, row: tok, fmt: model.embed_fmt });
                }
            }
        }
        for (at, pic) in &self.pictures {
            let (from, to) = (pos0.max(*at), (pos0 + n).min(*at + pic.tokens()));
            if from >= to { continue; }
            let seen = pic.seen().expect("picture read before the prompt");
            let rows = &seen[(from - *at) * H..(to - *at) * H];
            s.copy_h2d(sc.pic_buf, rows.as_ptr() as _, rows.len() * 4);
            s.launch(k.d_put4, ((to - from) as u32, 1), 256, &Put4Args { x: sc.pic_buf, st: sc.st + ((from - pos0) * 4 * H * 4) as Ptr, t: (to - from) as i32 });
        }
        s.copy_h2d(sc.valid, flat_valid.as_ptr() as _, n * 16 * 4);
        s.copy_h2d(sc.tail, tails.as_ptr() as _, n * 16);
        s.copy_h2d(sc.chunk_pos, pos_host.as_ptr() as _, n * 3 * 4);
        s.copy_h2d(sc.chunk_start, start_host.as_ptr() as _, n * 4);
        batch.wait();
        s.copy_h2d(sc.eng_rows, self.near.buf as *const u8, n * near_bytes);
        let engram_kind = if model.table_ty == gguf::IQ4_NL { 1 } else { 0 };
        for b in 0..BLOCKS {
            let blk = &model.blocks[b];
            let sparse = model::is_sparse(b);
            let heads = model::head_count(b);
            let turns = if sparse { sc.turns_sparse } else { sc.turns_swa };
            if let Some(eng) = &blk.engram {
                let mi = model::engram_index(b).unwrap();
                let rows_ptr = sc.eng_rows + (mi * ENGRAM_COLS * row_bytes) as Ptr;
                s.launch(k.d_engram_norm, (n as u32, 1), 256, &EngramNormArgs { rows: rows_ptr, norm: eng.lookup_norm, valid: sc.valid, y: sc.eng_norm, t: n as i32, row_stride: near_bytes as i32, row_bytes: row_bytes as i32, kind: engram_kind });
                proj(&eng.kv, sc.eng_norm, sc.eng_kv, eng.kv_b, eng.kv.k, eng.kv.n, n);
                s.launch(k.d_engram_delta, (n as u32, 1), 256, &EngramDeltaArgs { st: sc.st, kv: sc.eng_kv, gate: eng.gate, pre_gamma: eng.pre_gamma, hc_scale: eng.hc_scale, valid: sc.valid, t: n as i32 });
            }
            let hc = &blk.hc_attn;
            s.launch(k.d_ihc_pre, (n as u32, 1), 256, &IhcPreArgs { h: sc.st, f: hc.func, scale: hc.scale, base: hc.base, cur: sc.cur, mix: sc.mix1, n: H as i32, t: n as i32 });
            s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.cur, w: blk.attn.norm, y: sc.xn, n: H as i32, rows: n as i32, eps: NORM_EPS as f32 });
            let att = &blk.attn;
            proj(&att.q_a, sc.xn, sc.qr_raw, 0, H, QR, n);
            s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.qr_raw, w: att.q_a_norm, y: sc.qr, n: QR as i32, rows: n as i32, eps: NORM_EPS as f32 });
            let qrows = heads * KEY_MLA;
            proj(&att.q_b, sc.qr, sc.qraw, 0, QR, qrows, n);
            s.launch(k.p_rope, (heads as u32, n as u32), 32, &PRopeArgs { x: sc.qraw, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: heads as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: n as i32 });
            if att.k_b.fmt == 0 {
                s.launch(k.p_absorb_q, ((heads * (KVR / 8)) as u32, n as u32), 256, &PAbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32, t: n as i32 });
            } else {
                s.launch(k.p_absorb_q_any, ((heads * (KVR / 8)) as u32, n as u32), 256, &PAbsorbAnyArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32, t: n as i32, kfmt: att.k_b.fmt });
            }
            proj(&att.kv_a_mqa, sc.xn, sc.kvraw, 0, H, KEY_LEN, n);
            s.launch(k.d_mla_kv, (n as u32, 1), 256, &MlaKvArgs { raw: sc.kvraw, norm: att.kv_a_norm, out: sc.kv_chunk, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: n as i32, mrope });
            if !sparse {
                let base = self.swa_base(b);
                let long = starts.iter().enumerate().any(|(i, &s)| pos0 + i + 1 - s as usize > model::SWA);
                if att.v_b.fmt == 0 {
                    let args = PAttnSwaArgs { q: sc.qcur, ring: base, fresh: sc.kv_chunk, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: sc.chunk_start, pos0: pos0 as i32, t: n as i32 };
                    if long { s.launch(k.p_attn_swa_long, (HEADS_SWA as u32, 1), 256, &args); }
                    else { s.launch(k.p_attn_swa, ((HEADS_SWA / 2) as u32, n as u32), 256, &args); }
                } else {
                    let args = PAttnSwaAnyArgs { q: sc.qcur, ring: base, fresh: sc.kv_chunk, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: sc.chunk_start, pos0: pos0 as i32, t: n as i32, vfmt: att.v_b.fmt };
                    if long { s.launch(k.p_attn_swa_long_any, (HEADS_SWA as u32, 1), 256, &args); }
                    else { s.launch(k.p_attn_swa_any, ((HEADS_SWA / 2) as u32, n as u32), 256, &args); }
                }
                let total = (n * KEY_LEN) as u32;
                s.launch(k.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: base, pos0: pos0 as i32, n: n as i32, slots: 0 });
            } else {
                let ix = att.indexer.as_ref().expect("sparse block has an indexer");
                let ibase = self.indexer_base(b);
                let sbase = self.sparse_base(b);
                proj(&ix.attn_q_b, sc.qr, sc.idx_q, 0, QR, INDEXER_HEADS * INDEXER_KEY, n);
                s.launch(k.p_rope, (INDEXER_HEADS as u32, n as u32), 32, &PRopeArgs { x: sc.idx_q, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope, t: n as i32 });
                proj(&ix.attn_k, sc.xn, sc.idx_ik_raw, 0, H, INDEXER_KEY, n);
                s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.idx_ik_raw, w: ix.k_norm, y: sc.idx_ik, n: INDEXER_KEY as i32, rows: n as i32, eps: NORM_EPS as f32 });
                s.launch(k.p_indexer_store, ((2 * INDEXER_KEY / 8) as u32, n as u32), 256, &PIdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: ibase + (pos0 * IDX_BYTES) as Ptr, t: n as i32 });
                let iw_scale = 1.0f32 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt();
                s.launch(k.p_indexer_weights, (1, n as u32), 256, &PIdxWArgs { w: ix.proj, x: sc.xn, out: sc.idx_w, scale: iw_scale, t: n as i32 });
                let max_sel = (pos0 + n - 1) / KPOOL;
                if max_sel > 0 {
                    let g = max_sel as u32;
                    s.launch(k.d_indexer_pool, (g.div_ceil(8), 1), 256, &IdxPoolArgs { cache: ibase, cells: sc.pool_cells, ape: ix.comp_ape, out: sc.pool_raw, n: max_sel as i32 });
                    s.launch(k.d_pool_norm, (g.div_ceil(8), 1), 256, &PoolNormArgs { x: sc.pool_raw, w: ix.comp_norm, y: sc.pool_norm, n: max_sel as i32 });
                    s.launch(k.d_rope, (g, 1), 32, &RopeArgs { x: sc.pool_norm, turns, pos: sc.pool_pos, p0: 0, p1: 0, p2: 0, n: max_sel as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope });
                }
                let max_pool = sc.ctx.div_ceil(KPOOL).max(1) + 1;
                if max_sel > 0 {
                    s.launch(k.d_indexer_score, ((max_sel as u32).div_ceil(8), n as u32), 256, &IdxScoreArgs { q: sc.idx_q, keys: sc.pool_norm, w: sc.idx_w, mask: sc.pool_mask, out: sc.scores, n: max_sel as i32, pos0: pos0 as i32, t: n as i32, stride: max_pool as i32 });
                }
                s.launch(k.d_indexer_topk, (1, n as u32), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail, out: sc.selected, n: max_sel as i32, pos0: pos0 as i32, t: n as i32, stride: max_pool as i32 });
                let total = (n * KEY_LEN) as u32;
                s.launch(k.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: sbase, pos0: pos0 as i32, n: n as i32, slots: 0 });
                if att.v_b.fmt == 0 {
                    s.launch(k.p_attn_sparse, (HEADS_SPARSE as u32, n as u32), 256, &PAttnSparseArgs { q: sc.qcur, cache: sbase, cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, t: n as i32 });
                } else {
                    s.launch(k.p_attn_sparse_any, (HEADS_SPARSE as u32, n as u32), 256, &PAttnSparseAnyArgs { q: sc.qcur, cache: sbase, cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, t: n as i32, vfmt: att.v_b.fmt });
                }
            }
            let vdim = heads * VAL_MLA;
            proj(&att.gate, sc.xn, sc.gate_logits, 0, H, vdim, n);
            let flat = vdim * n;
            s.launch(k.d_gate_mul, (flat.div_ceil(256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: flat as i32 });
            proj(&att.output, sc.attn_lat, sc.attn_out, 0, vdim, H, n);
            s.launch(k.p_sandwich, (n as u32, 1), 256, &PSandwichArgs { x: sc.attn_out, w: blk.attn.post_norm, st: sc.st, mix: sc.mix1, n: H as i32, t: n as i32 });
            let hf = &blk.hc_ffn;
            s.launch(k.d_ihc_pre, (n as u32, 1), 256, &IhcPreArgs { h: sc.st, f: hf.func, scale: hf.scale, base: hf.base, cur: sc.cur2, mix: sc.mix2, n: H as i32, t: n as i32 });
            s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.cur2, w: blk.ffn_norm, y: sc.xn, n: H as i32, rows: n as i32, eps: NORM_EPS as f32 });
            let ffn_src;
            match &blk.ffn {
                Ffn::Dense { gate, up, down } => {
                    glu(gate, up, sc.xn, sc.ffn_mid, H, DENSE_FFN, n);
                    proj(down, sc.ffn_mid, sc.ffn_out, 0, DENSE_FFN, H, n);
                    ffn_src = sc.ffn_out;
                }
                Ffn::Moe(moe) => {
                    s.launch(k.p_f32_rows, ((EXPERTS / 8) as u32, 1), 256, &PF32Args { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32, t: n as i32 });
                    proj(&moe.routed_down, sc.xn, sc.latf, 0, H, LATENT, n);
                    let mi = b - 1;
                    let kind = model::Model::kernel_kind(model.kinds[mi]);
                    let any = model::Model::is_any_kind(model.kinds[mi]);
                    if decode {
                        let seq = seq_of(self.step, mi);
                        let mail = self.mails as Ptr + (mi * VT * MAIL) as Ptr;
                        if let Some(h) = self.share {
                            s.launch(k.d_route_share, (n as u32, 1), 32, &RouteShareArgs { logits: sc.route_logits, bias: moe.bias, x: sc.latf, table: self.table + (mi * EXPERTS * 4) as Ptr, route: sc.route, mail, seq, batch: n as u32, cpu: h.cpu, gpu: h.gpu, begin: h.begin });
                        } else {
                            s.launch(k.d_route_shared, (n as u32, 1), 32, &RouteSharedArgs { logits: sc.route_logits, bias: moe.bias, x: sc.latf, table: self.table + (mi * EXPERTS * 4) as Ptr, route: sc.route, mail, seq, batch: n as u32 });
                        }
                        let ram = self.share.map_or(0, |h| h.ram);
                        glu(&moe.shared_gate, &moe.shared_up, sc.xn, sc.shared_mid, H, M, n);
                        proj(&moe.shared_down, sc.shared_mid, sc.shared_out, 0, M, H, n);
                        if any {
                            s.launch(k.d_experts_shared1_any, ((M / 32) as u32, (n * KX) as u32), 192, &ExpertsShared1Args { arena: self.arena, ram, route: sc.route, x: sc.latf, mid: sc.expert_mid, kind });
                            s.launch(k.d_experts_shared2_any, ((LATENT / 64) as u32, (n * KX) as u32), 192, &ExpertsShared2Args { arena: self.arena, ram, route: sc.route, mid: sc.expert_mid, y: sc.expert_out, kind });
                        } else {
                            s.launch(k.d_experts_shared1, ((M / 32) as u32, (n * KX) as u32), 192, &ExpertsShared1Args { arena: self.arena, ram, route: sc.route, x: sc.latf, mid: sc.expert_mid, kind });
                            s.launch(k.d_experts_shared2, ((LATENT / 64) as u32, (n * KX) as u32), 192, &ExpertsShared2Args { arena: self.arena, ram, route: sc.route, mid: sc.expert_mid, y: sc.expert_out, kind });
                        }
                        let cpu = self.replies as Ptr + (mi * VT * XO * 4) as Ptr;
                        let flag = self.reply_flags as Ptr + (mi * 64) as Ptr;
                        s.launch(k.d_merge_shared, (LATENT.div_ceil(256) as u32, n as u32), 256, &MergeSharedArgs { route: sc.route, gpu: sc.expert_out, cpu, flag, y: sc.lat_out, seq, batch: n as u32 });
                    } else {
                        s.launch(k.p_route_shared, (n as u32, 1), 32, &PRouteSArgs { logits: sc.route_logits, bias: moe.bias, ids: self.h_route as Ptr, wts: self.h_wts as Ptr });
                        self.lat_to_ram(n);
                        let seq = self.signal();
                        self.flush();
                        glu(&moe.shared_gate, &moe.shared_up, sc.xn, sc.shared_mid, H, M, n);
                        proj(&moe.shared_down, sc.shared_mid, sc.shared_out, 0, M, H, n);
                        let cpu = self.experts(mi, n, seq);
                        s.launch(k.p_merge_shared, (LATENT.div_ceil(256) as u32, n as u32), 256, &PMergeSArgs { wts: self.h_wts as Ptr, on: self.h_on as Ptr, part: sc.part, cpu: if cpu { self.h_cpu as Ptr } else { 0 }, y: sc.lat_out });
                    }
                    proj(&moe.routed_up, sc.lat_out, sc.routed_full, 0, LATENT, H, n);
                    let flat = H * n;
                    s.launch(k.d_add, (flat.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.routed_full, b: sc.shared_out, n: flat as i32 });
                    ffn_src = sc.routed_full;
                }
            }
            s.launch(k.p_sandwich, (n as u32, 1), 256, &PSandwichArgs { x: ffn_src, w: blk.post_ffw_norm, st: sc.st, mix: sc.mix2, n: H as i32, t: n as i32 });
        }
        if decode {
            let hm = &model.head_hc;
            s.launch(k.d_ihc_head, (n as u32, 1), 256, &IhcHeadArgs { h: sc.st, f: hm.func, scale: hm.scale, base: hm.base, y: sc.cur_h, n: H as i32, t: n as i32 });
            s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.cur_h, w: model.output_norm, y: sc.xa, n: H as i32, rows: n as i32, eps: NORM_EPS as f32 });
        }
        self.append_positions(&posv, new_pos);
    }
    fn graph(&mut self, _ids: Ptr, pos: usize, n: usize, _rows: Option<&Rows>) {
        let toks = self.near.now.borrow().clone();
        assert!(toks.len() >= n, "Hy4 decode pass has no host token ids");
        self.eval_batch(&toks[..n], pos, true);
    }
    fn chunk(&mut self, ids: &[u32]) {
        let pos = self.tokens.len();
        self.eval_batch(ids, pos, false);
    }
}

#[cfg(test)]
mod graph_tests {
    use super::*;
    #[test] fn layouts_do_not_overlap() {
        let c = CacheLayout::new(0x1000, 0x2000, 0x3000, 16);
        assert_eq!(c.swa_base(0), None);
        assert_eq!(c.sparse_slot(0, 0), Some(0x2000));
        assert_eq!(c.sparse_slot(0, 1), Some(0x2000 + KV_BYTES as Ptr));
        assert_eq!(c.indexer_slot(0, 1), Some(0x3000 + IDX_BYTES as Ptr));
        let first_swa = (0..BLOCKS).find_map(|b| c.swa_base(b).map(|p| (b, p))).unwrap();
        assert!(first_swa.0 > 0);
        assert_eq!(first_swa.1, 0x1000);
        assert_eq!(SWA_LAYERS, 30);
        assert_eq!(SPARSE_LAYERS, 12);
        let last = (0..BLOCKS).filter_map(swa_index).max().unwrap();
        assert_eq!(last, 29);
        assert_eq!(swa_visible(0), (0, 1));
        assert_eq!(swa_visible(512), (1, 512));
        assert_eq!(swa_slot(SWA_RING), 0);
        let turns = rope_turns(10_000.0);
        assert_eq!(turns.len(), 32);
    }
    #[test] fn picture_positions_follow_mrope_grid() {
        assert_eq!(picture_position(100, 2, 2, 0), [100, 100, 100]);
        assert_eq!(picture_position(100, 2, 2, 1), [100, 100, 101]);
        assert_eq!(picture_position(100, 2, 2, 2), [100, 100, 102]);
        assert_eq!(picture_position(100, 2, 2, 3), [100, 101, 100]);
        assert_eq!(picture_advance(2, 2), 3);
    }
    #[test] fn sixteen_k_context_fits_the_budget() {
        let reserve = 4 << 30;
        let free = reserve + (1 << 30) + (CACHE_PER_TOKEN + 512) * 16384;
        assert_eq!(context_limit(free, reserve, 1 << 20), 16384);
        assert!(context_limit(free / 2, reserve, 1 << 20) < 16384);
        assert!(context_limit(free, reserve, 8192) <= 8192);
    }
}
