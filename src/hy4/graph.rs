// Hy4.1 flash: the Engram row look-ahead. Four modules, sixteen columns of 96 F8 bytes each: 6,144 bytes per token.
// The rows stay on the SSD; the engine asks for a token's rows as early as its history is known.
#![allow(dead_code)]
use super::model::{BLOCKS, ENGRAM_COLS, ENGRAM_MODULES, ENGRAM_NGRAM, ENGRAM_ROW, INDEXER_KEY, INDEXER_LAYERS, KEY_LEN, ROT, SWA};
use super::table::Table;
use crate::hip::{self, Ptr};
use crate::rows::{Batch, Rows};
use std::cell::Cell;
use std::sync::Arc;

pub const NEAR_BYTES: usize = ENGRAM_MODULES * ENGRAM_COLS * ENGRAM_ROW;
pub const ROWS_PER_TOKEN: usize = ENGRAM_MODULES * ENGRAM_COLS;
pub const LOOKAHEAD: usize = 32; // passes that may be queued at once, as DeepSeek's table ring
/// Decode verification pass width and the kernel argument arrays' token limit.
pub const VT: usize = 16;
/// Prompt tokens processed in one chunked pass, so each expert weight is read for many tokens.
pub const PVT: usize = 128;
pub type NearWords = [Option<u32>; ENGRAM_NGRAM];

/// The 64 row ids of one token in fetch order: module by module, sixteen columns each; and the fifteen-column mask of the layer.
pub fn row_ids(table: &Table, near: NearWords) -> ([u32; ROWS_PER_TOKEN], [f32; ENGRAM_COLS]) {
    let (ids, valid) = table.all(near);
    let mut flat = [0u32; ROWS_PER_TOKEN];
    for m in 0..ENGRAM_MODULES { flat[m * ENGRAM_COLS..(m + 1) * ENGRAM_COLS].copy_from_slice(&ids[m]); }
    (flat, valid)
}

/// All row ids of a prompt chunk, token after token, and each token's validity mask.
pub fn many_ids(table: &Table, nears: &[NearWords]) -> (Vec<u32>, Vec<[f32; ENGRAM_COLS]>) {
    let mut ids = Vec::with_capacity(nears.len() * ROWS_PER_TOKEN);
    let mut valids = Vec::with_capacity(nears.len());
    for &w in nears {
        let (a, v) = row_ids(table, w);
        ids.extend_from_slice(&a);
        valids.push(v);
    }
    (ids, valids)
}

/// Page-locked ring of look-ahead slots. Each slot holds one token's 6,144 bytes; a batch must be waited for before its slot is
/// handed out again. `chunk` bytes of a prompt chunk are laid out the same way, token after token.
pub struct Near {
    ring: *mut u8,
    slots: usize,
    at: Cell<usize>,
}
unsafe impl Send for Near {}
unsafe impl Sync for Near {}

impl Near {
    pub fn new(slots: usize) -> Near {
        assert!(slots > 0, "the Engram ring needs at least one slot");
        let ring = hip::host_alloc(slots.checked_mul(NEAR_BYTES).expect("the Engram ring is too large"), true);
        Near { ring, slots, at: Cell::new(0) }
    }
    pub fn slots(&self) -> usize { self.slots }
    /// The next ring slot for one token's rows. Keep it alive until its batch is done.
    pub fn slot(&self) -> *mut u8 {
        let i = self.at.get();
        self.at.set((i + 1) % self.slots);
        unsafe { self.ring.add(i * NEAR_BYTES) }
    }
    pub fn bytes(&self) -> *mut u8 { self.ring }
    /// Starts fetching one token's 64 rows into the next ring slot.
    pub fn fetch(&self, rows: &Rows, table: &Table, near: NearWords) -> (Arc<Batch>, [f32; ENGRAM_COLS], *mut u8) {
        let p = self.slot();
        let (ids, valid) = row_ids(table, near);
        (rows.fetch(&ids, Some(p)), valid, p)
    }
    /// Starts fetching one token's rows to `to` (which holds 6,144 bytes).
    pub fn fetch_into(&self, rows: &Rows, table: &Table, near: NearWords, to: *mut u8) -> (Arc<Batch>, [f32; ENGRAM_COLS]) {
        let (ids, valid) = row_ids(table, near);
        (rows.fetch(&ids, Some(to)), valid)
    }
    /// Starts fetching all tokens of a prompt chunk into `to` (`tokens * 6,144` bytes), in one batched request.
    pub fn fetch_many(&self, rows: &Rows, table: &Table, nears: &[NearWords], to: *mut u8) -> (Arc<Batch>, Vec<[f32; ENGRAM_COLS]>) {
        let (ids, valids) = many_ids(table, nears);
        (rows.fetch(&ids, Some(to)), valids)
    }
}

impl Drop for Near {
    fn drop(&mut self) { hip::host_free(self.ring); }
}

/// Page-locked memory for a prompt chunk: `tokens * 6,144` bytes, token after token.
pub fn chunk(tokens: usize) -> *mut u8 {
    hip::host_alloc(tokens.checked_mul(NEAR_BYTES).expect("the Engram chunk is too large"), true)
}
pub fn chunk_free(p: *mut u8) { hip::host_free(p); }

// ---------------------------------------------------------------- latent KV, SWA rings and indexer caches
/// Latent MLA key/value row: 512 kv_cmpr plus 64 roped k_pe, f16 (1152 bytes). A row's first 512 values are its value.
pub const KV_F16: usize = KEY_LEN;
pub const KV_BYTES: usize = KEY_LEN * 2;
pub const SWA_RING: usize = 16384; // holds up to two maximum-width Hy4 pictures inside one 512-position window
pub const SWA_LAYERS: usize = BLOCKS - INDEXER_LAYERS.len();
pub const SPARSE_LAYERS: usize = INDEXER_LAYERS.len();
/// Indexer cache row: 128 value f16 and 128 gate f16, 512 bytes per token per sparse layer.
pub const IDX_F16: usize = 2 * INDEXER_KEY;
pub const IDX_BYTES: usize = IDX_F16 * 2;
pub const IDX_VALUE_OFF: usize = 0;
pub const IDX_GATE_OFF: usize = INDEXER_KEY;
pub const SWA_BYTES: usize = SWA_LAYERS * SWA_RING * KV_BYTES;
pub const ROPE_TURNS: usize = ROT / 2;

/// The SWA layer's index in the 512-slot ring array (in block order), or None for a sparse block.
pub fn swa_index(il: usize) -> Option<usize> {
    if il >= BLOCKS || INDEXER_LAYERS.contains(&il) { return None; }
    Some((0..il).filter(|&b| !INDEXER_LAYERS.contains(&b)).count())
}
/// The sparse layer's index in the latent KV and indexer cache arrays, or None for a SWA block.
pub fn sparse_index(il: usize) -> Option<usize> { INDEXER_LAYERS.iter().position(|&b| b == il) }

/// The visible part of the text SWA window at `pos`: (first position, count). Pictures use temporal positions instead.
pub fn swa_visible(pos: usize) -> (usize, usize) {
    let n = (pos + 1).min(SWA);
    (pos + 1 - n, n)
}
pub fn swa_slot(pos: usize) -> usize { pos % SWA_RING }

/// M-RoPE [t, y, x] of token `i` in an `ow` x `oh` picture cell grid at temporal `base`; the newline column is ow.
pub fn picture_position(base: i32, ow: usize, oh: usize, i: usize) -> [i32; 3] {
    assert!(i < (ow + 1) * oh);
    let nx = ow + 1;
    [base, base + (i / nx) as i32, base + (i % nx) as i32]
}
/// Temporal advance after a picture grid: max(ow + 1, oh).
pub fn picture_advance(ow: usize, oh: usize) -> i32 { (ow + 1).max(oh) as i32 }

pub fn sparse_bytes(ctx: usize) -> usize { SPARSE_LAYERS * ctx * KV_BYTES }
pub fn indexer_bytes(ctx: usize) -> usize { SPARSE_LAYERS * ctx * IDX_BYTES }
/// Longest context whose fixed SWA ring, latent KV, indexer caches and pool buffers fit in the free VRAM beside the reserve.
pub fn context_limit(free: usize, reserve: usize, model_ctx: usize) -> usize {
    let per_token = SPARSE_LAYERS * (KV_BYTES + IDX_BYTES) + 300;
    let avail = free.saturating_sub(reserve).saturating_sub(SWA_BYTES + (32 << 20));
    (avail / per_token).max(1).min(model_ctx)
}

/// RoPE turns (cycles per position) for the 32 pairs of a 64-wide rope: `base^(-2i/64) / (2 pi)`. Kernels take these as f64.
pub fn rope_turns(base: f64) -> Vec<f64> { (0..ROPE_TURNS).map(|i| base.powf(-2.0 * i as f64 / ROT as f64) / (2.0 * std::f64::consts::PI)).collect() }

/// Device pointers of the three cache regions and their per-layer/per-position offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLayout { pub swa: Ptr, pub sparse: Ptr, pub indexer: Ptr, pub ctx: usize }
impl CacheLayout {
    pub fn new(swa: Ptr, sparse: Ptr, indexer: Ptr, ctx: usize) -> CacheLayout { CacheLayout { swa, sparse, indexer, ctx } }
    pub fn swa_base(&self, il: usize) -> Option<Ptr> { swa_index(il).map(|i| self.swa + (i * SWA_RING * KV_BYTES) as Ptr) }
    pub fn swa_slot(&self, il: usize, pos: usize) -> Option<Ptr> { self.swa_base(il).map(|b| b + (swa_slot(pos) * KV_BYTES) as Ptr) }
    pub fn sparse_slot(&self, il: usize, pos: usize) -> Option<Ptr> {
        sparse_index(il).map(|i| { assert!(pos < self.ctx, "sparse KV position {pos} is outside the {}-token cache", self.ctx); self.sparse + ((i * self.ctx + pos) * KV_BYTES) as Ptr })
    }
    pub fn indexer_slot(&self, il: usize, pos: usize) -> Option<Ptr> {
        sparse_index(il).map(|i| { assert!(pos < self.ctx, "indexer position {pos} is outside the {}-token cache", self.ctx); self.indexer + ((i * self.ctx + pos) * IDX_BYTES) as Ptr })
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(swa_visible(510), (0, 511));
        assert_eq!(swa_visible(511), (0, 512));
        assert_eq!(swa_visible(512), (1, 512));
        assert_eq!(swa_slot(511), 511);
        assert_eq!(swa_slot(512), 512);
        assert_eq!(swa_slot(SWA_RING), 0);
        let turns = rope_turns(10_000.0);
        assert_eq!(turns.len(), 32);
        assert!((turns[0] - 1.0 / (2.0 * std::f64::consts::PI)).abs() < 1e-15);
    }
    #[test] fn picture_positions_follow_mrope_grid() {
        // Picture tokens share the temporal base; y is the row and x the column including the trailing newline.
        assert_eq!(picture_position(100, 2, 2, 0), [100, 100, 100]);
        assert_eq!(picture_position(100, 2, 2, 1), [100, 100, 101]);
        assert_eq!(picture_position(100, 2, 2, 2), [100, 100, 102]);
        assert_eq!(picture_position(100, 2, 2, 3), [100, 101, 100]);
        assert_eq!(picture_position(100, 2, 2, 5), [100, 101, 102]);
        assert_eq!(picture_advance(2, 2), 3);
        assert_eq!(picture_advance(1, 5), 5);
    }
    #[test] fn sixteen_k_context_fits_the_budget() {
        let reserve = 4 << 30;
        let per_token = SPARSE_LAYERS * (KV_BYTES + IDX_BYTES) + 300;
        let free = reserve + SWA_BYTES + (32 << 20) + per_token * 16384;
        assert_eq!(context_limit(free, reserve, 1 << 20), 16384);
        assert!(context_limit(free - per_token * 16384 / 2, reserve, 1 << 20) < 16384);
        assert!(context_limit(free, reserve, 8192) <= 8192);
    }
}
