// Hy4.1 flash: the Engram row look-ahead. Four modules, sixteen columns of 96 F8 bytes each: 6,144 bytes per token.
// The rows stay on the SSD; the engine asks for a token's rows as early as its history is known.
#![allow(dead_code)]
use super::model::{ENGRAM_COLS, ENGRAM_MODULES, ENGRAM_NGRAM, ENGRAM_ROW};
use super::table::Table;
use crate::hip;
use crate::rows::{Batch, Rows};
use std::cell::Cell;
use std::sync::Arc;

pub const NEAR_BYTES: usize = ENGRAM_MODULES * ENGRAM_COLS * ENGRAM_ROW;
pub const ROWS_PER_TOKEN: usize = ENGRAM_MODULES * ENGRAM_COLS;
pub const LOOKAHEAD: usize = 32; // passes that may be queued at once, as DeepSeek's table ring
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
