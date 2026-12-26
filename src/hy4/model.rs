// Hy4.1 flash (hy_v4_flash): geometry, metadata checks and, in later phases, the loader.
#![allow(dead_code)]
use crate::gguf::{Gguf, Value};

/// Trunk blocks 0..41; block 42 is the nextn block.
pub const BLOCKS: usize = 42;
pub const ALL_BLOCKS: usize = 43;
pub const NEXTN: usize = 42;
pub const H: usize = 3072;
pub const VOCAB: usize = 120832;
pub const DENSE_FFN: usize = 13824;
pub const EXPERTS: usize = 512;
pub const KX: usize = 16;
pub const M: usize = 1536;
pub const LATENT: usize = 1536;
pub const SHARED: usize = 1;
pub const QR: usize = 1024;
pub const KVR: usize = 512;
pub const ROT: usize = 64;
pub const KEY_MLA: usize = 256;
pub const NOPE: usize = KEY_MLA - ROT;
pub const KEY_LEN: usize = KVR + ROT;
pub const VAL_MLA: usize = 256;
pub const HEADS_SPARSE: usize = 32;
pub const HEADS_SWA: usize = 64;
pub const SWA: usize = 512;
pub const ROPE_BASE: f64 = 10_000_000.0;
pub const ROPE_BASE_SWA: f64 = 10_000.0;
pub const NORM_EPS: f64 = 1e-5;
pub const INDEXER_HEADS: usize = 16;
pub const INDEXER_KEY: usize = 128;
pub const KPOOL: usize = 4;
pub const TOP_K: usize = 2048;
pub const HC: usize = 4;
pub const HC_MIX: usize = 2 * HC;
pub const HC_EPS: f64 = 1e-6;
pub const HC_MAG: f64 = 2.0;
pub const ENGRAM_LAYERS: [usize; 4] = [1, 11, 21, 31];
pub const ENGRAM_MODULES: usize = 4;
pub const ENGRAM_NGRAM: usize = 3;
pub const ENGRAM_HEADS: usize = 8;
pub const ENGRAM_COLS: usize = 16;
pub const ENGRAM_ROW: usize = 96;
pub const ENGRAM_ROWS: usize = 660_006_416;
pub const ENGRAM_PAD_ID: usize = 120002;
pub const ENGRAM_EPS: f64 = 1.1920929e-7;
pub const CLAMP: f64 = 10.0;
pub const EXPERT_SCALE: f64 = 3.998;
pub const NORM_CLAMP: f64 = 6.103515625e-5;
/// The sparse trunk blocks that own an indexer; block 42 (nextn) is sparse too but outside the trunk arrays.
pub const INDEXER_LAYERS: [usize; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
/// Sparse blocks including the nextn block.
pub const SPARSE_LAYERS: [usize; 13] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, NEXTN];

pub fn is_sparse(il: usize) -> bool { SPARSE_LAYERS.contains(&il) }
pub fn is_swa(il: usize) -> bool { il < ALL_BLOCKS && !is_sparse(il) }
pub fn head_count(il: usize) -> usize { if is_sparse(il) { HEADS_SPARSE } else { HEADS_SWA } }
pub fn has_indexer(il: usize) -> bool { INDEXER_LAYERS.contains(&il) }
pub fn engram_index(il: usize) -> Option<usize> { ENGRAM_LAYERS.iter().position(|&x| x == il) }

fn key(k: &str) -> String { format!("hy_v4_flash.{k}") }
fn int(g: &Gguf, k: &str) -> Option<i64> { g.int(&key(k)) }
fn float(g: &Gguf, k: &str) -> Option<f64> { match g.meta.get(&key(k)) { Some(Value::Float(x)) => Some(*x), _ => None } }
fn flag(g: &Gguf, k: &str) -> Option<bool> {
    match g.meta.get(&key(k)) {
        Some(Value::Int(x)) => Some(*x != 0),
        Some(Value::Float(x)) => Some(*x != 0.0),
        _ => None,
    }
}
fn ints<'a>(g: &'a Gguf, k: &str) -> Option<&'a [i64]> { match g.meta.get(&key(k)) { Some(Value::Ints(v)) => Some(v), _ => None } }
fn floats<'a>(g: &'a Gguf, k: &str) -> Option<&'a [f64]> { match g.meta.get(&key(k)) { Some(Value::Floats(v)) => Some(v), _ => None } }
fn bools(g: &Gguf, k: &str) -> Option<Vec<bool>> {
    match g.meta.get(&key(k)) {
        Some(Value::Ints(v)) => Some(v.iter().map(|&x| x != 0).collect()),
        Some(Value::Floats(v)) => Some(v.iter().map(|&x| x != 0.0).collect()),
        _ => None,
    }
}

impl Model {
    /// Whether this file is a Hy4.1 flash model whose geometry this engine knows; says what is wrong with it.
    pub fn check(g: &Gguf) -> Result<(), String> {
        match g.meta.get("general.architecture") { Some(Value::Str(s)) if s == b"hy_v4_flash" => {} a => return Err(format!("this file is not a Hy4.1 flash model but {a:?}")) }
        let want_int = |k: &str, want: i64| -> Result<(), String> {
            if int(g, k) != Some(want) { Err(format!("hy_v4_flash.{k} is not {want}: only Hy4.1 flash is supported")) } else { Ok(()) }
        };
        for (k, want) in [
            ("block_count", ALL_BLOCKS as i64), ("embedding_length", H as i64), ("vocab_size", VOCAB as i64),
            ("context_length", 1_048_576), ("leading_dense_block_count", 1), ("nextn_predict_layers", 1),
            ("feed_forward_length", DENSE_FFN as i64), ("expert_count", EXPERTS as i64), ("expert_used_count", KX as i64),
            ("expert_feed_forward_length", M as i64), ("expert_latent_length", LATENT as i64), ("expert_shared_count", SHARED as i64),
            ("expert_gating_func", 2), ("attention.head_count_kv", 1), ("attention.key_length", KEY_LEN as i64),
            ("attention.key_length_mla", KEY_MLA as i64), ("attention.value_length", 512), ("attention.value_length_mla", VAL_MLA as i64),
            ("attention.q_lora_rank", QR as i64), ("attention.kv_lora_rank", KVR as i64), ("attention.sliding_window", SWA as i64),
            ("attention.indexer.head_count", INDEXER_HEADS as i64), ("attention.indexer.key_length", INDEXER_KEY as i64),
            ("attention.indexer.kpool", KPOOL as i64), ("attention.indexer.top_k", TOP_K as i64),
            ("rope.dimension_count", ROT as i64), ("hyper_connection.count", HC as i64),
            ("embedding_length_per_layer_input", ENGRAM_ROW as i64), ("ple.ngram_size", ENGRAM_NGRAM as i64),
            ("ple.heads_per_ngram", ENGRAM_HEADS as i64),
        ] { want_int(k, want)?; }
        let near = |k: &str, want: f64, tol: f64| -> Result<(), String> {
            match float(g, k) { Some(x) if (x - want).abs() <= tol => Ok(()), _ => Err(format!("hy_v4_flash.{k} is not {want}: only Hy4.1 flash is supported")) }
        };
        near("attention.layer_norm_rms_epsilon", NORM_EPS, 1e-9)?;
        near("rope.freq_base", ROPE_BASE, 1e-3)?;
        near("rope.freq_base_swa", ROPE_BASE_SWA, 1e-3)?;
        near("hyper_connection.epsilon", HC_EPS, 1e-9)?;
        near("hyper_connection.magnitude", HC_MAG, 1e-9)?;
        near("expert_weights_scale", EXPERT_SCALE, 1e-5)?;
        let want_flag = |k: &str, want: bool| -> Result<(), String> {
            if flag(g, k) != Some(want) { Err(format!("hy_v4_flash.{k} is not {want}: only Hy4.1 flash is supported")) } else { Ok(()) }
        };
        want_flag("expert_weights_norm", true)?;
        want_flag("attention.indexer.kpool_select_tail", true)?;

        let heads = ints(g, "attention.head_count").ok_or("hy_v4_flash.attention.head_count is missing")?;
        let want_heads: Vec<i64> = (0..ALL_BLOCKS).map(|il| head_count(il) as i64).collect();
        if heads != want_heads.as_slice() { return Err(format!("hy_v4_flash.attention.head_count is not {want_heads:?}: only Hy4.1 flash is supported")); }
        let swa = bools(g, "attention.sliding_window_pattern").ok_or("hy_v4_flash.attention.sliding_window_pattern is missing")?;
        let want_swa: Vec<bool> = (0..ALL_BLOCKS).map(is_swa).collect();
        if swa != want_swa { return Err("hy_v4_flash.attention.sliding_window_pattern is not the Hy4.1 flash pattern".into()); }
        let idx = bools(g, "attention.indexer.types").ok_or("hy_v4_flash.attention.indexer.types is missing")?;
        let want_idx: Vec<bool> = (0..BLOCKS).map(has_indexer).collect();
        if idx != want_idx { return Err("hy_v4_flash.attention.indexer.types is not the Hy4.1 flash pattern".into()); }
        let clamp = floats(g, "swiglu_clamp_exp").ok_or("hy_v4_flash.swiglu_clamp_exp is missing")?;
        if clamp.len() != ALL_BLOCKS || clamp.iter().any(|&x| (x - CLAMP).abs() > 1e-6) { return Err("hy_v4_flash.swiglu_clamp_exp is not 10.0 for every block".into()); }

        let layers = ints(g, "ple.layers").ok_or("hy_v4_flash.ple.layers is missing")?;
        let want_layers: Vec<i64> = ENGRAM_LAYERS.iter().map(|&x| x as i64).collect();
        if layers != want_layers.as_slice() { return Err("hy_v4_flash.ple.layers is not [1, 11, 21, 31]".into()); }
        let mult = ints(g, "ple.layer_multipliers").ok_or("hy_v4_flash.ple.layer_multipliers is missing")?;
        if mult.len() != ENGRAM_MODULES * ENGRAM_NGRAM || mult.iter().any(|&x| x < 0) { return Err("hy_v4_flash.ple.layer_multipliers must hold 4 modules x 3 multipliers".into()); }
        let sizes = ints(g, "ple.head_vocab_sizes").ok_or("hy_v4_flash.ple.head_vocab_sizes is missing")?;
        let from = ints(g, "ple.head_offsets").ok_or("hy_v4_flash.ple.head_offsets is missing")?;
        if sizes.len() != ENGRAM_MODULES * ENGRAM_COLS || from.len() != sizes.len() { return Err("hy_v4_flash engram head arrays must hold 4 modules x 16 heads".into()); }
        for i in 0..sizes.len() {
            let (s, o) = (sizes[i], from[i]);
            if s < 2 || o < 0 || o > i32::MAX as i64 || s > i32::MAX as i64 - o { return Err(format!("hy_v4_flash engram head {i}: bucket range out of range")); }
        }
        let map = ints(g, "engram.token_map").ok_or("hy_v4_flash.engram.token_map is missing")?;
        if map.len() != VOCAB || map.iter().any(|&w| w < 0 || w > u32::MAX as i64) { return Err(format!("hy_v4_flash.engram.token_map must hold {VOCAB} word ids")); }
        let pad = int(g, "engram.pad_token_id").ok_or("hy_v4_flash.engram.pad_token_id is missing")?;
        if pad < 0 || pad as usize >= map.len() { return Err("hy_v4_flash.engram.pad_token_id is outside the token map".into()); }
        Ok(())
    }
}

pub struct Model;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;

    fn valid() -> Gguf {
        let mut g = Gguf::listed(vec![]);
        let m = &mut g.meta;
        m.insert("general.architecture".into(), Value::Str(b"hy_v4_flash".to_vec()));
        for (k, v) in [
            ("block_count", ALL_BLOCKS as i64), ("embedding_length", H as i64), ("vocab_size", VOCAB as i64),
            ("context_length", 1_048_576), ("leading_dense_block_count", 1), ("nextn_predict_layers", 1),
            ("feed_forward_length", DENSE_FFN as i64), ("expert_count", EXPERTS as i64), ("expert_used_count", KX as i64),
            ("expert_feed_forward_length", M as i64), ("expert_latent_length", LATENT as i64), ("expert_shared_count", SHARED as i64),
            ("expert_gating_func", 2), ("attention.head_count_kv", 1), ("attention.key_length", KEY_LEN as i64),
            ("attention.key_length_mla", KEY_MLA as i64), ("attention.value_length", 512), ("attention.value_length_mla", VAL_MLA as i64),
            ("attention.q_lora_rank", QR as i64), ("attention.kv_lora_rank", KVR as i64), ("attention.sliding_window", SWA as i64),
            ("attention.indexer.head_count", INDEXER_HEADS as i64), ("attention.indexer.key_length", INDEXER_KEY as i64),
            ("attention.indexer.kpool", KPOOL as i64), ("attention.indexer.top_k", TOP_K as i64),
            ("rope.dimension_count", ROT as i64), ("hyper_connection.count", HC as i64),
            ("embedding_length_per_layer_input", ENGRAM_ROW as i64), ("ple.ngram_size", ENGRAM_NGRAM as i64),
            ("ple.heads_per_ngram", ENGRAM_HEADS as i64), ("engram.pad_token_id", ENGRAM_PAD_ID as i64),
        ] { m.insert(key(k), Value::Int(v)); }
        for (k, v) in [
            ("attention.layer_norm_rms_epsilon", NORM_EPS), ("rope.freq_base", ROPE_BASE), ("rope.freq_base_swa", ROPE_BASE_SWA),
            ("hyper_connection.epsilon", HC_EPS), ("hyper_connection.magnitude", HC_MAG), ("expert_weights_scale", EXPERT_SCALE),
        ] { m.insert(key(k), Value::Float(v)); }
        m.insert(key("expert_weights_norm"), Value::Int(1));
        m.insert(key("attention.indexer.kpool_select_tail"), Value::Int(1));
        m.insert(key("attention.head_count"), Value::Ints((0..ALL_BLOCKS).map(|il| head_count(il) as i64).collect()));
        m.insert(key("attention.sliding_window_pattern"), Value::Ints((0..ALL_BLOCKS).map(|il| is_swa(il) as i64).collect()));
        m.insert(key("attention.indexer.types"), Value::Ints((0..BLOCKS).map(|il| has_indexer(il) as i64).collect()));
        m.insert(key("swiglu_clamp_exp"), Value::Floats(vec![CLAMP; ALL_BLOCKS]));
        m.insert(key("ple.layers"), Value::Ints(ENGRAM_LAYERS.iter().map(|&x| x as i64).collect()));
        m.insert(key("ple.layer_multipliers"), Value::Ints(vec![1; ENGRAM_MODULES * ENGRAM_NGRAM]));
        let sizes: Vec<i64> = (0..ENGRAM_MODULES * ENGRAM_COLS).map(|i| 100 + i as i64).collect();
        let from: Vec<i64> = sizes.iter().scan(0i64, |at, &s| { let o = *at; *at += s; Some(o) }).collect();
        m.insert(key("ple.head_vocab_sizes"), Value::Ints(sizes));
        m.insert(key("ple.head_offsets"), Value::Ints(from));
        m.insert(key("engram.token_map"), Value::Ints((0..VOCAB as i64).collect()));
        g
    }

    #[test] fn accepts_the_geometry() {
        assert!(Model::check(&valid()).is_ok());
    }
    #[test] fn rejects_a_wrong_architecture_or_geometry() {
        let mut g = valid();
        g.meta.insert("general.architecture".into(), Value::Str(b"qwen4exp".to_vec()));
        assert!(Model::check(&g).is_err());
        for (k, v) in [("hy_v4_flash.block_count", 42i64), ("hy_v4_flash.embedding_length", 2048), ("hy_v4_flash.expert_used_count", 8)] {
            let mut g = valid();
            g.meta.insert(k.into(), Value::Int(v));
            assert!(Model::check(&g).is_err(), "{k}");
        }
        let mut g = valid();
        g.meta.insert(key("expert_weights_norm"), Value::Int(0));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("attention.indexer.kpool_select_tail"), Value::Int(0));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("expert_weights_scale"), Value::Float(1.0));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("attention.layer_norm_rms_epsilon"), Value::Float(1e-6));
        assert!(Model::check(&g).is_err());
    }
    #[test] fn rejects_wrong_per_layer_arrays() {
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("attention.head_count")) { v[2] = 32; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("attention.sliding_window_pattern")) { v[2] = 0; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("attention.indexer.types")) { v[0] = 0; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Floats(v)) = g.meta.get_mut(&key("swiglu_clamp_exp")) { v[0] = 9.0; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("attention.head_count")) { v.pop(); }
        assert!(Model::check(&g).is_err());
    }
    #[test] fn rejects_wrong_engram_metadata() {
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("ple.layers")) { v[0] = 2; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("ple.layer_multipliers")) { v.pop(); }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("ple.head_vocab_sizes")) { v[0] = 1; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("ple.head_offsets")) { v[0] = i32::MAX as i64; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("engram.pad_token_id"), Value::Int(VOCAB as i64));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(Value::Ints(v)) = g.meta.get_mut(&key("engram.token_map")) { v.pop(); }
        assert!(Model::check(&g).is_err());
    }
}
