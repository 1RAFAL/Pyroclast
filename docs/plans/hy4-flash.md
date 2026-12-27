# Plan: Hy4.1 flash (hy_v4_flash) text backbone

Status: In progress (Phases 1-9 done; Phase 10 partially done; speed optimization in progress before continuing Phase 10)
Scope: new `src/hy4/` module and `kernels/hy4.cpp`; wiring in `build.rs`, `src/hip.rs`, `src/main.rs`, `src/server.rs`, `src/tok.rs`, `src/prompt.rs`, `src/picture.rs`, `src/qwen4/kq.rs`, `src/qwen4/maths.rs`, `src/qwen4/experts.rs`, `src/qwen4/avx2.rs`, `src/qwen4/avx512.rs`, `tools/start.py`, `tools/server_test.py`, `pyroclast.ps1` and docs; user-visible: `--model hy4` runs Hy4.1 flash Q4_K_M text chat, pictures after Phase 8; no behavior change to NemoChonk, Qwen4, Qwen3.8-Flash-Next, Muse Glimmer or DeepSeek. Note: `tools/monitor.py` was removed from the repository by the browser-page replacement commit e68dd17, so there is no monitor.py file to update.

Legend: `[ ]` = not started, `[~]` = in progress, `[x]` = done. A row is `[x]` only after its tests pass and the phase gate is green.

## Context

Pyroclast has no engine for the `hy_v4_flash` architecture: loaders gate on the architecture string (see `src/deepseek/model.rs:342`), the tokenizer has four families (`src/tok.rs:28`), `prompt::build` dispatches on family (`src/prompt.rs:107`), and the HTTP server has four family entries (`src/server.rs:25`).

Measured files in `G:/Models/Hy4.1-flash/`:

- `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf`: 104,986,517,536 bytes (97.77 GiB), 1,415 tensors, 76 metadata keys; trunk blocks 0..41 plus nextn block 42. Trunk weights excluding block 42 are about 90.8 GiB.
- `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf`: 63,360,616,128 bytes (59.01 GiB); one tensor `per_layer_token_embd.weight` (type 43, F8 E4M3) of dims `[96, 660006416]`. All four Engram modules share this table.
- `mmproj-Hy4.1-flash-BF16.gguf`: 1,044,397,760 bytes, 441 tensors (279 F32, 162 BF16), 29 metadata keys, `clip.projector_type = hy_v4_flash`, ViT 27 layers, 1152 hidden, 4304 FFN, 16 heads, patch 16, spatial merge 2, learned 128 x 128 positions, GELU, LayerNorm with bias, attention biases, projector `mm.pre_norm` plus two matrices with biases plus `v.image_newline`.

The analysis outputs that verify these numbers are in `G:/Models/Hy4.1-flash/analysis/`: `hy4_shard1.txt`, `hy4_shard2.txt`, `hy4_mmproj.txt`, `hy4_tokens.txt`, `hy4_sizes.txt`, `hy4_gguf_template.jinja`, and the scripts `gguf_inspect.py`, `gguf_tokens.py`, `hy4_sizes.py`.

Geometry and tensors, read from the `hy_v4_flash.*` meta keys and the tensor table:

- Blocks: 43 total; block 0 dense FFN 13,824; blocks 1..41 MoE; block 42 nextn (MoE, sparse attention and indexer; 36 tensors, 21 BF16 and 15 F32, about 7.49 GB, including `nextn.enorm`, `nextn.hnorm`, `nextn.eh_proj` and `nextn.shared_head_norm`). Hidden 3,072, vocab 120,832, context length 1,048,576.
- MoE: 512 experts, top-16, latent 1,536 with Q8_0 `ffn_routed_down` and `ffn_routed_up`, one shared expert, sigmoid router with `exp_probs_b.bias`, weight norm, scale 3.998, routed SwiGLU clamp 10. Trunk routed experts: gate and up Q4_K in 41 layers each, down Q4_K in 22 layers and Q6_K in 19 layers. Shared experts and dense layer 0 are Q8_0 and unclamped.
- Attention: MLA with `q_lora_rank` 1024, `kv_lora_rank` 512, rope 64, nope 192, value 256, `attention.key_length_mla` 256, `attention.key_length` 576, `attention.value_length_mla` 256, `attn_k_b` `[192, 512, n_head]`, `attn_v_b` `[512, 256, n_head]`, per-layer `attn_gate`, `attn_sinks` of length `n_head` (32 or 64), `post_attention_norm` and `post_ffw_norm`. Trunk layers: 30 sliding-window blocks with 64 heads, window 512 total tokens (511 preceding plus current), rope base 10,000; 12 sparse blocks with 32 heads, rope base 10,000,000, with indexer. Sparse trunk blocks are `[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]`.
- Indexer: 16 heads, key length 128, kpool 4, top_k 2048, `kpool_select_tail = true`; per sparse layer `indexer.attn_k` `[3072, 128]`, `indexer.attn_q_b` `[1024, 2048]`, `indexer_compressor_value` and `indexer_compressor_gate` `[128, 128]`, `indexer_compressor_ape` `[128, 4]`, `indexer_compressor_norm` `[128]`, `indexer.proj` `[3072, 16]`, `indexer.k_norm` `[128]`.
- Engram: layers `[1, 11, 21, 31]`; per layer 16 columns (8 bigram and 8 trigram), 96-wide rows; `engram_lookup_norm` `[96, 16]`, `engram_kv` Q8_0 `[1536, 15360]`, `engram_kv_b` `[3072, 5]`, `engram_gate` `[3072, 4]`, `engram_hc_scale` `[3072, 4]`, `engram_pre_gamma` `[3072]`; 12 multipliers, 64 head vocab sizes, 64 offsets, 120,832-entry word map, pad id 120,002. The head vocab sizes plus offsets sum to exactly 660,006,416 rows.
- Hyper-connections: 4 streams, identity mixing; `hc_attn_fn` and `hc_ffn_fn` `[12288, 8]`, `base` `[8]`, `scale` `[2]`, epsilon 1e-6, magnitude 2.0; `output_hc_fn` `[12288, 4]`, `output_hc_base` `[4]`, `output_hc_scale` `[1]`.
- Tokenizer: `tokenizer.ggml.pre = hy_v4`, gpt2 BPE with 120,832 tokens; tokens 0..119999 are ordinary (`token_type == 1`), tokens 120000 and above are special. Actual GGUF special tokens use the `:6124c78e` suffix; local HF files use `:opensource`. The GGUF-embedded template differs from the local `chat_template.jinja`; see F2.

Already present and reused before adding anything:

- GGUF types in this file all exist in `src/gguf.rs:29-53`, including `F8 = 43` (`src/gguf.rs:53`); `is_table` accepts F8 (`src/gguf.rs:167`). `Gguf::open` already opens both numbered shards and assigns `Tensor::file`.
- Row store on the SSD: `Place` at `src/rows.rs:22`, `Rows::open` at `src/rows.rs:228`, `Rows::fetch` at `src/rows.rs:258`; Qwen4 opens an F8 row table already (`src/qwen4/model.rs:136-140` and `src/qwen4/model.rs:607`).
- Expert store with size classes and the SSD third place: `Sizes` and `Store` at `src/store.rs:14-114`.
- K-quant expert bridge and compile-time size pattern: `src/qwen4/kq.rs`, `src/qwen4/maths.rs`, `src/qwen4/experts.rs`, `src/qwen4/avx2.rs`, `src/qwen4/avx512.rs`, and the existing second compile unit `src/flash/mod.rs:1-20` with `src/flash/sizes.rs`; do not add runtime-size branches to the Qwen4 modules.
- Engine contract: `run::Options` at `src/run.rs:35`, `run::Engine` at `src/run.rs:60-100`.
- Sliding-window ring pattern: Muse `src/muse/model.rs:22-24` and its engine.
- Picture reader framework: `Kind`, `Reader` and patch constants at `src/picture.rs:20-42`; a 27-layer 1152/4304/16-head ViT reader at `src/qwen4/eyes.rs:12-30`; shared biased ViT kernels at `kernels/eyes.h`.
- Loader patterns: Q8 rounding and page-locked embedding rows in `src/deepseek/model.rs:173-215`, SSD word table in `src/deepseek/model.rs:356-360`, hash table in `src/deepseek/table.rs:6-49`.
- Kernel build list and code objects: `build.rs:68-112`; `src/hip.rs:116-158` holds the fixed tuple and accessors. Both must change for a new kernel file.
- Kernels to imitate: DeepSeek hyper-connection `d_wide` and `d_fin` at `kernels/deepseek.cpp:138-216` (structure only; Hy4 has identity comb, not Sinkhorn), `d_engram` at `kernels/deepseek.cpp:221`, finder kernels at `kernels/deepseek.cpp:542-629`, Qwen4 F8 decode at `kernels/qwen4.cpp:649`, and Qwen4 expert kernel shapes at `kernels/qwen4.cpp:14-110`.
- Reference implementations:
  - Text: `C:/Dev/github_repos/ggml-org--llama.cpp/src/models/hy-v4-flash.cpp` (meta checks 44-204, engram hash 348-395, engram build 508-586, iHC 594-720, pooled indexer 766-862, attention 864-963, latent MoE 965-1006, layer loop 1070-1114).
  - Vision: `C:/Dev/github_repos/ggml-org--llama.cpp/tools/mtmd/models/hy-v4.cpp`, `tools/mtmd/mtmd-model.cpp`, `tools/mtmd/mtmd-subcontext.cpp` (position embedding resampling), `tools/mtmd/mtmd-image.cpp` (`dyn_size` preprocessing) and `conversion/hy_v4_flash.py` (vision conversion and tensor naming).
  - Model template and tokenizer: local folder `G:/Models/Hy4.1-flash/tencent--Hy4.1-flash/` is the HF export, not the GGUF source of truth. The actual GGUF token strings use `:6124c78e`; the extracted GGUF template is in `G:/Models/Hy4.1-flash/analysis/hy4_gguf_template.jinja`.

## Findings

### F1 Tokenizer family and control ids

**Problem** `Tokenizer::load` matches four pre-tokenizer names and falls back to Tekken (`src/tok.rs:82`), and `Family` has four variants (`src/tok.rs:28`). The GGUF has 120,000 ordinary tokens followed by special tokens 120000..120831, and the special strings use `:6124c78e` (`hy4_tokens.txt`), not the local HF `:opensource` suffix. Adding `Family::Hy4` also makes existing exhaustive matches fail in `src/server.rs`, `src/prompt.rs`, `src/picture.rs` and `src/main.rs` until compile-completing arms exist.

**Fix** Add `Family::Hy4` with `tokenizer.ggml.pre == "hy_v4"`, route splitting to `split_deepseek` (`src/tok.rs:252`) because llama.cpp uses the same `num3`, `cjk_run` and `deepseek3` regexes as DeepSeek (`llama-vocab.cpp:463-470`), and add a `pub mod hy4` control-id block modelled on `tok::deepseek` (`src/tok.rs:58-77`). Use these ids: `START` 120000, `MIDDLE` 120001, `PAD` 120002, `END` 120025, `THINK` 120029, `THINK_END` 120030, `TOOL_CALL` 120033, `TOOL_CALL_END` 120034, `TOOL_CALLS` 120035, `TOOL_CALLS_END` 120036, `TOOL_RESPONSE` 120037, `TOOL_RESPONSE_END` 120038, `REASONING_MODE` 120039, `ARG_KEY` 120040, `ARG_KEY_END` 120041, `ARG_VALUE` 120042, `ARG_VALUE_END` 120043, `IMAGE_START` 120118, `IMAGE_END` 120119, `IMAGE_PAD` 120120, `IMAGE_NEWLINE` 120121, `VIDEO_START` 120122, `VIDEO_END` 120123, `VIDEO_PAD` 120124. Validate the token type range 0..120000 is ordinary and that all control tokens share the actual GGUF suffix; check `:6124c78e` explicitly or derive the suffix from token 120000 so a future `:opensource` file also loads. `Tokenizer::first()` returns `hy4::START` (120000) for synthetic tests; the chat builder must not emit an extra `tok::BOS` before the first `hy_start`.

**Tests** Tokenizer encode/decode round trips, split boundaries for numbers, CJK runs and punctuation, control-token id and suffix checks, ordinary-range validation, and a negative load test for a wrong control string.

### F2 Chat layout, reasoning, memory and answer parsing

**Problem** `prompt::build` has no Hy4 arm (`src/prompt.rs:107`). The local `chat_template.jinja` is not the template in the GGUF: the GGUF template uses `:6124c78e` and accepts `no_think`, `low`, `high` and `max`; the local HF template uses `:opensource` and accepts only `no_think` and `high`; the model card README documents only `high` and `no_think`. The plan must follow the GGUF-embedded template for this file (`hy4_gguf_template.jinja`). The existing `Answer` has no Hy4 control-token mode or parser (`src/prompt.rs:230-460`), and the server has no Hy4 constructor or family arm (`src/server.rs:129-132`, `src/server.rs:360`).

**Fix** Add `src/hy4/chat.rs` modelled on `src/deepseek/chat.rs` and `src/qwen4/chat.rs`, following the extracted GGUF template: default effort `high`; map OpenAI `none`/`off` to `no_think`, `minimal`/`low` to `low`, `medium`/`high` to `high`, `xhigh`/`max` to `max`; if there is no leading system message synthesize `hy_start system hy_middle ... reasoning_mode reasoning_effort:<value> hy_end`; emit `hy_start role hy_middle ... hy_end` for every message; emit tools prompt in template order; render assistant content with think tags even when empty and apply `reasoning_effort != "no_think"` plus `preserved_thinking` (false without tools, true with tools) plus `index > last_user_index`; prefer `reasoning` over `reasoning_content`; wrap tool calls in `tool_calls`, `tool_call`, `arg_key` and `arg_value` tokens with object key order and JSON values for non-strings; merge and reorder consecutive tool messages by `tool_call_id`; preserve `Memory` reuse, `base`, `begun` and open/prefix assistant behavior. Add `Answer::hy4` and a Hy4 token mode parsing think tags, tool calls, argument tokens and tool responses. Add a Hy4 arm to server KINDS, answer dispatch and recommended sampling defaults (temp 0.9, top_p 1.0 from the model card and GGUF sampling metadata). Add Hy4 branches to `main.rs` `ask`, `chat` and `tune` (`src/main.rs:293-345`, `src/main.rs:570-580`).

**Tests** Chat fixtures generated token-for-token from `hy4_gguf_template.jinja` (not the local template), covering system synthesis, `reasoning_effort`, preserved thinking, empty think tags, tool calls, tool response clustering and memory reuse; answer-parser tests for think content, tool calls with arg key/value tokens and truncated answers; negative tests for the local `:opensource` mismatches.

### F3 Registration, engine wiring and command entry points

**Problem** `model_dir` has no hy4 key (`src/main.rs:87-104`), `family_guess` has no Hy4 arm (`src/main.rs:109-113`), `Loaded` has five kinds (`src/main.rs:214`), `load()` has no Hy4 branch, `ask`/`chat`/`tune` branch only on four families, and the main command table has no `hy4-test` (`src/main.rs:660-703`). The new code object also needs an entry in `build.rs` and an accessor in `src/hip.rs:116-158`; the plan's earlier file list omitted `src/hip.rs` and `src/server.rs`.

**Fix** Add key `hy4` mapping to folder `Hy4.1-flash` and file `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf`, a `family_guess` arm for paths containing `hy4`, `Loaded::H`, the engine construction arm and `hy4-test`. Add the Hy4 arm to `ask`, `chat` and `tune`; add the `gpu().hy4()` accessor and tuple entry; reject `--kv != f16`, `--ple` and `--kv-spill` for Hy4. Note that `model_dir` searches `models/<name>` under ancestors of the executable; on the build PC the model lives at `G:/Models/Hy4.1-flash` and no `models` folder exists beside the executable, so gates must use the explicit `--model` path unless a `models/Hy4.1-flash` junction is present.

**Tests** `tokens`, `prompt` and short `logits` with an explicit path; key lookup with a temporary `models/Hy4.1-flash` directory; command dispatch and error tests for unsupported flags.

### F4 Loader, metadata and memory layout

**Problem** No loader reads `hy_v4_flash`; DeepSeek rejects other architectures (`src/deepseek/model.rs:342`). The first shard contains 1,415 tensors and block 42 contains 36 tensors (21 BF16, 15 F32, about 7.49 GB), not "all BF16"; it also contains four `nextn.*` tensors the original plan omitted. The second shard is a single F8 row table whose row count is 660,006,416. Trunk weights excluding block 42 are about 90.8 GiB, and the 76 GiB page-lock limit means the engine must support unlocked/Ferry transfers as well as Store SSD storage.

**Fix** Add `src/hy4/model.rs` with `Model::check` validating the meta keys, per-layer head counts, sliding pattern, indexer types/layers, engram metadata, tensor types/dims and shard offsets. Load F32 small tensors, Q8_0 dense weights, BF16 output head and page-locked Q8_0 `token_embd`; load per-head `attn_k_b` and `attn_v_b` in a tiled layout; load shared and dense experts; load routed experts into `Store` with `Sizes::of` classes and Q4_K/Q6_K kinds; skip block 42 by default and validate its presence. Open the second-shard F8 table with `Rows::open(Place { path, off, row: 96, rows })`, validate the sum of `head_vocab_sizes` equals 660,006,416, and generalize the look-ahead fetch to four Engram modules. Support `Store::on_ssd` and unlocked copies via `Ferry`; do not assume all experts stay page-locked.

**Tests** Synthetic GGUF rejection tests for `Model::check`; ignored real-file test on `PYROCLAST_HY4_FILE` checking shard offsets, dims, types, table row count and that nextn tensors are not allocated by default; a `PYROCLAST_LOCK`/`--ram` test for unlocked and SSD paths.

### F5 Hyper-connections, identity variant

**Problem** DeepSeek hyper-connections mix 24 outputs with a Sinkhorn comb (`src/deepseek/plain.rs:36-53`, `kernels/deepseek.cpp:138-216`); Hy4 uses 2 x 4 = 8 mixes for attention and FFN, base 8 and scale 2, and a 4-mix output head, with identity comb. The original plan said "8 mixes" for all three and did not list output head dims.

**Fix** Add kernels `hc_pre`, `hc_post`, `hc_head` with the formulas from `hy-v4-flash.cpp:594-720`: RMSNorm over the flattened 4-stream vector of 12,288 values; `hc_pre` outputs `pre = sigmoid(mix[:4] * scale[0] + base[:4]) + eps` and `post = sigmoid(mix[4:] * scale[1] + base[4:]) * 2.0 + eps`; reduce with `sum_i x_i * pre_i`; `hc_post` is identity `residual_i + cur * post_i` for each stream; `output_hc_fn` `[12288, 4]`, `output_hc_base` `[4]`, `output_hc_scale` `[1]`, `hc_head` mixes 4 values with `sigmoid(mix * scale[0] + base) + eps` then reduces. Reuse the wide/fin structure from DeepSeek but not its comb/Sinkhorn code.

**Tests** Kernels vs `plain.rs` f64 on random 4-stream inputs for pre, post and head; tests for `eps`, `magnitude 2.0`, 8-mix vs 4-mix shapes and identity residual preservation.

### F6 MLA attention with two layer kinds and RoPE/M-RoPE

**Problem** No Pyroclast engine implements absorbed MLA; DeepSeek uses its own latent scheme (`src/deepseek/plain.rs:99-135`), Muse and Qwen4 are GQA. The plan also omitted the qk scale, rope layout, sinks dimensions, post-FFN norm and M-RoPE.

**Fix** Add `kernels/hy4.cpp` preparation and attention kernels: q_a norm and q_b split into 192 nope plus 64 rope; `kv_a_mqa` split into 512 latent (`attn_kv_a_norm`) and 64 `k_pe`; per-head `attn_k_b` absorption; `qk_scale = 1/sqrt(256) = 1/16`. Text-only RoPE rotates consecutive pairs (`LLAMA_ROPE_TYPE_NORM`), matching llama.cpp; the indexer trailing-64 rope also rotates consecutive pairs. For VL input, implement interleaved M-RoPE with sections `[12, 10, 10]` over 32 pairs (`hy_v4_flash_rope_to_neox` and `hy_v4_flash_pos` in `hy-v4-flash.cpp:20-29`). Use per-layer `attn_sinks` of length `n_head` (32 for sparse, 64 for SWA). Compute `attn_gate` from the attn-normed input with sigmoid, multiply the attention output before `attn_o`, then apply RMSNorm `post_attention_norm`; apply `post_ffw_norm` after FFN before `hc_post`. SWA uses 64 heads, 512 total tokens (511 preceding plus current), 512-slot rings; sparse layers use 32 heads and selected cells over a latent KV cache of 576 f16 values per token per sparse layer (12 sparse layers). Add `attn_v_b` naming consistently (the original "wv_b" was a typo).

**Tests** `hy4-test` kernels vs `plain.rs`; attention tests for sinks, gating, post norms, rope pair layout, M-RoPE sections and SWA window boundary; short `check` at a short position.

### F7 Pooled indexer

**Problem** DeepSeek's finder selects blocks of 8 among candidates with its own scoring (`kernels/deepseek.cpp:542-629`); Hy4 uses a pooled lightning indexer. The original plan omitted the cache size, score formula and pool math details.

**Fix** Add indexer cache storage of `value` and `gate` (2 x 128 = 256 values per token per sparse layer, f16 default), `indexer.attn_k` [3072, 128], `indexer.attn_q_b` [1024, 2048], `indexer_compressor_value` and `indexer_compressor_gate` [128, 128], `indexer_compressor_ape` [128, 4], `indexer_compressor_norm` [128], `indexer.proj` [3072, 16] and `indexer.k_norm` [128]. Pool groups of 4 consecutive cells; per-channel softmax over `gate + APE`, weighted sum of values; RMSNorm pooled key, then rope the trailing 64 at the first member's position. Query comes from `qr` via `attn_q_b`, reshaped to 16 heads x 128, with trailing 64 roped. Weights are `indexer_proj(cur)` scaled by `1/sqrt(128 * 16)`; score is `sum_h max(dot(q_h, k_pool_h), 0) * w_h` plus mask. Keep 511 pools (`2048 / 4 - 1`) plus the token's own tail pool, expand to 2048 cells; kpool 4, top_k 2048, one tail pool always kept.

**Tests** Pool math, softmax and APE vs `plain.rs`; short history, tail pool, own-pool and masked-pool edge cases; decode vs prompt indexer selection parity.

### F8 Latent MoE and K-quant expert math

**Problem** Hy4 experts are 1536 x 1536 with routed clamp 10 in Q4_K/Q6_K, plus Q8_0 latent down/up projections and one shared expert. The Qwen4 K-quant bridge uses compile-time `H`, `M` from `src/qwen4/sizes.rs`; `src/flash/mod.rs` already compiles the same source twice with different sizes (`src/flash/sizes.rs:1-20`). The original plan said "extend `src/qwen4/kq.rs` and `maths.rs` with Hy4 sizes", omitted the AVX2/AVX-512 clamp functions and omitted explicit Hy4 GPU routed expert kernels. `src/qwen4/kq.rs` also derives `COST` and `TIMED` from `super::sizes::KQ_COST`/`KQ_TIMED`, not `model.rs`.

**Fix** Add `src/hy4/sizes.rs` with H=1536, M=1536 and `KQ_COST`/`KQ_TIMED`, and include the Qwen4 `experts.rs`, `kq.rs`, `maths.rs`, `avx2.rs` and `avx512.rs` through `#[path = "../qwen4/..."]` in `src/hy4/mod.rs` so Qwen4/Flash behavior is unchanged. Add new clamp functions to both AVX2 and AVX-512 implementing exactly `gate = min(gate, 10.0)`, `up = clamp(up, -10.0, 10.0)`, `out = gate / (1 + exp(-gate)) * up`; apply clamp only to routed experts, never to the shared expert or dense block 0. Router formula: `probs = sigmoid(logits)`, selection uses `probs + exp_probs_b` (since `router_bias_on_logits` is false), top-16 selected, expert weights use unbiased selected `probs`, normalized with denominator clamped to `6.103515625e-5`, then scaled by 3.998. `routed_down` maps hidden 3072 to latent 1536, routed experts run in latent, `routed_up` maps back to 3072, and the unclamped shared expert is added from full-width `cur` before `post_ffw_norm`. Add Hy4 routed Q4_K/Q6_K GPU expert kernels with the same clamp and layout in `kernels/hy4.cpp`.

**Tests** Expert layer and router vs `plain.rs`; clamp boundary values at gate >10, gate \<0 and up +/-10; shared/dense unclamped check; AVX2 vs AVX-512 bit agreement; verify existing Qwen4/Flash outputs and kernel disassembly remain unchanged.

### F9 Engram word table on the SSD

**Problem** DeepSeek's table is 2 layers x 24 rows of 256 wide in IQ4_NL (`src/deepseek/model.rs:356-360`, `src/deepseek/table.rs:6-49`); Hy4 uses 4 modules x 16 columns of 96 wide in F8 from the second shard, with a 120,832-entry token map, 64 head vocab sizes and offsets, and per-head norms. The original plan omitted the exact Engram epsilon, valid/token mask and key/value layout.

**Fix** Add `src/hy4/table.rs` hashing per `hy-v4-flash.cpp:348-395`: map token ids through `engram.token_map`, pad missing history with the word of pad id 120,002, mark image/embedding and out-of-vocab tokens dead, compute `rolling = toks[0]*mult[0] ^ toks[1]*mult[1] ^ ...` and for bigram/trigram columns `id = rolling % head_vocab_size + head_offset`; mask `valid` per column (0 when the current token is dead). Generalize the DeepSeek `Near` look-ahead fetch (`src/deepseek/graph.rs:122-155`) to 4 modules x 16 rows x 96 bytes = 6,144 bytes per token, with 4 layers in `near_chunk`. Decode F8 rows using the same E4M3 bit formula as `kernels/qwen4.cpp:649`; per-head RMSNorm uses epsilon `1.1920929e-7` (`HY_V4_FLASH_ENGRAM_EPS`), multiply by `engram_lookup_norm` [96, 16] and valid mask, reshape to 1536. `engram_kv` [1536, 15360] produces 4 key columns and 1 value column of 3072 each, plus `engram_kv_b` [3072, 5]; gate is `sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))` with `sign(0) = +1`, weighted by `engram_gate` [3072, 4] and `1/sqrt(3072)`; value is `RMSNorm(value) * engram_pre_gamma`; delta is `(value repeated + engram_hc_scale) * gate`, masked by token-level `any(valid)`, added to the 4 streams.

**Tests** Hash row ids against llama.cpp values; hash padding, image/dead-token and signed-zero cases; engram math vs `plain.rs` including epsilon, sign zero, key/value split, bias and masks; F8 decode vs `kernels/qwen4.cpp` fp8 for subnormals and signed zeros; look-ahead fetch tests against `Rows`.

### F10 Vision reader and picture pipeline

**Problem** No reader exists for `hy_v4_flash`; `Kind` has four variants (`src/picture.rs:22`) and exhaustive matches. The original plan cited only the local config and Qwen4 eyes, missed the llama.cpp mtmd reference, gave wrong projector dims, called `mm.pre_norm` a LayerNorm, omitted position resampling, omitted M-RoPE and gave wrong image token counts. The actual GGUF has no `rope.dimension_sections` key, while `tools/mtmd/mtmd.cpp:1436-1440` rejects the Hy4 projector unless the text model reports M-RoPE positions.

**Fix** Port from `tools/mtmd/models/hy-v4.cpp`, `mtmd-model.cpp`, `mtmd-subcontext.cpp` and `mtmd-image.cpp`, not from Qwen4 eyes assumptions:

- ViT: 27 layers, 1152 hidden, 4304 FFN, 16 heads with head dim 72, patch 16, spatial merge 2, one `v.patch_embd.weight` [16, 16, 3, 1152] F32 plus bias, LayerNorm with weight+bias (eps 1e-5), biased attention q/k/v/out, tanh GELU FFN up/down with biases, no ViT RoPE, no `v.post_ln`.
- Positions: `v.position_embd.weight` [1152, 16384] is a 128 x 128 learned grid resampled bilinearly per patch grid with `sx = (out_w + 0.1) / 128`, `sy = (out_h + 0.1) / 128`, pixel-center `align_corners=False`; do not copy `src/qwen4/eyes.rs::places` (it uses SIDE=48 and align_corners=True).
- Preprocessing: `mtmd_image_preprocessor_dyn_size` with `calc_size_preserved_ratio`: align to patch\*merge = 32, min pixels 4096, max pixels 4194304, round-half-even, bicubic filter and pad none; the Hugging Face config's `resize_mode: stretch` is the resize target behavior, not permission to drop the preserved-ratio size calculation.
- Projector: RMSNorm `mm.pre_norm.weight` [1152] with eps 1e-5 and no bias; `mm.0` is 2 x 2 stride-2 conv [2, 2, 1152, 4608] plus bias [4608] (4608 inputs to 4608 outputs); `ggml_gelu_erf`; `mm.2` is 1 x 1 conv [1, 1, 4608, 3072] plus bias [3072]; append `v.image_newline` [3072] to every row, producing `(ow + 1) * oh` image embedding tokens for a grid of merged cells ow x oh.
- M-RoPE: for pictures use sections `[12, 10, 10]` (32 rotary pairs) and 3D/4D positions matching mtmd; since the supplied GGUF lacks `rope.dimension_sections`, either require a VL text GGUF with that key or use the fixed sections from `config.json` with a documented check. Text-only runs use normal consecutive-pair RoPE.
- Picture plumbing: add `Kind::Hy`, `Kind::of` matching `clip.projector_type == "hy_v4_flash"`, `Kind::for_model(Family::Hy4)`, `Picture::new`, `Picture::tokens` returning `(ow + 1) * oh` media slots, `Picture::ids` layout, `usable`, `see` dispatch, `main.rs::eyes_file` Hy4 search, and image start/end token placement around media slots.

**Tests** `see` on a test image; `logits --picture` equality vs mtmd/HF reference; picture chat fixtures for image_start, media slots, newline embeddings and image_end; tests for position resampling, M-RoPE positions and all `Kind` match arms.

### F11 Tools, docs and verification gate

**Problem** `server_test.py` lists archs and per-arch prompt expectations (`tools/server_test.py:37-38,66`); `start.py` has a model table (`tools/start.py:15-17`); `monitor.py` has `NAMES` and `OPTIONS` model codes (`tools/monitor.py:485-...`); `pyroclast.ps1` has its own `ValidateSet`, `LABEL` and `FILE` maps (`pyroclast.ps1:9-16`); docs list model options (`docs/USAGE.md:129`, `docs/MODELS.md:319`, `README.md:39-40`, `AGENTS.md:21,128-129`). The original verification gate used `tools\run.ps1 "same --at 5000" 150`, which runs the default `nemochonk` model, and ran long `check --at 9000` in Phase 6 before Phase 7 prompt kernels; `check` also calls `verify_indexer` and `verify_sampler` (`src/main.rs:498-534`). The Windows launcher `pyroclast.ps1` was missing from the plan.

**Fix** Add Hy4 entries to `tools/start.py`, `tools/monitor.py` (`NAMES` and `OPTIONS`), `pyroclast.ps1`, `tools/server_test.py`, docs (`MODELS.md`, `USAGE.md`, `HOW-IT-WORKS.md`, `README.md`, `AGENTS.md`) and a bench-results page. Update the verification gate to use explicit Hy4 model arguments, start/stop the server for `server_test.py`, keep Phase 6 smoke checks short, run long `check`/`same` after Phase 7/9, and include explicit `--features as-linux`, `as-rdna2` and `as-rdna4` steps, kernel spill checks and existing gfx1100 disassembly comparisons.

**Tests** `python tools/server_test.py` against a Hy4 server; docs reviewed by inspection; benchmark run recorded with machine and settings.

### F12 Nextn/MTP draft block and reference limitation

**Problem** Block 42 is a native nextn/MTP layer present in the GGUF and metadata (`hy_v4_flash.nextn_predict_layers: 1`), but llama.cpp deliberately skips its weights and its reference graph throws `hy_v4_flash: the MTP block is not supported yet` (`src/models/hy-v4-flash.cpp:501-504`). The released HF `config.json` has `num_nextn_predict_layers: 0` and ships DFly2.1 as the serving drafter; DFly2.1 is a separate 5-layer KV/Index-Share drafter and stays out of scope. The native MTP block is nevertheless trained-compatible: AngelSpec `angelspec/models/draft/mtp.py` documents the exact Hy4 flash MTP layer (MLA + compressed indexer + latent MoE with sandwich norms) and its serving alignment: at draft position `j` it pairs `hnorm(target_hidden[j])` with `enorm(token[j+1])`, uses position `j` (not `j+1`), runs one decoder layer without hyper-connections, and applies `post_attention_norm` to the attention output and `post_ffw_norm` to the FFN output before residual adds. SGLang `hunyuan_v4_nextn.py` and vLLM `hy_v4/nvidia/mtp.py` confirm the same non-iHC stacked residual structure. The block's BF16 dense and expert tensors are converted to the existing Q8_0 kernel layouts so no new kernels are required; the draft cache is primed over each processed chunk at positions `0..len-1`, and `--draft on` is opt-in so default memory is unchanged. The remaining limitation is numeric verification: llama.cpp has no MTP graph, and the draft outputs are not compared bit-for-bit against an independent end-to-end reference; topology follows AngelSpec and all guesses are verified by the trunk via `same`.

**Fix** Load block 42 behind `--draft on` (default off), add `Nextn` to `Model`, convert `nextn.eh_proj` as two column halves (`join_e`, `join_h`), convert nextn dense/tiled BF16 matrices to Q8_0, store nextn routed experts as Q8_0 in the `experts.rs` layout with `NEXTN_KIND`, reject other `--draft` values for Hy4, allocate per-token draft KV/indexer caches only when nextn is loaded, prime them from prompt chunks, and run the MTP step with sparse attention, pooled indexer, latent MoE and shared head. Add speculative verification to `generate` while preserving exact sampling semantics and `same` equality.

**Tests** `nextn_loads_only_when_asked_and_costs_memory`, `nextn_bf16_experts_use_the_q8_layout`; short and long `same --draft on`; `hy4-test` unchanged because no kernels changed; default-off loader assertions and opt-out tests.

### F13 Speed: current bottleneck and optimization direction

**Problem** On the actual workspace PC the Hy4 engine writes at about 5.2 to 5.5 tok/s, which is unacceptable. The workspace PC is an AMD Ryzen 7 5800X3D (8 cores, 16 logical processors, AVX2 only, no AVX-512) with an RX 7900 XTX and 96 GiB of RAM; the Ryzen 9 9950X3D numbers in `AGENTS.md` and the stored `KQ_COST`/`KQ_TIMED` constants belong to the repository owner's PC. The engine currently serializes GPU and CPU per MoE layer: GPU attention and route/down projection, one stream sync, CPU routed experts on the 8-core pool, then GPU routed-up/shared/FFN. Every token performs 41 MoE layers with 16 routed experts each (656 experts), 41 stream syncs (after removing the redundant first sync), and roughly 1,100 kernel launches across 41 blocks. `profile` at position 3 (where attention work is tiny) measures 182.3 ms per token: 111.1 ms in CPU routed experts and 71.1 ms in GPU/kernel-launch/sync/other work. CPU expert work alone covers about 2.8 GiB of active Q4_K/Q6_K weights per token (about 25 GB/s effective), so CPU-only optimization can at best reach roughly 10 to 12 tok/s unless expert compute moves to the GPU or speculative batching amortizes weight reads. Other engines in `src/engine.rs` keep `pool.hot(true)` during service, use an asynchronous CPU expert service thread, and keep expert slots in VRAM with GPU expert kernels; Hy4 keeps all experts in unlocked RAM (`vram_experts: 0`), does not use its existing tested `d_expert1`/`d_expert2` GPU kernels, and does not overlap CPU experts with useful GPU work beyond the shared expert.

**Fix direction** Optimize before finishing docs and benchmark. First profile and reduce per-layer launch/sync overhead by fusing adjacent small kernels (projections from the same normalized input, norm plus hyper-connection steps, gate-multiply plus output projection, FFN norm/add steps) and removing avoidable host allocations and copies. Second evaluate a VRAM expert cache for Hy4 using the existing `Store`/direct-VRAM placement and the existing `d_expert1`/`d_expert2` kernels, with hot-expert selection and CPU fallback for the rest; a smaller static or dynamic VRAM cache must preserve exact outputs. Third tighten the single-token CPU expert path and thread pinning; `maths::expert_one` using `layer1`/`layer2` rows32 was added but measured no improvement (CPU stayed at 111.1 ms), so verify exact prompt/decode parity and revert it unless a better kernel replaces it. Fourth revisit speculative decoding only after the trunk is fast, since current short runs are slower with `--draft on`. Do not resume the full server test until the engine is fast enough to finish in a reasonable time.

**Current measurements** Baseline `profile` before optimization: 193.0 ms per token (about 5.2 tok/s). After adding the hot-pool guard, removing the redundant pre-copy sync, overlapping shared expert GPU kernels with CPU experts, and trying `expert_one`: 187.0 ms (CPU 111.60 ms, other 75.37 ms), then 182.3 ms (CPU 111.11 ms, other 71.14 ms). `PYROCLAST_PACE=1` reports 122.94 us per expert with one token and 808.74 us with 32 tokens on this 5800X3D; stored `KQ_TIMED` is (128.21, 916.66), so the current pace tolerance treats it as 1.0. Logs: `R:/Temp/hy4-profile1.log`, `R:/Temp/hy4-profile-opt1.log`, `R:/Temp/hy4-profile-opt2.log`, `R:/Temp/hy4-profile-pace.log`.

**Tests** Profile before and after each optimization; keep `hy4-test` kernel checks passing; run short `check` after CPU math changes to verify prompt/decode bit parity; use `same` when changing decode math or speculative behavior; verify gfx1100 disassembly and `.vgpr_spill_count: 0` after any kernel change.

## Tasks

Legend: `[ ]` = not started, `[~]` = in progress, `[x]` = done. A row is `[x]` only after its tests pass and the phase gate is green.

| #   | Done | Phase | Task                                                                                   | File(s)                                                                | Priority |
| --- | ---- | ----- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | -------- |
| 1   | [x]  | 1     | Add `Family::Hy4` and the `hy_v4` pre-tokenizer match                                  | `src/tok.rs`                                                           | High     |
| 2   | [x]  | 1     | Add `tok::hy4` control ids for all special tokens with load-time string checks         | `src/tok.rs`                                                           | High     |
| 3   | [x]  | 1     | Validate ordinary token range 0..120000 and token types for Hy4                        | `src/tok.rs`                                                           | High     |
| 4   | [x]  | 1     | Route `Family::Hy4` splitting to `split_deepseek`                                      | `src/tok.rs`                                                           | High     |
| 5   | [x]  | 1     | Add the `Tokenizer::first` arm returning 120000 (`hy_start`)                           | `src/tok.rs`                                                           | Medium   |
| 6   | [x]  | 1     | Create `src/hy4/mod.rs` and the `chat` submodule                                       | `src/hy4/mod.rs`, `src/hy4/chat.rs`                                    | High     |
| 7   | [x]  | 1     | Implement GGUF-template turn layout with system synthesis and turn markers             | `src/hy4/chat.rs`                                                      | High     |
| 8   | [x]  | 1     | Implement `reasoning_effort` mapping, default high and template value validation       | `src/hy4/chat.rs`                                                      | High     |
| 9   | [x]  | 1     | Implement preserved thinking, reasoning precedence and always-emitted think tags       | `src/hy4/chat.rs`                                                      | High     |
| 10  | [x]  | 1     | Render tool definitions and the tool prompt in template order                          | `src/hy4/chat.rs`                                                      | High     |
| 11  | [x]  | 1     | Render tool calls and tool responses with arg key/value tokens and response grouping   | `src/hy4/chat.rs`                                                      | High     |
| 12  | [x]  | 1     | Wire `Memory`, `base`, `begun` and open-assistant/prefix handling                      | `src/hy4/chat.rs`                                                      | High     |
| 13  | [x]  | 1     | Implement Hy4 answer parsing for think, tool_calls, tool_call, arg_key and arg_value   | `src/hy4/chat.rs`                                                      | High     |
| 14  | [x]  | 1     | Add `Answer::hy4` constructor and Hy4 control-token mode                               | `src/prompt.rs`                                                        | High     |
| 15  | [x]  | 1     | Dispatch `prompt::build` to `hy4::chat::build`                                         | `src/prompt.rs`                                                        | High     |
| 16  | [x]  | 1     | Add Hy4 to server `KINDS`, answer dispatch and recommended sampling defaults           | `src/server.rs`                                                        | High     |
| 17  | [x]  | 1     | Add `Kind::Hy` and exhaustive placeholder arms for compile completeness                | `src/picture.rs`                                                       | Medium   |
| 18  | [x]  | 1     | Add tokenizer round-trip, split, suffix and token-type tests                           | `src/tok.rs`                                                           | Medium   |
| 19  | [x]  | 1     | Add chat fixture tests rendered from the GGUF embedded template                        | `src/hy4/chat.rs`                                                      | High     |
| 20  | [x]  | 1     | Add answer-parser and memory-reuse tests for Hy4                                       | `src/prompt.rs`, `src/hy4/chat.rs`                                     | High     |
| 21  | [x]  | 2     | Write geometry constants and metadata checks from the GGUF keys                        | `src/hy4/model.rs`                                                     | High     |
| 22  | [x]  | 2     | Port the f64 reference for iHC and engram with exact eps, sign and masks               | `src/hy4/plain.rs`                                                     | High     |
| 23  | [x]  | 2     | Port the f64 reference for MLA attention, RoPE and M-RoPE                              | `src/hy4/plain.rs`                                                     | High     |
| 24  | [x]  | 2     | Port the f64 reference for pooled indexer, pool math and selection                     | `src/hy4/plain.rs`                                                     | High     |
| 25  | [x]  | 2     | Port the f64 reference for latent MoE, router, clamp-10 GLU and shared/dense           | `src/hy4/plain.rs`                                                     | High     |
| 26  | [x]  | 2     | Add plain tests for iHC pre, post and head with 4/8 mixes                              | `src/hy4/plain.rs`                                                     | Medium   |
| 27  | [x]  | 2     | Add plain tests for engram combine, dead masks, epsilon and sign zero                  | `src/hy4/plain.rs`                                                     | Medium   |
| 28  | [x]  | 2     | Write the engram hash for 4 modules and 16 columns with token map and padding          | `src/hy4/table.rs`                                                     | High     |
| 29  | [x]  | 2     | Test engram hash row ids and padding against llama.cpp values                          | `src/hy4/table.rs`                                                     | High     |
| 30  | [x]  | 2     | Add `Model::check` validation for `hy_v4_flash` including per-layer arrays             | `src/hy4/model.rs`                                                     | High     |
| 31  | [x]  | 2     | Add synthetic GGUF rejection tests for `Model::check`                                  | `src/hy4/model.rs`                                                     | Medium   |
| 32  | [x]  | 2     | Add plain tests for router bias, normalization clamp and expert scale                  | `src/hy4/plain.rs`                                                     | High     |
| 33  | [x]  | 3     | Add the Hy4 model loader skeleton and `check` invocation                               | `src/hy4/model.rs`                                                     | High     |
| 34  | [x]  | 3     | Load F32 small tensors and Q8_0 dense matrices with jobs                               | `src/hy4/model.rs`                                                     | High     |
| 35  | [x]  | 3     | Load the BF16 output head and page-locked Q8_0 `token_embd` rows                       | `src/hy4/model.rs`                                                     | High     |
| 36  | [x]  | 3     | Load per-head `attn_k_b` and `attn_v_b` in a tiled layout                              | `src/hy4/model.rs`                                                     | High     |
| 37  | [x]  | 3     | Load shared experts and dense block 0 weights                                          | `src/hy4/model.rs`                                                     | Medium   |
| 38  | [x]  | 3     | Load routed experts into the Store with size classes and Q4_K/Q6_K kinds               | `src/hy4/model.rs`                                                     | High     |
| 39  | [x]  | 3     | Skip nextn block 42 tensors by default and validate their presence                     | `src/hy4/model.rs`                                                     | High     |
| 40  | [x]  | 3     | Open the F8 engram table in the second shard through `Rows` and `Place`                | `src/hy4/model.rs`                                                     | High     |
| 41  | [x]  | 3     | Add the Hy4 sizes module with H=1536, M=1536 and COST/TIMED placeholders               | `src/hy4/sizes.rs`                                                     | High     |
| 42  | [x]  | 3     | Include the Qwen4 expert math files in a Hy4 compile unit through `#[path]`            | `src/hy4/mod.rs`                                                       | High     |
| 43  | [x]  | 3     | Add clamp-10 GLU functions in AVX-512 and AVX2 with exact asymmetric limits            | `src/qwen4/avx512.rs`, `src/qwen4/avx2.rs`                             | High     |
| 44  | [x]  | 3     | Route Hy4 routed expert math to the clamp variant without changing Qwen4 or Flash      | `src/qwen4/kq.rs`, `src/qwen4/maths.rs`, `src/qwen4/experts.rs`        | High     |
| 45  | [x]  | 3     | Add clamp boundary and AVX2/AVX-512 agreement tests                                    | `src/qwen4/experts.rs`, `src/qwen4/kq.rs`                              | High     |
| 46  | [x]  | 3     | Wire expert loading with the SSD third place and unlocked/Ferry transfers              | `src/hy4/model.rs`, `src/hy4/engine.rs`                                | High     |
| 47  | [x]  | 3     | Add the ignored real-file shape, offset, type and table-row test                       | `src/hy4/model.rs`                                                     | Medium   |
| 48  | [x]  | 3     | Add table row-count and second-shard offset validation                                 | `src/hy4/model.rs`                                                     | High     |
| 49  | [x]  | 3     | Add a loader test that nextn tensors are not allocated by default                      | `src/hy4/model.rs`                                                     | Medium   |
| 50  | [x]  | 4     | Add `kernels/hy4.cpp` skeleton and its build job                                       | `kernels/hy4.cpp`, `build.rs`                                          | High     |
| 51  | [x]  | 4     | Add the Hy4 code-object tuple entry and `hip.rs` accessor                              | `build.rs`, `src/hip.rs`                                               | High     |
| 52  | [x]  | 4     | Add RMSNorm and sandwich norm kernels                                                  | `kernels/hy4.cpp`                                                      | High     |
| 53  | [x]  | 4     | Add iHC pre, post and head kernels with identity comb                                  | `kernels/hy4.cpp`                                                      | High     |
| 54  | [x]  | 4     | Add F8 E4M3 row decode and engram delta kernels                                        | `kernels/hy4.cpp`                                                      | High     |
| 55  | [x]  | 4     | Add the four-module Engram look-ahead fetch runtime in graph                           | `src/hy4/graph.rs`                                                     | High     |
| 56  | [x]  | 4     | Add the sigmoid top-16 router kernel with exact bias, norm and scale                   | `kernels/hy4.cpp`                                                      | High     |
| 57  | [x]  | 4     | Add Q8 latent `routed_down` and `routed_up` kernels                                    | `kernels/hy4.cpp`                                                      | High     |
| 58  | [x]  | 4     | Add Q4_K/Q6_K routed expert kernels with clamp-10                                      | `kernels/hy4.cpp`                                                      | High     |
| 59  | [x]  | 4     | Add shared expert and dense layer 0 unclamped kernels                                  | `kernels/hy4.cpp`                                                      | High     |
| 60  | [x]  | 4     | Add output head norm and BF16 output linear kernel                                     | `kernels/hy4.cpp`                                                      | Medium   |
| 61  | [x]  | 4     | Add the `hy4-test` command and kernel test module                                      | `src/hy4/test.rs`, `src/main.rs`                                       | High     |
| 62  | [x]  | 4     | Add kernel tests for norms and iHC                                                     | `src/hy4/test.rs`                                                      | High     |
| 63  | [x]  | 4     | Add kernel tests for engram decode, delta and masks                                    | `src/hy4/test.rs`                                                      | High     |
| 64  | [x]  | 4     | Add kernel tests for router and clamp boundary                                         | `src/hy4/test.rs`                                                      | High     |
| 65  | [x]  | 5     | Add latent KV layout, sparse caches and 512-slot SWA rings                             | `src/hy4/graph.rs`                                                     | High     |
| 66  | [x]  | 5     | Add indexer cache layout with value and gate, 256 values per token                     | `src/hy4/graph.rs`                                                     | High     |
| 67  | [x]  | 5     | Add the MLA prep kernel for q_a norm, q_b, kv_a_mqa, norm and rope                     | `kernels/hy4.cpp`                                                      | High     |
| 68  | [x]  | 5     | Add SWA decode attention kernel for 64 heads, 512-token window, sinks and attn_v_b     | `kernels/hy4.cpp`                                                      | High     |
| 69  | [x]  | 5     | Add the indexer cache write kernel                                                     | `kernels/hy4.cpp`                                                      | High     |
| 70  | [x]  | 5     | Add the pool builder kernel with per-channel softmax and APE                           | `kernels/hy4.cpp`                                                      | High     |
| 71  | [x]  | 5     | Add pooled key RMSNorm and rope kernels                                                | `kernels/hy4.cpp`                                                      | High     |
| 72  | [x]  | 5     | Add indexer query weights and lightning-indexer score kernel                           | `kernels/hy4.cpp`                                                      | High     |
| 73  | [x]  | 5     | Add top-k selection kernel for 511 pools plus the tail pool                            | `kernels/hy4.cpp`                                                      | High     |
| 74  | [x]  | 5     | Add sparse decode attention kernel for 32 heads and selected cells                     | `kernels/hy4.cpp`                                                      | High     |
| 75  | [x]  | 5     | Add attention and indexer kernel tests                                                 | `src/hy4/test.rs`                                                      | High     |
| 76  | [x]  | 5     | Add `verify_indexer` implementation for `check`                                        | `src/hy4/test.rs`, `src/hy4/engine.rs`                                 | High     |
| 77  | [x]  | 5     | Add tests for SWA window boundary, tail pool and masked-pool edge cases                | `src/hy4/test.rs`                                                      | High     |
| 78  | [x]  | 6     | Implement `run::Engine` for the decode path                                            | `src/hy4/engine.rs`                                                    | High     |
| 79  | [x]  | 6     | Add the `hy4` key to `model_dir` and a `family_guess` arm                              | `src/main.rs`                                                          | High     |
| 80  | [x]  | 6     | Add `Loaded::H` and the Hy4 engine construction arm                                    | `src/main.rs`                                                          | High     |
| 81  | [x]  | 6     | Add Hy4 branches to `ask`, `chat` and `tune`                                           | `src/main.rs`                                                          | High     |
| 82  | [x]  | 6     | Implement checkpoint, `split_at`, rollback and parked-chat switching                   | `src/hy4/engine.rs`                                                    | High     |
| 83  | [x]  | 6     | Implement stats, times, profile, timeline and output fields                            | `src/hy4/engine.rs`                                                    | Medium   |
| 84  | [x]  | 6     | Implement `verify_sampler` and `verify_experts` overrides                              | `src/hy4/engine.rs`                                                    | Medium   |
| 85  | [x]  | 6     | Implement `sources` and guess paths required by `same`                                 | `src/hy4/engine.rs`                                                    | High     |
| 86  | [x]  | 6     | Reject unsupported `--kv`, `--ple` and `--kv-spill` combinations for Hy4               | `src/main.rs`, `src/hy4/engine.rs`                                     | Medium   |
| 87  | [x]  | 6     | Add the `hy4.eprof` profile path in main                                               | `src/main.rs`                                                          | Low      |
| 88  | [x]  | 6     | Run short `chat`, `logits`, `check` and `same` smoke tests with an explicit model path | `src/main.rs`                                                          | High     |
| 89  | [x]  | 7     | Add chunked prompt kernels for norms, iHC and Engram                                   | `kernels/hy4.cpp`, `src/hy4/graph.rs`                                  | High     |
| 90  | [x]  | 7     | Add chunked prompt kernels for MoE, dense layer 0 and router                           | `kernels/hy4.cpp`, `src/hy4/graph.rs`                                  | High     |
| 91  | [x]  | 7     | Add the chunked prompt path for MLA attention, SWA and sparse attention                | `src/hy4/graph.rs`, `kernels/hy4.cpp`                                  | High     |
| 92  | [x]  | 7     | Add the chunked prompt path for pooled indexer and pool selection                      | `src/hy4/graph.rs`, `kernels/hy4.cpp`                                  | High     |
| 93  | [x]  | 7     | Verify prompt and decode logits are identical for tokens per pass 2 through 16         | `src/hy4/test.rs`, `src/hy4/graph.rs`                                  | High     |
| 94  | [x]  | 7     | Run `check` at a longer position with chunked prompts and explicit model path          | `src/hy4/graph.rs`                                                     | Medium   |
| 95  | [x]  | 7     | Measure CPU expert pace and set `KQ_COST` and `KQ_TIMED` in `sizes.rs`                 | `src/hy4/sizes.rs`                                                     | Medium   |
| 96  | [x]  | 7     | Add unlocked/Ferry and SSD load tests with `PYROCLAST_LOCK` and `--ram`                | `src/hy4/model.rs`, `src/hy4/engine.rs`                                | High     |
| 97  | [x]  | 7     | Add a 16K context memory budget check and report `max_ctx`                             | `src/hy4/engine.rs`                                                    | Medium   |
| 98  | [x]  | 8     | Load mmproj ViT weights, biases, norm weights and positions                            | `src/hy4/eyes.rs`                                                      | Medium   |
| 99  | [x]  | 8     | Load projector weights, `v.image_newline` and validate mmproj types                    | `src/hy4/eyes.rs`                                                      | Medium   |
| 100 | [x]  | 8     | Add patch embedding and LayerNorm-with-bias ViT kernels                                | `kernels/hy4.cpp`                                                      | Medium   |
| 101 | [x]  | 8     | Add biased ViT attention and tanh GELU FFN kernels                                     | `kernels/hy4.cpp`                                                      | Medium   |
| 102 | [x]  | 8     | Implement bilinear position resampling with `(out+0.1)/128` convention                 | `src/hy4/eyes.rs`                                                      | Medium   |
| 103 | [x]  | 8     | Implement projector RMSNorm, 2x2 merge conv, gelu_erf, 1x1 conv and image_newline      | `kernels/hy4.cpp`                                                      | Medium   |
| 104 | [x]  | 8     | Implement dynamic preprocessing with align 32, pixel limits, round-half-even, bicubic  | `src/picture.rs`                                                       | Medium   |
| 105 | [x]  | 8     | Complete all `Kind::Hy` match arms in picture                                          | `src/picture.rs`                                                       | Medium   |
| 106 | [x]  | 8     | Add Hy4 `eyes_file` branch in main                                                     | `src/main.rs`                                                          | Medium   |
| 107 | [x]  | 8     | Add Hy4 M-RoPE sections `[12, 10, 10]` and 3D position generation                      | `src/hy4/engine.rs`, `src/hy4/graph.rs`                                | Medium   |
| 108 | [x]  | 8     | Handle missing GGUF rope sections with fixed sections or a VL-file requirement         | `src/hy4/model.rs`, `src/hy4/engine.rs`                                | High     |
| 109 | [x]  | 8     | Define image token layout: image_start, `(ow+1)*oh` media slots, image_end             | `src/hy4/chat.rs`, `src/picture.rs`                                    | Medium   |
| 110 | [x]  | 8     | Wire `open_eyes` and `set_pictures` for Hy4 media insertion                            | `src/hy4/engine.rs`, `src/hy4/graph.rs`                                | Medium   |
| 111 | [x]  | 8     | Add `see` and `logits --picture` checks against mtmd/HF reference                      | `src/hy4/eyes.rs`, `kernels/hy4.cpp`                                   | Medium   |
| 112 | [x]  | 8     | Add picture chat fixture tests for image token placement                               | `src/hy4/chat.rs`                                                      | Medium   |
| 113 | [x]  | 8     | Add tests for position resampling and M-RoPE image positions                           | `src/hy4/eyes.rs`, `src/hy4/plain.rs`                                  | Medium   |
| 114 | [x]  | 9     | Load block 42 nextn tensors including `nextn.*` behind `--draft on` (default off)    | `src/hy4/model.rs`, `src/main.rs`                                      | Low      |
| 115 | [x]  | 9     | Add the MTP draft pass for nextn block 42                                              | `src/hy4/engine.rs`                                                    | Low      |
| 116 | [x]  | 9     | Add guess validation with `same` and record the reference limitation                   | `src/hy4/engine.rs`, `docs/plans/hy4-flash.md`                         | Low      |
| 117 | [x]  | 9     | Add nextn memory cost and opt-out tests                                                | `src/hy4/model.rs`                                                     | Low      |
| 118 | [x]  | 9     | Compare draft topology with AngelSpec/SGLang/vLLM and mark numeric output unverified  | `src/hy4/model.rs`, `src/hy4/engine.rs`, `docs/plans/hy4-flash.md`     | Low      |
| 119 | [x]  | 10    | Add hy4 to `start.py` MODELS (`monitor.py` is gone with the page component)            | `tools/start.py`                                                       | Medium   |
| 120 | [x]  | 10    | Add hy4 to `pyroclast.ps1` ValidateSet, LABEL and FILE maps                            | `pyroclast.ps1`                                                        | Medium   |
| 121 | [~]  | 10    | Add hy4 arch and model-name branches to `server_test.py`                               | `tools/server_test.py`                                                 | Medium   |
| 122 | [~]  | 10    | Add Hy4 prompt, tool and reasoning-effort expectations to `server_test.py`             | `tools/server_test.py`                                                 | Medium   |
| 123 | [ ]  | 10    | Add Hy4 sections and rows to MODELS, USAGE, HOW-IT-WORKS and README                    | `docs/MODELS.md`, `docs/USAGE.md`, `docs/HOW-IT-WORKS.md`, `README.md` | Medium   |
| 124 | [ ]  | 10    | Update AGENTS.md layout, command list and Hy4 facts                                    | `AGENTS.md`                                                            | Low      |
| 125 | [ ]  | 10    | Run `tools/bench.py` and add a Hy4 bench-results page                                  | `docs/bench-results/`                                                  | Low      |
| 126 | [ ]  | 10    | Add Hy4 download, folder and model-card notes to docs                                  | `docs/MODELS.md`                                                       | Medium   |

## Phase 8 verification

- Vision reader and preprocessing: `see` on `R:/Temp/hy4-test.png` matches the independent NumPy GGUF reference (max abs difference 4.6e-5, newline rows exact); gradient preprocessing matches mtmd's fixed-point bicubic on three sizes (Pillow can swap pass order when both edges shrink, changing a few pixels by 1 LSB).
- Kernel suite: `cargo test --release` passes 249 tests (16 ignored); `hy4-test` passes the new vision kernel checks (`hv_norm`, `hv_split`, `hv_sum`, `hv_act`, `hv_gather`, `hv_add2`, `hv_mm_f32`, `d_put4`).
- Prompt/decode parity: `check` at `--at 60 --n 4` with the picture passes 5 consecutive runs, and `check --at 900 --n 4` with a 792-token picture passes for all tokens-per-pass 2..16, exercising SWA windows over 512 tokens. `logits --picture` decode and prefill outputs are bit-identical.
- SWA synchronization: the score workspace is global memory because picture windows can exceed LDS; cross-wave hand-offs use explicit workgroup-scope global release/acquire fences (`barrier_global` in `kernels/hy4.cpp`). Feature-built `as-rdna2`, `as-rdna4` and `as-linux` pass `hy4-test` and repeated short picture checks.
- Kernel gate: all 55 Hy4 kernels report `.vgpr_spill_count: 0` on gfx1030, gfx1100 and gfx1200; all non-Hy4 gfx1100 code objects match the previously recorded hashes.
- SWA ring: kept at 16,384 slots (two maximum pictures plus the 512-token window); `open_eyes` rejects prompts whose picture tokens plus the text window exceed it, and the 16K context budget still fits.

## Phase 9 verification

- References: AngelSpec `angelspec/models/draft/mtp.py` and `angelspec/training/mtp_trainer.py` define the Hy4 flash MTP layer (sparse MLA + compressed indexer + latent MoE, sandwich post norms, no hyper-connections) and the serving alignment `raw_h[j] + token[j+1]` at position `j`; SGLang `hunyuan_v4_nextn.py` and vLLM `hy_v4/nvidia/mtp.py` confirm the same residual structure and top-k sharing. llama.cpp still skips block 42 and throws `the MTP block is not supported yet` (`hy-v4-flash.cpp:501-504`); the released HF config has `num_nextn_predict_layers: 0` and uses DFly2.1, which remains out of scope. The GGUF carries `nextn_predict_layers: 1` and a trained-looking block 42.
- Loader and opt-out: `--draft on` is opt-in; default runs still report 7.16 GiB VRAM and 20,992 experts (85.3 GiB RAM). `--draft on` reports 7.30 GiB VRAM and 21,504 experts (88.9 GiB RAM): about 0.14 GiB extra VRAM for converted dense tensors and 3.6 GiB RAM for the 512 nextn experts. Default loader tests assert no `blk.42` jobs; nextn tests assert extra VRAM, the extra MoE class and exact Q8 expert block placement.
- Tests: `cargo test --release` passes 251 tests (16 ignored), including `hy4::model::tests::nextn_loads_only_when_asked_and_costs_memory` and `hy4::model::tests::nextn_bf16_experts_use_the_q8_layout`. No kernel was changed, so the Phase 8 kernel spill/disassembly gate still applies.
- Guess validation: `same --draft on --at 60 --n 8 --ctx 1024` gives control 8/8 and guessed 8/8 identical at temperatures 0, 0.7 and 1 (3 of 8 guesses right per temperature in that prompt). `same --draft on --at 5000 --n 20 --ctx 16384` gives control 20/20 and guessed 20/20 identical at temperatures 0, 0.7 and 1 (12, 13 and 10 passes; 8, 7 and 10 guesses right; 3 to 4 tok/s against 5 tok/s control).
- Limitation: numeric draft logits/outputs are not compared bit-for-bit with an independent end-to-end reference because llama.cpp has no MTP graph; topology follows AngelSpec/vLLM/SGLang, `same` verifies every accepted guess with the trunk, and the draft path is slower than no guesses on these short tests. Block 42 is converted from BF16 to Q8_0 for the existing kernel layouts; this affects only guesses, which are verified. The full `--at 5000` run used `--n 20`; the server test waits for Phase 10 to add Hy4 branches to `tools/server_test.py`.

## Phase 10 progress and speed notes (uncommitted work in the tree)

- Completed tool wiring: `tools/start.py` now has the Hy4 model entry; `pyroclast.ps1` now has Hy4 in ValidateSet, LABEL and FILE maps. `tools/monitor.py` no longer exists in the repository, so that part of task 119 was satisfied by the start script only.
- Partial server test wiring: `tools/server_test.py` has Hy4 in the health arch list, model-name check, drafted-token exception (Hy4 has no guesses by default, so 0 of 0 is allowed), and a Hy4 line count for the context-growth test. A full run against a Hy4 server reached 9 passing checks, then failed `a new chat does not read the same instructions again` with `read 2731, then 2729 tokens`. The run was canceled by the user because the slow model made the suite take about half an hour; the server was stopped. The failure needs investigation (likely Hy4 prompt/memory/cache behavior or a template expectation) but the full suite should not be rerun until performance is fixed.
- No Phase 10 docs, benchmark page, or benchmark run has been completed yet. No commit has been made for the Phase 10 or speed work; modified files are `tools/start.py`, `pyroclast.ps1`, `tools/server_test.py`, `src/hy4/engine.rs`, `src/qwen4/maths.rs` and this plan.
- Speed work already applied in `src/hy4/engine.rs`: added a `Hot` guard that sets `pool.hot(true)` during `process`, `process_chunk`, `prime_draft` and `draft_guesses` (previously workers slept between every layer); removed the first redundant `s.sync()` before the route/latent `copy_d2h` in both decode and prompt chunk paths; moved shared-expert GPU kernels before the CPU routed-expert loop so the GPU computes the shared expert while the CPU runs; reset `profile` stats after the warm-up prepare so `profile` reports per-token CPU and other time. In `src/qwen4/maths.rs` added `expert_one` and called it for single-token decode/nextn experts; it showed no speed gain yet and must be checked against prompt/decode bit parity or reverted.
- Speed findings and next steps are recorded in F13. The immediate next actions are to instrument and cut per-layer GPU/launch/sync overhead, add a VRAM expert cache path using the existing `d_expert1`/`d_expert2` kernels and `Store`/direct-VRAM placement, and optimize single-token CPU expert math; only then finish Phase 10 docs, server test and benchmark. Logs for the optimization runs are `R:/Temp/hy4-profile1.log`, `R:/Temp/hy4-profile-opt1.log`, `R:/Temp/hy4-profile-opt2.log`, `R:/Temp/hy4-opt-build1.log`, `R:/Temp/hy4-opt-build2.log`.

## Phase roll-up

| Phase | Done | Scope                                                  | Rows    |
| ----- | ---- | ------------------------------------------------------ | ------- |
| 1     | [x]  | Tokenizer, chat layout, answer parsing and server arms | 1-20    |
| 2     | [x]  | Geometry, f64 reference, engram hashing and checks     | 21-32   |
| 3     | [x]  | Loader, stores, sizes and expert math                  | 33-49   |
| 4     | [x]  | Decode kernels and kernel harness                      | 50-64   |
| 5     | [x]  | Attention and pooled indexer                           | 65-77   |
| 6     | [x]  | Engine, decode path, commands and short smoke tests    | 78-88   |
| 7     | [x]  | Prompt kernels, long checks, memory and pace           | 89-97   |
| 8     | [x]  | Vision reader, M-RoPE and pictures                     | 98-113  |
| 9     | [x]  | Draft nextn head and limitation handling               | 114-118 |
| 10    | [~]  | Tools, docs, server tests and benchmark                | 119-126 |

## Verification gate

A phase is green only when all of these pass for the touched files, on this PC (Windows 11, RX 7900 XTX, AMD Ryzen 7 5800X3D in this workspace, 96 GB RAM, ROCm SDK at `E:\.venv-rocm10\Lib\site-packages\_rocm_sdk_devel`). The repository owner's Ryzen 9 9950X3D numbers and stored KQ pace constants are from another PC; do not use them to predict this machine's speed. Run each long command once, with its log kept, never filtered in the same invocation.

Build and tests:

```sh
export PYROCLAST_ROCM='E:\.venv-rocm10\Lib\site-packages\_rocm_sdk_devel'
set -o pipefail; cargo build --release 2>&1 | tee R:/Temp/hy4-build.log
set -o pipefail; cargo test --release 2>&1 | tee R:/Temp/hy4-test.log
```

Short and long model runs (the model folder is on `G:`; use the explicit path unless `models/Hy4.1-flash` exists beside the executable):

```sh
target\release\pyroclast.exe hy4-test
target\release\pyroclast.exe check --model G:/Models/Hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf --ctx 16384 --at 60 --n 4
target\release\pyroclast.exe check --model G:/Models/Hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf --ctx 16384 --at 9000 --n 4
tools\run.ps1 "same --model G:/Models/Hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf --at 5000" 150
```

Phase 6 uses the short `--at 60` check and a short `same`; the long `--at 9000` check and `--at 5000` same belong to Phase 7 and Phase 9. For server tests, start one Hy4 server with the explicit model path, run `python tools/server_test.py`, then stop it before any `check` or `same` run. Only one engine may hold VRAM/RAM at a time.

Rules from `AGENTS.md` and corrected additions that every phase must honour:

- After changing a kernel, `llvm-readelf --notes` on the built `.co` for gfx1030, gfx1100 and gfx1200 must show `.vgpr_spill_count: 0` for every new kernel.
- The gfx1100 disassembly of every existing kernel must be the same before and after; new code lives in `kernels/hy4.cpp`, with `build.rs` and `src/hip.rs` changed together. If a shared header such as `eyes.h` or `gemv.h` is changed, compare the existing gfx1100 code objects before and after as well.
- `--features as-rdna2`, `--features as-rdna4` and `--features as-linux`: `hy4-test` and the short `check` must pass. The `as-linux` run also checks the unlocked/Ferry and event hand-over paths.
- Speed is never bought with lower precision or skipped experts; `check` and `same` keep passing after engine changes. `PYROCLAST_LOCK` and `--ram` runs check the page-lock and SSD paths.
- The model is about 90.8 GiB of trunk weights plus the 59 GiB Engram table on the SSD; do not add nextn block 42 to default memory use.
- Before calling a change done: `cargo test --release`, `python tools/server_test.py` against a running Hy4 server, and `tools\run.ps1` with the explicit Hy4 `same` command while the server is stopped.

## Out of scope

- DFly2.1 drafter: it is a separate 0.85B file, absent from the model set, and shares target KV and indexer picks; own plan if the file is added.
- `--kv` low-bit KV formats for this model: f16 only; the sparse layers' latent KV stays f16 and the engine rejects other formats.
- `--kv-spill` for Hy4: latent KV and indexer caches are different blocks from the existing spill types; add it only if a long context on 24 GB needs it.
- Video input and timestamp tokens: Phase 8 covers images only.
- Other Hy4.1 quant files (official INT4, NVFP4, i-quant experts) and the Unbound variants.
- Changelog entries, version bumps and regenerated README charts: the maintainer does these per `AGENTS.md`.
- Real RDNA 2, RDNA 4 and Linux hardware runs: only the test builds run here.
- Refactors of the existing engines to share code with hy4 beyond the small shared-helper and compile-unit bridge in tasks 41-45; their behaviour must not change.
- MTP/nextn beyond the optional Phase 9 scope: DFly2.1 remains out of scope and llama.cpp still has no MTP graph, so block 42 numeric draft outputs remain unverified against an end-to-end reference.
