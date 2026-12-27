# Plan: Hy4.1 flash speed and engine reuse

Status: In Progress
Scope: `src/hy4/engine.rs`, `src/hy4/model.rs`, `src/hy4/graph.rs`, `src/hy4/test.rs` and `kernels/hy4.cpp`; reuse of existing shared code only, with no change to `src/engine.rs`, `src/hip.rs`, `src/store.rs`, `src/mem.rs`, `src/run.rs` or to the files of NemoChonk, Qwen4, Qwen3.8-Flash-Next, DeepSeek or Muse. User-visible: Hy4.1 flash decode and prompt speed and truthful `/stats`, with prompt/decode bit parity and `same` preserved and other models unchanged. Continues the speed work recorded in `docs/plans/hy4-flash.md` F13; Phase 10 of that plan waits for this one.

Legend: `[ ]` = not started, `[~]` = in progress, `[x]` = done. A row is `[x]` only after its tests pass and the phase gate is green.

## Tasks

| #   | Done | Phase | Task                                                                                                                                       | File(s)                                 | Priority |
| --- | ---- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------- | -------- |
| 0   | [x]  | 0     | Restore prompt/decode bit parity: decode experts use `maths::expert` with a single-token slice instead of `expert_one`                     | `src/hy4/engine.rs`                     | High     |
| 1   | [x]  | 1     | Add a host timer breakdown of "other" into launch queueing, sync wait, copy and sampling in `profile`                                      | `src/hy4/engine.rs`                     | High     |
| 2   | [x]  | 1     | Add a `Kernels` struct and constructor that resolves every Hy4 kernel name once in `Engine::new`                                           | `src/hy4/engine.rs`                     | High     |
| 3   | [x]  | 1     | Replace `k.get("...")` in `process` with the pre-resolved handles                                                                          | `src/hy4/engine.rs`                     | High     |
| 4   | [x]  | 1     | Replace `k.get("...")` in `process_chunk` with the pre-resolved handles                                                                    | `src/hy4/engine.rs`                     | High     |
| 5   | [x]  | 1     | Replace `k.get("...")` in `nextn_step` and `draft_guesses` with the pre-resolved handles                                                   | `src/hy4/engine.rs`                     | Medium   |
| 6   | [x]  | 1     | Add reusable decode handoff buffers (`rbytes`, `lat_bytes`, `lat_host`, `moe_out`) to `Engine`                                             | `src/hy4/engine.rs`                     | High     |
| 7   | [x]  | 1     | Replace the per-block `vec!` allocations in `process` MoE with the decode handoff buffers                                                  | `src/hy4/engine.rs`                     | High     |
| 8   | [x]  | 1     | Add reusable chunk handoff buffers (`rbytes`, `lb`, `lat_host`, `outs`, `moe_out`, `groups`) to `Engine`                                   | `src/hy4/engine.rs`                     | Medium   |
| 9   | [x]  | 1     | Replace the per-block `vec!` allocations and `HashMap` grouping in `process_chunk` with the buffers                                        | `src/hy4/engine.rs`                     | Medium   |
| 10  | [x]  | 1     | Add a `hy4-test` bit-identity assertion for `d_sandwich` against `d_rms_norm` then `d_ihc_post`                                            | `src/hy4/test.rs`                       | Medium   |
| 11  | [x]  | 1     | Use `d_sandwich` for attention post-norm plus `ihc_post` in `process`                                                                      | `src/hy4/engine.rs`                     | High     |
| 12  | [x]  | 1     | Use `d_sandwich` for FFN post-norm plus `ihc_post` in `process`                                                                            | `src/hy4/engine.rs`                     | High     |
| 13  | [x]  | 1     | Add a `p_sandwich` kernel taking the per-token post mix with the same arithmetic as `p_ihc_post`                                           | `kernels/hy4.cpp`                       | Medium   |
| 14  | [x]  | 1     | Add a `hy4-test` bit-identity assertion for `p_sandwich` against `d_rms_norm` then `p_ihc_post`                                            | `src/hy4/test.rs`                       | Medium   |
| 15  | [x]  | 1     | Use `p_sandwich` after attention and after FFN in `process_chunk`                                                                          | `src/hy4/engine.rs`                     | Medium   |
| 16  | [x]  | 2     | Include `sample.h` in `kernels/hy4.cpp` and add the `s_*` and top-N kernels to the `Kernels` struct                                        | `kernels/hy4.cpp`, `src/hy4/engine.rs`  | High     |
| 17  | [x]  | 2     | Allocate sampling scratch (red, candidate list, token, host-mapped `Out`) with the `LOGITS` row stride                                     | `src/hy4/engine.rs`                     | High     |
| 18  | [x]  | 2     | Write head logits at row stride `LOGITS` and set rows past `VOCAB` to `-inf` once at start-up                                              | `src/hy4/engine.rs`                     | High     |
| 19  | [x]  | 2     | Add Hy4 `draw` and `drawn` using `s_max`, `s_sum`, `s_gum`, `s_pick` and the top-N kernels                                                 | `src/hy4/engine.rs`                     | High     |
| 20  | [x]  | 2     | Add a GPU-draw token path to `generate` for answers without rules and without penalties                                                    | `src/hy4/engine.rs`                     | High     |
| 21  | [x]  | 2     | Keep the host `pick` path for rules, non-default penalties, `feed`, `prefill_logits` and `logits`                                          | `src/hy4/engine.rs`                     | Medium   |
| 22  | [x]  | 2     | Drop the full-logits D2H copy and host sort from the generated-token path when GPU draw is active                                          | `src/hy4/engine.rs`                     | High     |
| 23  | [x]  | 2     | Extend `verify_sampler` to compare GPU-drawn tokens with host `pick` on the same logits in four modes                                      | `src/hy4/engine.rs`                     | Medium   |
| 24  | [x]  | 3     | Compute the expert arena from `total - reserve - m.vram - own_vram` as the shared engine does                                              | `src/hy4/engine.rs`                     | High     |
| 25  | [x]  | 3     | Add a staging buffer and stream in `hy4/model.rs` and pass them to `Store::loaded` for `direct` slots                                      | `src/hy4/model.rs`                      | High     |
| 26  | [x]  | 3     | Choose the initial `direct` VRAM expert slots at load, class-aware and hottest first, and pass them to `load_experts`                      | `src/hy4/engine.rs`                     | High     |
| 27  | [x]  | 3     | Add per-expert heat counters updated per token from `route.ids`                                                                            | `src/hy4/engine.rs`                     | High     |
| 28  | [x]  | 3     | Replace the coldest slot with a hotter RAM expert at `prepare` boundaries using a copy stream                                              | `src/hy4/engine.rs`                     | High     |
| 29  | [x]  | 3     | Add the `d_experts1` batched gate/up kernel taking KX expert slot pointers                                                                 | `kernels/hy4.cpp`                       | High     |
| 30  | [x]  | 3     | Add the `d_experts2` batched down kernel for Q4_K and Q6_K kinds                                                                           | `kernels/hy4.cpp`                       | High     |
| 31  | [x]  | 3     | Add the `d_mix` weighted-sum kernel in fixed order 0..KX-1                                                                                 | `kernels/hy4.cpp`                       | Medium   |
| 32  | [x]  | 3     | Add `p_experts1` and `p_experts2` prompt kernels for up to VT tokens per expert                                                            | `kernels/hy4.cpp`                       | High     |
| 33  | [x]  | 3     | Add `hy4-test` cases for `d_experts1`, `d_experts2`, `p_experts1`, `p_experts2` and `d_mix` against CPU `maths::expert` and d/p bit parity | `src/hy4/test.rs`                       | High     |
| 34  | [x]  | 3     | Route each routed expert in `process` to GPU when its slot is in VRAM, else CPU                                                            | `src/hy4/engine.rs`                     | High     |
| 35  | [x]  | 3     | Route each routed expert in `process_chunk` with the same per-expert rule using `p_experts*`                                               | `src/hy4/engine.rs`                     | High     |
| 36  | [x]  | 3     | Fill `vram_experts()`, `cold`, `reads` and `swaps` from the real slot state                                                                | `src/hy4/engine.rs`                     | Medium   |
| 37  | [x]  | 3     | Print arena bytes and slot count in `Engine::new`                                                                                          | `src/hy4/engine.rs`                     | Low      |
| 38  | [ ]  | 4     | Switch Hy4 `Store` to `Store::sized` page-locked places and keep a `Ferry` bounce path for the unlocked tail                               | `src/hy4/model.rs`, `src/hy4/engine.rs` | High     |
| 39  | [ ]  | 4     | Add `d_experts1_both` and `d_experts2_both` reading a VRAM slot or a page-locked RAM place (FROM_RAM marker)                               | `kernels/hy4.cpp`                       | High     |
| 40  | [ ]  | 4     | Add `p_experts1_both` and `p_experts2_both` prompt variants with the same per-token bits                                                   | `kernels/hy4.cpp`                       | High     |
| 41  | [ ]  | 4     | Measure CPU and PCIe microseconds per expert and store the timing constants for the split                                                  | `src/hy4/engine.rs`                     | Medium   |
| 42  | [ ]  | 4     | Split each token's non-VRAM experts between CPU and GPU with a per-token rule like `d_route_share`                                         | `src/hy4/engine.rs`                     | High     |
| 43  | [ ]  | 4     | Implement `share_test` for Hy4 (RAM vs VRAM bits, split rule)                                                                              | `src/hy4/engine.rs`                     | Medium   |
| 44  | [ ]  | 5     | Measure nextn prime and guess cost per token and report the acceptance rate                                                                | `src/hy4/engine.rs`                     | Medium   |
| 45  | [ ]  | 5     | Batch `prime_draft` over prompt chunks without one `nextn_step` sync per prompt token                                                      | `src/hy4/engine.rs`                     | High     |
| 46  | [ ]  | 5     | Run the nextn block's Q8 routed experts on the GPU path                                                                                    | `src/hy4/engine.rs`, `kernels/hy4.cpp`  | High     |
| 47  | [ ]  | 5     | Draw draft guesses on the GPU and copy only the guess ids                                                                                  | `src/hy4/engine.rs`                     | Medium   |
| 48  | [ ]  | 5     | Verify `same --draft on` equals the control text at temperatures 0, 0.7 and 1                                                              | `src/hy4/engine.rs`                     | High     |
| 49  | [ ]  | 5     | Measure decode tok/s with and without `--draft on` at a short and a long context and record the page                                       | `docs/bench-results/`                   | Medium   |
| 50  | [ ]  | 5     | Point F13 and Phase 10 of `hy4-flash.md` at this plan and record the final measurements there                                              | `docs/plans/hy4-flash.md`               | Low      |

| Phase | Done | Scope                                                          | Rows  |
| ----- | ---- | -------------------------------------------------------------- | ----- |
| 0     | [x]  | Restore prompt/decode parity                                   | 0     |
| 1     | [x]  | Host and launch overhead, no numeric change                    | 1-15  |
| 2     | [x]  | GPU sampling from `kernels/sample.h`                           | 16-23 |
| 3     | [x]  | VRAM expert arena and batched GPU routed-expert kernels        | 24-37 |
| 4     | [ ]  | GPU reads RAM experts over PCIe with a per-token CPU/GPU split | 38-43 |
| 5     | [ ]  | Amortize expert reads across tokens with a fast nextn draft    | 44-50 |

## Context

Hy4.1 flash currently runs at 182.3 ms per token, about 5.5 tok/s, in `R:/Temp/hy4-profile-opt2.log` (0.6.1, RX 7900 XTX 24 GiB, Ryzen 7 5800X3D 8 cores, AVX2, 16 threads, explicit model path, context 4096).
That log reports 7.16 GiB of weights in VRAM, 85.3 GiB of experts in unlocked RAM, 0 of 20,992 experts in VRAM and a 5.00 GiB reserve.
`profile` splits the token into 111.11 ms of CPU routed experts and 71.14 ms of "other", and `R:/Temp/hy4-profile-pace.log` reports 122.94 us per expert with one token.
At the start of execution, commit `fe32cf9` failed `check`: its experimental `expert_one` decode path was not bit-identical to the multi-token `maths::expert` of prompt chunks (mean KL 0.000374, worst 0.001460).
Phase 0 restores `maths::expert` for the single-token slice; `check --at 60 --n 4` returns to mean KL 0.000000 with all token counts 2..16 bit-identical, and the sampler drawing tokens match the pre-merge baseline.
Phase 1 `profile` at context 4096 measures 186.2 ms per token: CPU experts 124.99 ms, other 61.17 ms (was 71.14 ms); host breakdown launch 0.99 ms, copy 51.41 ms, sync 7.00 ms, host sampling 3.61 ms.

The geometry in `src/hy4/model.rs:13-52` gives 41 MoE blocks with 16 experts each, so one token evaluates 656 experts.
Each routed expert holds Q4_K gate and up matrices of 2,727,648 bytes and a down matrix of 1,363,824 bytes (Q4_K, 22 layers) or 1,953,792 bytes (Q6_K, 19 layers), an average of 4.37 MB, so the CPU reads about 2.86 GB of expert weights per token at roughly 26 GB/s.
The CPU expert phase is therefore memory-bandwidth bound, and `expert_one` in `src/qwen4/maths.rs:25-29` already showed no gain in the existing speed notes.

The 71.14 ms "other" is dominated by host work, not GPU arithmetic.
Counting the launch sites in `src/hy4/engine.rs:487-681` gives 26 launches for an SWA block and 37 for a sparse block, plus 3 launches on each of the 4 Engram blocks, about 1,240 launches per token.
Every launch calls `k.get("...")` (`src/hy4/engine.rs` has 140 such sites), and `Module::get` in `src/hip.rs:403-408` builds a `CString` and calls `hipModuleGetFunction` on every call.
The shared engine resolves all kernel handles once in `Kernels::new` (`src/engine.rs:62`, `src/engine.rs:485`).
A standalone Rust benchmark of the same `pick` code (`src/hy4/engine.rs:1084-1104`) on this PC measured 3.8 ms per token at Hy4's default sampling (temp 0.9, top_p 1.0, min_p 0.0 from the Hy4 branch in `src/main.rs`), on top of the 483 KB logits copy in `src/hy4/engine.rs:656-659`.

The GPU side is small by comparison: `attn_gate` and `attn_output` are each `[16384, 3072]` Q8 on the 30 SWA layers (53.5 MB each) and `[8192, 3072]` on the 12 sparse layers (26.7 MB each), about 3.85 GB of weight reads per token for those two matrices alone, which is a few milliseconds at VRAM bandwidth.

How the other models use the engine:

| Model                                  | Engine                                                                                                                                                                               | Expert placement                                                                                                                      | GPU expert launch                                                                                                                               | Sampling                                                                                                                          |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| NemoChonk, Qwen4, Flash-Next, DeepSeek | shared `src/engine.rs` included by each `mod.rs` (`src/qwen4/mod.rs:21-24`, `src/nemochonk/mod.rs:10-13`, `src/deepseek/mod.rs:13-16`, `src/flash/mod.rs:14-19`) plus own `graph.rs` | VRAM arena of expert slots, heat and prior cache, async swaps, CPU service thread (`src/engine.rs:507-575`, `src/engine.rs:994-1114`) | one launch per layer for all KX experts over a route table (`src/qwen4/graph.rs:2263-2274`), VRAM or page-locked RAM via `d_ffn1_both`          | GPU `kernels/sample.h` kernels via `draw`/`drawn` (`src/engine.rs:1179-1238`), host `redraw` fallback (`src/engine.rs:1458-1470`) |
| Muse                                   | own `src/muse/engine.rs`                                                                                                                                                             | dense, whole model in VRAM                                                                                                            | none                                                                                                                                            | own                                                                                                                               |
| Hy4                                    | own `src/hy4/engine.rs`                                                                                                                                                              | all experts in unlocked RAM, `direct` all zero (`src/hy4/engine.rs:207`), `vram_experts() == 0` (`src/hy4/engine.rs:1333`)            | `d_expert1` and `d_expert2` exist and pass `hy4-test` (`kernels/hy4.cpp:455-477`, `src/hy4/test.rs:430-435`) but the engine never launches them | host `pick` sorting 120,832 logits per token (`src/hy4/engine.rs:1084-1104`)                                                      |

Reusable pieces, all read-only reuse with no edit to the shared files:

- The `Kernels` pattern (`src/engine.rs:62`), copied into `hy4/engine.rs`.
- `Store::sized` page-locked places and `Store::sized_unlocked` with `direct` slots and staging through `Store::loaded` (`src/store.rs:103-112`, `src/store.rs:172-192`); `for_gpu()` and `is_locked()` (`src/store.rs:153-159`); slot ops `take`, `give_back`, `put`, `release`, `evict` (`src/store.rs:146-204`).
- The staging pattern for `direct` experts in `src/qwen4/model.rs:371-377` and `src/qwen4/model.rs:566`; the arena formula in `src/engine.rs:507-530`; the `alone` and `first` slot selection in `src/engine.rs:530-575`.
- `hip::Ferry` for copies from unlocked RAM (`src/hip.rs:288-308`), `Event` and `Relay` with `hand_over` and `wait_event` (`src/hip.rs:312-375`), and `mem::lock` with `ENGINE_PINS` (`src/mem.rs:32`, `src/mem.rs:68-79`).
- `kernels/sample.h` GPU sampling (`kernels/sample.h:245-378`) and the Top-N kernels (`kernels/sample.h:9-224`); `sample.h` includes `gemv.h`, which `kernels/hy4.cpp` already includes, and none of its symbols collide with `hy4.cpp`.
- `d_route_share` and `d_ffn1_both` as the template for the per-token CPU/GPU split and mixed VRAM/RAM expert reads (`kernels/qwen4.cpp:1304-1346`, `src/qwen4/graph.rs:2263-2274`).
- `d_sandwich` already exists in `kernels/hy4.cpp:47-67` and is tested in `src/hy4/test.rs:131-139` but is unused by the engine.

## Findings

### F1 Kernel handles are resolved on every launch

**Problem** `Engine::process` and `Engine::process_chunk` hold a `Module` and call `k.get("name")` at every launch site, 140 sites in `src/hy4/engine.rs`, about 1,240 launches per token.
`Module::get` allocates a `CString` and calls `hipModuleGetFunction` (`src/hip.rs:403-408`), where the shared engine does this once per engine creation (`src/engine.rs:62`, `src/engine.rs:485`).

**Fix** Add a `Kernels` struct and constructor in `src/hy4/engine.rs` that resolves every Hy4 kernel name once in `Engine::new`, and replace every `k.get("...")` call with `k.name` (same pattern as `kernels!` in `src/engine.rs:62`).

**Tests** `cargo test --release` and `hy4-test` stay green; `profile` shows the "other" time drop; the `profile` host-timer breakdown added in task 1 separates lookup time from launch and sync time.

### F2 Per-block heap allocations and copies in the token loops

**Problem** Each MoE block in `process` allocates `rbytes` (128 B), `lat_bytes` (6 KB), `outs` (96 KB zeroed) and `moe_out` (6 KB) (`src/hy4/engine.rs:596-629`), 41 times per token.
`process_chunk` allocates per block as well, including 1.5 MB `outs` and a `HashMap` for expert grouping (`src/hy4/engine.rs:815-847`), and `lat_host` conversion loops run per block in both paths.

**Fix** Add reusable `Vec` buffers on `Engine` (or `Scratch`) for the decode and chunk handoffs and replace the `HashMap` with a reusable sorted list of `(expert id, slots)` pairs so the order is deterministic.

**Tests** `check` reports `both paths` identical for every tokens-per-pass count 2 through 16 (`both_paths`, `src/main.rs:531-548`); `same` gives the same texts; `profile` shows lower host time.

### F3 The fused sandwich kernel is unused

**Problem** `d_sandwich` fuses the post norm and `ihc_post` (`kernels/hy4.cpp:47-67`) and is checked in `hy4-test` (`src/hy4/test.rs:131-139`), but the engine launches `d_rms_norm` followed by `d_ihc_post` in decode (`src/hy4/engine.rs:578-579`, `src/hy4/engine.rs:642-643`) and `d_rms_norm` followed by `p_ihc_post` in chunks (`src/hy4/engine.rs:799-800`, `src/hy4/engine.rs:864-865`).
That is 4 avoidable launches per block and about 164 per decode token.

**Fix** Verify `d_sandwich` is bit-identical to `d_rms_norm` then `d_ihc_post` and wire it in decode with `post: sc.mix1 + 16` and `post: sc.mix2 + 16`; for chunks, add `p_sandwich` taking the per-token `mix` buffer with the same arithmetic as `p_ihc_post`, then use it in `process_chunk`.

**Tests** Add bit-identity assertions in `src/hy4/test.rs` for `d_sandwich` and `p_sandwich` against the two-kernel sequence; `check` and `same` stay green.

### F4 Host sampling copies full logits and sorts the vocabulary each token

**Problem** `generate` copies the full 120,832-float logits row to the host (`src/hy4/engine.rs:656-659`) and `pick` sorts all entries per token (`src/hy4/engine.rs:1084-1104`); a standalone reproduction of the same function measured 3.83 ms per token at Hy4 defaults on this CPU.
The shared engine draws on the GPU through `kernels/sample.h` (`src/engine.rs:1179-1238`), copies only the drawn token and falls back to `redraw` when rules forbid the token or the nucleus overflows 2,048 candidates (`src/engine.rs:1458-1470`).

**Fix** Include `sample.h` in `kernels/hy4.cpp`, add `s_max`, `s_sum`, `s_gum`, `s_pick` and the Top-N kernels to the `Kernels` struct, allocate the scratch with the `LOGITS` row stride (262144 floats, `src/qwen4/graph.rs:35`) and a host-mapped `Out`, and copy the `draw`/`drawn` pattern for Hy4.
Keep the host `pick` path for answers with rules or non-default penalties, and for `feed`, `prefill_logits` and `logits` callbacks.

**Tests** Extend `verify_sampler` (`src/hy4/engine.rs:1338`) to compare GPU-drawn tokens with host `pick` on the same logits for the four modes (nucleus, top 40, greedy, all); `check` and `same` stay green.

### F5 All routed experts run on the CPU while GPU kernels sit unused

**Problem** `Engine::new` passes `vec![0; all]` as `direct` (`src/hy4/engine.rs:207`) and `load_experts` builds `Store::sized_unlocked` (`src/hy4/model.rs:485-507`), so `vram_experts()` returns 0 (`src/hy4/engine.rs:1333`) and `lookups`, `cold` and `reads` all report the same count (`src/hy4/engine.rs:672-678`).
The 656 expert evaluations per token take 111.11 ms at about 26 GB/s.
The batched GPU kernels for this layout do not exist yet: `d_expert1` and `d_expert2` are decode-only and launch one expert (`kernels/hy4.cpp:455-477`), and the shared engine's `d_ffn1`/`d_ffn2` use a route table for all KX experts in one launch (`src/qwen4/graph.rs:2263-2274`).
The RAM expert layout already matches the tiled layout the kernels read (`src/hy4/model.rs:820-826`, `src/hy4/model.rs:959-976`, `src/hy4/test.rs:396-412`).

**Fix** Allocate an expert arena from `total - reserve - m.vram - own_vram` like `src/engine.rs:507-530`; with the logged 24 GiB card, 7.16 GiB weights and 5.00 GiB reserve that leaves roughly 8.3 GiB, about 2,000 slots of 4.37 MB average, about 10% of 20,992 experts (estimate; the engine prints the exact figure).
Place the hottest experts in VRAM at load through `direct` and a `Store::loaded` staging buffer (task 25, pattern from `src/qwen4/model.rs:371-377`), track per-expert heat per token, and move hot experts into free slots at `prepare` boundaries with `copy_h2d` or `Ferry` (both VRAM and page-locked RAM are read by the same kernel and produce identical bits, as Qwen4's `share_test` verifies at `src/qwen4/graph.rs:2375-2390`).
Add `d_experts1`, `d_experts2` (grid covering KX, expert pointers in args or a route buffer) and `d_mix` for decode, and `p_experts1`/`p_experts2` for chunks so the prompt and decode paths compute the same bits for the same expert.
Route by expert slot membership; keep the CPU path for the rest.

**Tests** `hy4-test` cases for `d_experts1`, `d_experts2`, `p_experts1`, `p_experts2`, `d_mix` against CPU `maths::expert` and decode/prompt bit parity; `check` all tokens-per-pass counts; `same`; `/stats` shows `vram_experts` greater than 0 and honest `cold`/`reads`/`swaps`; `profile` shows the CPU expert fall.

### F6 GPU can share the RAM experts over PCIe

**Problem** The experts total 85.3 GiB, more than the 76 GiB Windows page-lock limit on a 96 GB PC, but most of them can be page-locked.
`Store::sized` locks as much as Windows allows (`src/store.rs:103-112`, `src/mem.rs:68-79`), `for_gpu()` and `is_locked()` expose the device view (`src/store.rs:153-159`), and `Ferry` copies from the unlocked tail (`src/hip.rs:288-308`).
The shared engine splits non-VRAM experts between CPU and GPU by a per-token rule and measures both speeds (`d_route_share`, `kernels/qwen4.cpp:1304-1346`; `d_ffn1_both`, `src/qwen4/graph.rs:2263-2274`).

**Fix** Switch Hy4 to `Store::sized`, add `d_experts1_both` and `d_experts2_both` (and prompt twins) that read a VRAM slot or a page-locked RAM place marked `FROM_RAM`, measure `cpu` and `gpu` microseconds per expert, and split each token's non-VRAM experts by the same rule as `d_route_share`; keep the unlocked tail on the CPU side.

**Tests** `share-test` for Hy4 (RAM vs VRAM bits and split rule); `PYROCLAST_LOCK` run; `check` and `same` stay green; `profile` shows the split.

### F7 The nextn draft path is slower than the control

**Problem** `prime_draft` calls `nextn_step` for every prompt token (`src/hy4/engine.rs:444-455`), and each `nextn_step` runs a full block with a stream sync and 16 CPU experts (`src/hy4/engine.rs:327-441`).
`same --draft on` measured 3 to 4 tok/s against 5 tok/s for the control (`docs/plans/hy4-flash.md` Phase 9 verification).
Because `--draft on` is opt-in this does not affect the default 5.5 tok/s, but it blocks the only path past the single-token CPU/PCIe bandwidth ceiling.

**Fix** Batch `prime_draft` over prompt chunks without a per-token sync, run the nextn Q8 routed experts on the GPU path, and draw guesses on the GPU, copying only guess ids.

**Tests** `same --draft on` equals the control at temperatures 0, 0.7 and 1; `hy4-test` unchanged unless the nextn experts get a new kernel; benchmark page with and without `--draft on`.

### F8 Stats and `share_test` do not reflect the engine

**Problem** `vram_experts()` returns 0, `pcie()` returns 0.0 (`src/hy4/engine.rs:1330-1333`), `cold` and `reads` are set equal to every lookup (`src/hy4/engine.rs:672-678`), and the default `share_test` says "this model keeps no experts in RAM" (`src/run.rs:108`) although Hy4 keeps all of them in RAM.
The `/stats` page and `share-test` therefore misreport the model.

**Fix** Report slot state in `stats` after Phase 3, and implement `share_test` after Phase 4.

**Tests** `/stats` and `share-test` output match the actual slot state and RAM contents.

## Verification gate

One engine holds VRAM at a time; run `check`, `same`, `profile`, `bench` and `hy4-test` only while the server is stopped.
Commands run once each with `set -o pipefail` and a log file under `R:/Temp`, never filtered in the same invocation.

Build and test on the workspace PC (Windows 11, RX 7900 XTX 24 GiB, Ryzen 7 5800X3D, 96 GB RAM):

```sh
export PYROCLAST_ROCM='E:\.venv-rocm10\Lib\site-packages\_rocm_sdk_devel'
set -o pipefail; cargo build --release 2>&1 | tee R:/Temp/hy4-speed-build.log
set -o pipefail; cargo test --release 2>&1 | tee R:/Temp/hy4-speed-test.log
target\release\pyroclast.exe hy4-test
target\release\pyroclast.exe profile --model G:/Models/Hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf --ctx 4096
target\release\pyroclast.exe check --model G:/Models/Hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf --ctx 16384 --at 60 --n 4
target\release\pyroclast.exe check --model G:/Models/Hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf --ctx 16384 --at 9000 --n 4
tools\run.ps1 "same --model G:/Models/Hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf --at 5000" 150
```

Per-phase gates:

- Every phase: `cargo test --release`, `hy4-test`, the short `check` at `--at 60 --n 4` with "both paths" yes for every tokens-per-pass count 2..16, and a saved `profile` log under `R:/Temp`.
- Phases 1 and 2: same texts as before the phase for the short `same` run, since neither phase may change numeric results.
- Phases 3, 4 and 5: the long `check` at `--at 9000 --n 4` and the long `same --at 5000`; `share-test` after Phase 4; `same --draft on` after Phase 5; a `PYROCLAST_LOCK` run after Phase 4.
- Any phase touching `kernels/hy4.cpp`: `llvm-readelf --notes` on the built `.co` for gfx1030, gfx1100 and gfx1200 shows `.vgpr_spill_count: 0` for every new or changed Hy4 kernel; the gfx1100 disassembly of every existing kernel is unchanged, and every non-Hy4 gfx1100 code object has the same hash as before the phase; `--features as-rdna2`, `--features as-rdna4` and `--features as-linux` pass `hy4-test` and the short `check`.
- After Phase 5: `python tools/server_test.py` against a running Hy4 server with the explicit model path, then stop the server before any `check` or `same` run.
- Speed is never bought with lower precision or skipped experts; `check` and `same` stay green after every phase.

## Out of scope

- Low-bit KV for Hy4 (`--kv int8`, `k6v4`, `q4_0`, `nvfp4`): f16 stays the only mode and the engine keeps rejecting others.
- `--kv-spill`, `--slots` greater than 1 and `--ple` for Hy4: each needs its own design; the engine keeps rejecting them.
- Any change to `src/engine.rs`, `src/hip.rs`, `src/store.rs`, `src/mem.rs`, `src/run.rs` or the files of NemoChonk, Qwen4, Qwen3.8-Flash-Next, DeepSeek and Muse, including moving shared helpers: only existing public functions and patterns are reused.
- A `Service` thread for cold experts: a single token cannot pass its own layer before its experts finish, so it does not help single-token speed; revisit only with multi-chat.
- Other Hy4.1 quant files, the DFly2.1 drafter and video input: unchanged from `docs/plans/hy4-flash.md`.
- Phase 10 of `docs/plans/hy4-flash.md` (docs, server test, benchmark page) and the changelog or version work: they wait for this plan and are then owned there.
- Real RDNA 2, RDNA 4 and Linux hardware runs: only test builds run on this PC.
