# NemoChonk 0.7.4 prefill optimizations

Date: 2026-12-31

Tree: branch `nemochonk-prefill-074`, base tag `v0.7.4` (`cdb2e01`)

## Result

Production sources are clean and buildable. This branch keeps four lossless prefill changes on top of clean 0.7.4:

- `kernels/idxtiles.h`: tiled indexer (`p_idx_tiles`, `p_idx_tiles_l`). Each 256-thread group stages 32 tokens of f16 queries in LDS and handles 256 keys in two passes, instead of loading the queries again for each 16 keys. Exact-byte `spill-test` cases cover split/stride/batch layouts and both streaming and whole-VRAM layouts.
- `kernels/gemm.h`: MX4C `gemm_ahead` uses a 4-way row split and XOR-swizzled LDS columns. `p_expert2_wide_ahead` goes from 256 VGPR with 6 spills to 255 VGPR with 0 spills; `p_gemm_ahead` stays 250 VGPR with 0 spills.
- `kernels/attend.h`: `a_val`/`c_val` compute all 16 heads of a chunk in one wave. Each value row is read once instead of four times; each head still adds its keys in the same order.
- `kernels/sample.h`: `top_row_wg<N, WG>` spreads balanced 16-value blocks over all threads. `t_row` uses 256 threads for small batches, `t_row_more` uses 1024 threads up to row 36000, and `t_row_many` uses 512 threads above that. `top_row<N>` keeps other models compatible. Lists stay sorted by index with the same tie rule.
- `src/nemochonk/graph.rs`: production launches for the above, token-count-aware `search_keys(n, t)` caps (32 for one token, 64 up to four, 128 for five or more; 16 minimum), exact-byte `spill-test` cases, and matching `tiles-test`/`kv-test` grids.

The benchmark and tests use the standard NemoChonk, Qwen4 and Muse gfx1100 build. A default build with all gfx1100 kernel variants also compiles clean (`build-full-variants-pr.log`). All kernel code builds without new warnings (the build has the two existing baseline warnings).

## Build and tests

Commands use `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 PYROCLAST_KERNELS=nemochonk,qwen4,muse CARGO_TARGET_DIR=/home/nicky/Desktop/LocalAI/target-074-exp cargo ...`.

| Check | Result | Log |
|---|---|---|
| Release build, gfx1100 (nemochonk, qwen4, muse) | PASS (exit 0) | `build-pr.log` |
| Full release build, gfx1100, all kernel variants | PASS (exit 0, 2m53s, two existing baseline warnings) | `build-full-variants-pr.log` |
| `cargo test --release --offline` | PASS: 342 passed, 0 failed, 26 ignored | `cargo-test-pr.log` |
| `pyroclast tiles-test` | PASS (exit 0); includes MX4C expert2 reading-ahead vs plain bit-exact check over 7 full/partial group layouts | `tiles-test-pr.log` |
| Full-variant register check | all changed kernels 0 VGPR spills across gfx1100 variant modules | `full-variants-spills-pr.log` |
| `pyroclast spill-test` | PASS all 6 suites: NemoChonk, Qwen4 f16/nvfp4/q4_0/int8, Muse (exit 0) | `spill-test-pr.log` |
| `pyroclast any-test` | PASS (exit 0), all expert formats for writing and prompts against f64 | `any-test-pr.log` |
| `pyroclast iq-test` | PASS (exit 0), NemoChonk i-quant and mixed-format experts | `iq-test-pr.log` |
| `pyroclast chats-test` | PASS (exit 0), batch-chat kernels bit-identical to per-chat launches | `chats-test-pr.log` |
| `pyroclast kv-test` | PASS NemoChonk int8/k6v4/q4_0, Muse int8/k6v4/q4_0, kvq.rs bytes (exit 0) | `kv-test-pr.log` |
| `check --at 5000 --n 12 --park 0 --text long-text.txt` | exit 0, best token 12/12, mean KL 0.000075 / worst 0.000422, passes 2..8 bit-identical, indexer list matches sort | `check-pr.log` |
| Indexer exact bytes in `spill-test` | all `new=old repeat=same` for `p_idx_tiles` and `p_idx_tiles_l` stream/whole | `spill-test-pr.log` |
| `same --at 5000 --n 150 --text long-text.txt` | exit 0, 150/150 control and guessed identical at temperatures 0, 0.7 and 1 | `same-pr.log` |
| `tools/server_test.py` against `serve --ctx 131072 --reserve 3 --port 8083,8082` | exit 0, `ALL CHECKS PASSED` | `server-pr.log`, `server-test-pr.log` |
| Saved tokens vs base, recorded final run, round 0 | `cmp` exit 0, sha256 `97266e8f2eb38faf97f05ade27cdb21655627318d620ee2e4500bbcd98a0b784` | `tokens-base.txt.0`, `tokens-final-noadvanced.txt.0` |
| Saved tokens vs base, recorded final run, round 1 | `cmp` exit 0, sha256 `0f17ce00b3f5f0e78255bf71df8e8e4d162e6c4cce6ef310fc9dcb338a21ee90` | `tokens-base.txt.1`, `tokens-final-noadvanced.txt.1` |
| Saved tokens, fresh confirmation, round 0 | `cmp` exit 0, same sha256 `97266e8f...` | `tokens-base.txt.0`, `tokens-pr.txt.0` |
| Saved tokens, fresh confirmation, round 1 | known alternate near-tie token, sha256 `76094b5a...`; see note below | `tokens-base.txt.1`, `tokens-pr.txt.1` |

Register and spill notes from `llvm-readelf --notes` (`nemochonk-notes-base.txt` vs `nemochonk-notes-final.txt`):

| Kernel | Clean 0.7.4 base | This branch |
|---|---:|---:|
| `p_expert2_wide_ahead` | 256 VGPR / 6 spills | 255 VGPR / 0 spills |
| `p_idx_tiles` | 256 VGPR / 0 spills | 230 VGPR / 0 spills |
| `p_idx_tiles_l` | 256 VGPR / 0 spills | 230 VGPR / 0 spills |
| `a_val` | 43 VGPR / 0 spills | 139 VGPR / 0 spills |
| `t_row` | 76 VGPR / 0 spills | 76 VGPR / 0 spills |
| `t_row_more` / `t_row_many` | not in base | 77/0, 76/0 |
| `p_gemm_ahead` | 250 VGPR / 0 spills | 250 VGPR / 0 spills |
| `p_expert1_wide` | 235 VGPR / 0 spills | 235 VGPR / 0 spills |

No new hot-kernel spills were introduced. Every changed kernel also has 0 VGPR spills in every full gfx1100 variant module (`full-variants-spills-pr.log`; `build-full-variants-pr.log` covers the build of NemoChonk standard/ANY/IQ/M, Qwen4 variants, Qwen3.8-Flash-Next, Muse, DeepSeek and Gemma). `any-test`, `iq-test` and `chats-test` were run on the full-variant binary; the other checks use the standard build. Existing base spills in untouched kernels stay as they were (for example `d_router_t6` 256 VGPR / 11 spills).

### Exactness note

Full-model logits are not byte-deterministic even on clean 0.7.4. The prior pass measured base run-to-run max absolute difference 1.49 prefill / 2.73 decode; base vs production differed by max 0.320 / mean 0.0398. In the recorded final production A/B run, saved tokens matched the clean base byte-for-byte in both rounds (`tokens-final-noadvanced.txt.*`). A fresh confirmation run on the rebuilt current tree (`bench-prod-pr.log`) matched round 0 and produced the known alternate near-tie token at line 71 in round 1 (`76094b5a...`). The same alternate appears in the timing-variant hugepage, copy and swap runs, and the clean base itself has non-deterministic logits. The deterministic exactness checks are the byte-exact kernel `spill-test` cases, `tiles-test` list and MX4C reading-ahead comparisons, and `same` (150/150 identical).

## Indexer isolation (earlier 0.7.2 alternating run)

The tiled indexer was first isolated on clean 0.7.2 before the 0.7.4 engine updates. Fixed-text full benchmark, same settings, two rounds each (`indexer-bench-base-072.log`, `indexer-bench-only-072.log`):

| Build | Read round 1 | Read round 2 | Read avg | Decode avg |
|---|---:|---:|---:|---:|
| Clean 0.7.2 | 4723 tok/s | 4704 tok/s | 4713.5 tok/s | 189.7 tok/s |
| Tiled indexer only | 4799 tok/s | 4777 tok/s | 4788.0 tok/s | 190.1 tok/s |
| Delta | +76 (+1.61%) | +73 (+1.55%) | **+74.5 (+1.58%)** | +0.4 (flat) |

Prefill improves in both rounds; decode is flat within variance. The production-shape exact-byte `spill-test` log is `indexer-spill-production-shapes.log`; `tiles-test` base and indexer logs are `indexer-tiles-test-base.log` and `indexer-tiles-test-idx.log`. The full uncommitted 0.7.2 logits files are not included.

## Full stamped benchmark

Command:

```
PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_STAMPS=1 <pyroclast> bench \
  --model NemoChonk-...-00001-of-00002.gguf --draft mtp-NemoChonk-...-MXFP4.gguf \
  --ctx 524288 --reserve 4 --chunk 32768 --text long-text.txt \
  --pp 131072 --tg 256 --rounds 2 --temp 0 --seed 1 --save <prefix>
```

Clean base and recorded production runs:

| Run | Read round 1 | Read round 2 | Read avg | vs clean 0.7.4 two-round base 4762.5 | Decode round 1 | Decode round 2 | Decode avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean 0.7.4 base, two-round run (`bench-base.log`) | 4773 | 4752 | 4762.5 | — | 186.7 | 187.1 | 186.9 |
| Clean 0.7.4 base, four alternating rounds (`bench-ab-mx4c.log`) | 4772, 4753, 4754, 4738 | — | mean 4754.25 | — | 186.8, 186.6, 185.6, 194.1 | — | mean 188.3 |
| Recorded final production (`bench-prod-final-noexpert1-stamps.log`) | 4883 | 4858 | **4870.5** | **+2.27%** | 184.5 | 192.5 | **188.5** |
| Fresh confirmation (`bench-prod-pr.log`) | 4895 | 4873 | **4884.0** | **+2.55%** | 187.4 | 192.7 | **190.1** |

Across all six clean base prefill rounds (range 4738-4773 tok/s, mean 4757.0; decode mean 187.8), every production prefill round (4858-4895 tok/s) is above every base round. The percentage column uses the two-round clean base from `bench-base.log` for a direct same-session comparison. Decode is flat within run-to-run variance: no decode speedup or regression is claimed; the decode experiments from this date are in `../2026-12-31-nemochonk-exp-074-decode/README.md`.

### Per-change evidence

- Tiled indexer: +1.58% prefill in the alternating 0.7.2 A/B above, both rounds faster; byte-exact on all production shapes; 256 -> 230 VGPR, 0 spills.
- MX4C expert2 4-way split with XOR swizzle: clean base vs exp2 alternating A/B on 0.7.4, four rounds each: base 4772, 4753, 4754, 4738 tok/s (mean 4754.25), exp2 4871, 4854, 4874, 4856 tok/s (mean 4863.75), **+2.30%** combined with the indexer (~+0.7% incremental); removes 6 VGPR spills.
- `a_val` all-16-heads: `profile-stamps-exp2-mx4c.log` vs `profile-stamps-exp3-aval.log`, `attention, softmax and values` stamp sum over the four chunks 1655.6 -> 1495.5 ms (-9.7%); chunk 2 418.4 -> 374.3 ms (-10.5%); lower in every chunk. Kept.
- Balanced wide `t_row`: search stamp sum over four chunks 2387.9 -> 2325.7 ms (round 1) and 2398.0 -> 2336.7 ms (round 2), about -2.6%; `tiles-test` shows the same lists and faster one-launch rows at large batch sizes (for example 262144 keys, 32 rows: 0.596 -> 0.270 ms). Kept.
- `p_expert1_wide_ahead`: reverted. Its microbench was faster, but the full-pipeline A/B showed no real win: experts stamp totals 8129.7 ms with it vs 8130.3 and 8135.6 ms without across 8 chunks (0.01-0.07%, within noise), and read averaged 4878 tok/s with it vs 4870.5 tok/s in both runs without it (+0.15%, within variance).
- Rejected experimental variants removed: `x_val4`, `x_val8`, `x_vsum*`, `val_sum_fused`/`val_heads`, `p_gemm_x1..x4`, temporary `tiles-test` microbench blocks, K4/Q2/KS64 tuning paths and fused value-sum variants. No debug prints. `kernels/nemochonk.cpp` is identical to 0.7.4.
- Runtime-only decode trials (hugepages default and `--swaps 24`) were rejected, not kept as code changes; see the decode evidence README.

## Where the time still goes

Recorded final run chunk 2 (32768 tokens), GPU 6536.7 ms:

| Category | ms | % |
|---|---:|---:|
| linear attention, projection | 1478.7 | 22.6 |
| experts in VRAM | 1217.4 | 18.6 |
| streamed experts | 540.8 | 8.3 |
| attention, search | 446.3 | 6.8 |
| shared expert, up | 439.8 | 6.7 |
| attention, softmax and values | 376.1 | 5.8 |
| linear attention, recurrence | 350.2 | 5.4 |
| wide | 308.7 | 4.7 |
| dense | 293.7 | 4.5 |
| attention, keys | 199.1 | 3.0 |
| shared expert, down | 145.9 | 2.2 |
| attention, projections | 141.3 | 2.2 |
| linear attention, output | 131.6 | 2.0 |
| attention | 93.5 | 1.4 |
| gate | 83.6 | 1.3 |
| linear attention, convolution | 75.6 | 1.2 |
| squeeze for the experts | 54.9 | 0.8 |
| up from the experts | 45.8 | 0.7 |
| waiting for experts from RAM or the SSD | 44.9 | 0.7 |
| merge | 43.0 | 0.7 |
| linear attention, norm | 13.5 | 0.2 |
| route | 9.5 | 0.1 |
| lists to the GPU | 1.9 | 0.0 |
| waiting for the CPU's experts | 0.4 | 0.0 |
| experts fetched ahead | 0.3 | 0.0 |
| lat_to_ram | 0.3 | 0.0 |

`long-text.txt` is the fixed 1.78 MB prompt built from repository source text; it is included so the exact benchmark, `check` and `same` runs above can be reproduced.

Mission context: mission start prefill 4518 tok/s; this branch averages 4870.5-4884 tok/s on the full stamped run (+7.8% to +8.1% vs mission start). The +25% prefill target is 5647.5 tok/s. Decode remains around 188.5-190.1 tok/s (mission start 186.15, target 232.69); no decode gain is claimed here.
