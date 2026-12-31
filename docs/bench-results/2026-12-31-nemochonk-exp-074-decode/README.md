# NemoChonk 0.7.4 decode pass: no landed optimization

Date: 2026-12-31

Tree: same production tree as `../2026-12-31-nemochonk-exp-074/` (clean 0.7.4 base plus prefill changes). No production decode change was kept.

## Result

No decode candidate beat the production baseline beyond run-to-run noise while keeping saved tokens byte-identical in both rounds. The production tree was already restored after each trial; `kernels/sample.h`/`src/nemochonk/graph.rs` mtimes reflect the restore, and the rebuilt binary is the same source as the prefill evidence.

Baseline (recorded final production run, `../2026-12-31-nemochonk-exp-074/bench-prod-final-noexpert1-stamps.log`): decode round 1 184.5 tok/s, round 2 192.5 tok/s, average **188.5 tok/s**; prefill average 4870.5 tok/s. Fresh confirmation (`../2026-12-31-nemochonk-exp-074/bench-prod-pr.log`): decode 187.4 / 192.7, average 190.1 tok/s; round 1 tokens matched base, round 2 took the known alternate near-tie token (see the prefill README exactness note).

## Runtime trials (no code kept)

Fixed-text full stamped benchmark, same settings as the prefill pass:

| Trial | Read avg tok/s | Decode round 1 | Decode round 2 | Decode avg | Tokens vs base | Decision |
|---|---:|---:|---:|---:|---|---|
| Baseline production | 4870.5 | 184.5 | 192.5 | 188.5 | both rounds identical (recorded run) | reference |
| Hugepages default (`bench-huge.log`) | 4881.5 | 188.4 | 191.5 | 190.0 | round 1 identical; round 2 alternate `76094b5a...` | rejected: within noise and token mismatch; no code change |
| `--swaps 24` (`bench-swaps24.log`) | 4867.0 | 185.7 | 193.7 | 189.7 | round 1 identical; round 2 alternate `76094b5a...` | rejected: within noise and token mismatch; runtime option only |
| Copy threshold 0.6 (`bench-copy06.log`) | 4889.0 | 190.0 | 183.6 | 186.8 | round 1 identical; round 2 alternate `76094b5a...` | rejected: within noise and token mismatch; reverted |

Saved token hashes: base `97266e8f...` (round 1) / `0f17ce00...` (round 2); alternate near-tie `76094b5a...` (len 1341, line 71).

## Fresh profile

`profile-draft3.log` and `profile-kernels.log` on the current build. Hot full passes: 1 token 7.45 ms, 2 tokens 8.53 ms, 3 tokens 9.89 ms, 4 tokens 11.00 ms. Per-pass decode costs:

| Component | Time | Count / pass | Total / pass |
|---|---:|---:|---:|
| GDP projection | 65.6 us | 32 | 2098 us |
| output head | 878.2 us | 1 | 878 us |
| experts + shared, layers 1+2 | 24-25 us | 56 | 1381 us |
| wide | 4.3 us | 69 | 299 us |
| router + route + mail | 6.7 + 6.8 us | 28 | 378 us |
| indexer score + top 2048 | 43.1 us | 8 | 345 us |
| GDP recurrence + output | 6.6 + 4.9 us | 32 | 369 us |
| attention projection + output | 16.3 + 12.7 us | 8 | 232 us |
| dot + softmax + values | 24.9 us | 8 | 199 us |
| merge + latent up | 3.5 + 4.0 us | 28 | 209 us |
| draft head, one guess (full estimate) | 386.2 us | ~2.5 guesses | ~965 us |

The single largest fixed cost is GDP projection (2.10 ms/pass), followed by output head (0.88 ms) and experts/shared (1.38 ms). Attention `top` is called per attention layer; `tiles-test` on current build shows the multi-launch path is faster than the one-launch `t_row` at decode sizes (`best 2048 of 131072, 1 rows: eight launches 0.083 ms | one 0.164 ms, the same lists`).

## Candidates evaluated but not landed

- Attention `top` launch fusion (`t_pick` into `t_hist` via last-workgroup atomic completion): analysis prepared, not implemented in production; expected saving small (3 launches per `top`, 8 attention layers) and completion counter needs scratch zeroing. Not measured.
- Draft-head launch reduction (`router` + `route` + `norm` fusion): estimated ~35 us/pass; not implemented.
- `wide` + latent-up GEMV fusion (~100 us/pass): medium risk, not implemented.
- `p_expert1_wide_ahead`, TB4096 top-block, AVX2 codes2, copy threshold 0.6, hugepages, swaps24: rejected earlier or here for no full-pipeline win / token mismatch, reverted.

## Remaining gap

Mission start decode 186.15 tok/s; current production average 188.5-190.1 tok/s (+1.3% to +2.1% vs mission start). The +25% decode goal is 232.69 tok/s, still about +23% above the current average. The remaining cost is fixed per-pass GPU work plus CPU cold-expert fetch latency, not the prefill-only GEMM/indexer path.
