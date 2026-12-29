# Streamed picture readers on 0.6.6

29 December 2026. Branch on upstream `f23aa8b` (Pyroclast 0.6.6). The NemoChonk and Qwen4/Flash picture readers read their weights from the GGUF file on demand instead of loading the whole reader into RAM. The Muse Glimmer and DeepSeek picture readers still load into RAM; their changes only return `Result` from picture reads. Picture errors now return `Result` through engine preparation and `read` and reach the server as `Event::Failed` for both single-chat and multi-chat requests.

This updates the 0.6.5 branch for 0.6.6 and keeps 0.6.6's Q8_0 NemoChonk picture reader working with streaming: `v.blk.*` matrices and the two `mm` matrices can be BF16, F16 or Q8_0, and Q8_0 tensors are read from the file and unpacked into the per-layer staging buffer before the copy to the GPU. A failed streamed read leaves the picture's patches intact so a retry is safe, and frees its GPU events on every return path.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time.

- Base 0.6.6 binary SHA-256: `b8241be67bbf9a90af170db20ddd773c48608129139d93c94136ca0b7e24c09e`.
- Branch binary SHA-256: `75a0963d90c8a1bcc17a6fe4fb60599fe43e6fd41b6a241ac8c8336e0c93c243`.

## Build and tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `cargo test --release --offline`: **268 passed, 0 failed, 19 ignored**. [cargo-test.txt](cargo-test.txt)
- `pyroclast eyes-test`: **PASS**, products within 1.27e-5 of the mean size. [eyes-test.txt](eyes-test.txt)

## Picture-reader alone: memory and time

Image: `docs/img/page-chat.png`. Command: `/usr/bin/time -v pyroclast see IMAGE --eyes MMPROJ --out PREFIX`. Each run reads the picture and writes `.patches` and `.seen`. Base and branch outputs were compared with `cmp` and SHA-256.

| Picture reader | Build | Max RSS (KiB) | Max RSS | Wall time |
| --- | --- | ---: | ---: | ---: |
| NemoChonk BF16, 3,375,478,752 bytes | 0.6.6 base | 3,738,920 | 3.57 GiB | 11.91 s |
| NemoChonk BF16, 3,375,478,752 bytes | branch | 617,064 | 0.59 GiB | 3.86 s |
| NemoChonk Q8_0, 1.8 GB, made locally | 0.6.6 base | 2,226,616 | 2.12 GiB | 5.00 s |
| NemoChonk Q8_0, 1.8 GB, made locally | branch | 566,044 | 0.54 GiB | 3.35 s |
| Qwen4 BF16, 902,822,592 bytes | 0.6.6 base | 1,312,232 | 1.25 GiB | 3.97 s |
| Qwen4 BF16, 902,822,592 bytes | branch | 505,544 | 0.48 GiB | 1.61 s |

- Peak RSS fell by 2.98 GiB (−83.5%) with the NemoChonk BF16 reader, by 1.58 GiB (−74.6%) with the NemoChonk Q8_0 reader, and by 0.77 GiB (−61.5%) with the Qwen4 BF16 reader.
- Wall times are one run each. Page cache and process startup affect them, so do not read the time difference as a speed claim. Peak RSS is the memory result. Warm picture reads are close: for example, the second read of the Q8_0 reader took 1.351 s on the branch against 1.333 s on the base.
- Outputs are byte-identical: NemoChonk BF16 `.seen` SHA-256 `1854a0be94a057c6b432f2b35c35580dfc01ea8cc7848e652cc65bf263f22bd6`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`; Qwen4 `.seen` `db6d1b16fc23c02af736c3b04d9497f0b6631e2f7d0bb3439fb7e6fd43073c43`, `.patches` `6da8b68ac8a3338640c0d9db2ac052f4af2cab7e40dfc8ce50f61413095b3c42`; NemoChonk Q8_0 `.seen` `ac78b2b9d6bfed4f3899b5f2b4546188b23e74e22224d9d48c112c684ffe8820`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`.
- The Q8_0 reader file was made locally from the BF16 reader (`adfacf725308ccf304e1d2e82db5a07185f751d0490051a5f80865f6125adc58`) by quantizing its 2-D reader matrices with ggml's Q8_0 rounding; its SHA-256 is `bfe0e8fdde06f66c7af1dca8a1598fa6f825b7e95eaa8f52e32e44c4dd7b838e`. Both base and branch read the same file, and their `.seen` and `.patches` outputs are byte-identical.
- `same --model ...INT4... --draft ... --ctx 16384 --reserve 3 --at 5000 --n 150`: exit 0. Control and guessed text are **150/150 identical** at temperatures 0, 0.7 and 1 (text hashes `09d0f82e`, `f52cfa9b`, `346f4211`). [same5000.txt](same5000.txt)
- `python tools/server_test.py` against `serve --model ...INT4... --draft ... --ctx 262144 --reserve 3`: 46 checks passed, 1 failed. The failure is the known Muse INT4 `context grows while writing` check (documented in AGENTS.md); all picture checks, damaged-picture errors, cancellation, picture reuse and long-chat checks passed. [server_test.log](server_test.log)
- Logs: [base-nemo.log](base-nemo.log), [eyes-nemo.log](eyes-nemo.log), [base-nemo-q8.log](base-nemo-q8.log), [eyes-nemo-q8.log](eyes-nemo-q8.log), [base-qwen.log](base-qwen.log), [eyes-qwen.log](eyes-qwen.log).
