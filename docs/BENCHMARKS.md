# Benchmarks

[← Start page](../README.md)

Measured numbers only, each with the machine and settings it was measured with. A number without
a run behind it does not go in this file or in the README.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/models-dark.svg">
  <img src="img/models-light.svg" width="880" alt="Pyroclast against another engine. NemoChonk Nano 95B against Valinor: writes 225 instead of 154 tokens per second, reads 5,175 instead of 2,588. Qwen4 35B-A3B, 4-bit against Avalon: writes 306 instead of 157 tokens per second, reads 7,287 instead of 3,987. Qwen4 35B-A3B, 8-bit against Avalon: writes 211 instead of 122 tokens per second, reads 6,550 instead of 4,068. Qwen4 35B-A3B, 3-bit against Avalon: writes 324 instead of 169 tokens per second, reads 7,309 instead of 5,321. Muse Glimmer 1.5 30B, 4-bit against Avalon: writes 177 instead of 84 tokens per second, reads 1,650 instead of 1,090. Muse Glimmer 1.5 30B, 3-bit against Avalon: writes 241 instead of 107 tokens per second, reads 1,548 instead of 1,074. Qwen3.8-Flash-Next, 4-bit against Avalon: writes 90 instead of 69 tokens per second, reads 2,716 instead of 2,022. DeepSeek V4.1 Flash, 2-bit, not compared: writes 48 tokens per second, reads 1,549.">
</picture>

<!-- summary: filled in by tools/readme_art.py -->

| Model | Against | Writes | Speedup | Reads up to | Speedup, 2K to 32K prompts | First token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [NemoChonk Nano 95B](benchmarks/nemochonk.md) | Valinor | 225 tok/s | 1.46x | 5,495 tok/s | 1.64x to 2.21x | 163 ms, instead of 250 |
| [Qwen4 35B-A3B, 4-bit](benchmarks/qwen4.md) | Avalon | 306 tok/s | 1.95x | 7,779 tok/s | 1.47x to 3.84x | 105 ms, instead of 171 |
| [Qwen4 35B-A3B, 8-bit](benchmarks/qwen4.md) | Avalon | 211 tok/s | 1.72x | 7,345 tok/s | 1.15x to 5.14x | 176 ms, instead of 468 |
| [Qwen4 35B-A3B, 3-bit](benchmarks/qwen4.md) | Avalon | 324 tok/s | 1.91x | 7,883 tok/s | 1.21x to 2.09x | 112 ms, instead of 154 |
| [Muse Glimmer 1.5 30B, 4-bit](benchmarks/muse.md) | Avalon | 177 tok/s | 2.10x | 1,682 tok/s | 1.45x to 1.67x | 134 ms, instead of 349 |
| [Muse Glimmer 1.5 30B, 3-bit](benchmarks/muse.md) | Avalon | 241 tok/s | 2.25x | 1,576 tok/s | 1.39x to 1.60x | 137 ms, instead of 365 |
| [Qwen3.8-Flash-Next, 4-bit](benchmarks/flash-next.md) | Avalon | 90 tok/s | 1.31x | 3,260 tok/s | 1.01x to 3.21x | 496 ms, instead of 1027 |
| [DeepSeek V4.1 Flash, 2-bit](benchmarks/deepseek.md) | Avalon cannot run it | 48 tok/s | | 2,176 tok/s | | 854 ms |

<!-- end of summary -->

**Every task and prompt length:** [NemoChonk](benchmarks/nemochonk.md) · [Qwen4](benchmarks/qwen4.md) · [Muse Glimmer](benchmarks/muse.md) · [Qwen3.8-Flash-Next](benchmarks/flash-next.md) · [DeepSeek V4.1 Flash](benchmarks/deepseek.md)<br>
**On other PCs:** [measured by users](benchmarks/community.md), by model and graphics card<br>
**Quality:** [against Avalon and Strata](QUALITY.md)<br>
**Over time:** [from version to version](benchmarks/versions.md) · [older runs](benchmarks/older-runs.md)

## How the comparison was made

One engine after the other on the same PC with the same model file: Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: five passes for each of eight writing tasks at temperature 0.7, eight prompts for each of four lengths.
That is little, so small differences mean nothing. Where the other engine ran in several setups, the faster one counts.
DeepSeek V4.1 Flash ran with Pyroclast only, because Avalon does not support it.

The models ran against different engines on different days. Compare each model with its rival, not the models with each other.
