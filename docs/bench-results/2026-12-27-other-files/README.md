# Other files and finetunes of every model

RX 7900 XTX (24 GB, Windows 11), Ryzen 9 9950X3D, 96 GB of RAM, 27 December 2026, Pyroclast 0.6.23 before its release. BetterBench `--quick`, one run each, weighted as on the front page. All in one night, so the listed files are here again to compare with.

**Questions:** eleven with known answers (a sum, a capital, an author, a German word, two riddles, a function, JSON, a sentence hidden in a long text, a picture, a story of about 700 words).

## NemoChonk Nano 95B

| File | GiB | Writes | Reads 2K | 8K | 16K | 32K | First word | Questions right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncensored MXFP4, the listed file | 49.7 | 214.2 | 4,382 | 5,129 | 5,256 | 5,137 | 168 ms | 11 of 11 |
| GSQ-RCO IQ2_XXS, a listed file | 26.2 | 224.0 | 3,241 | 4,663 | 4,918 | 4,837 | 175 ms | 11 of 11 |
| [Heretic IQ3_XXS](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF) | 36.1 | 190.2 | 3,111 | 4,617 | 4,954 | 4,835 | 179 ms | 11 of 11 |
| [Uncensored IQ1_S](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) | 21.9 | 204.7 | 3,324 | 4,526 | 4,821 | 4,756 | 194 ms | 6 of 11 |

## Qwen4 35B-A3B

| File | GiB | Writes | Reads 2K | 8K | 16K | 32K | First word | Questions right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL, the listed file | 33.8 | 297.5 | 5,454 | 6,878 | 7,143 | 7,011 | 131 ms | 11 of 11 |
| Unbound Q4_K_M Paired, a listed file | 22.3 | 302.8 | 5,682 | 6,758 | 7,069 | 6,857 | 133 ms | 11 of 11 |
| [UD-IQ2_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 24.8 | 300.7 | 5,469 | 6,649 | 7,029 | 6,818 | 122 ms | 11 of 11 |
| [Agent-Venus-35BA3B Q5_K_M](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF) | 38.9 | 224.0 | 5,580 | 6,814 | 7,101 | 6,891 | 137 ms | 11 of 11 |

## Muse Glimmer 1.5 30B

| File | GiB | Writes | Reads 2K | 8K | 16K | 32K | First word | Questions right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4, a listed file | 14.6 | 199.8 | 1,561 | 1,568 | 1,559 | 1,491 | 156 ms | 11 of 11 |
| GSQ-RCO IQ3_XXS, a listed file | 11.8 | 224.8 | 1,458 | 1,457 | 1,453 | 1,390 | 162 ms | 11 of 11 |
| [Q5_K_M](https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF) | 18.7 | 173.2 | 1,411 | 1,448 | 1,427 | 1,366 | 171 ms | 11 of 11 |
| [Uncensored i1-IQ4_XS](https://huggingface.co/mradermacher/Muse-Glimmer-1.5-30B-Uncensored-i1-GGUF) | 14.2 | 206.3 | 1,478 | 1,464 | 1,450 | 1,401 | 176 ms | 11 of 11 |
| [Uncensored IQ2_M](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | 9.2 | 234.8 | 1,467 | 1,437 | 1,440 | 1,378 | 175 ms | 11 of 11 |

## Qwen3.8-Flash-Next

| File | GiB | Writes | Reads 2K | 8K | 16K | 32K | First word | Questions right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL, the listed file | 103.7 | 88.5 | 1,454 | 2,859 | 3,157 | 3,197 | 489 ms | 11 of 11 |
| [UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 77.9 | 100.9 | 1,620 | 2,990 | 3,185 | 3,140 | 400 ms | 9 of 10 |
| [Agent-Venus-125BA6B IQ2_XS](https://huggingface.co/bartowski/Agent-Venus-125BA6B-GGUF) | 75.0 | 96.1 | 1,803 | 2,859 | 3,271 | 3,227 | 422 ms | 11 of 11 |

## DeepSeek V4.1 Flash

| File | GiB | Writes | Reads 2K | 8K | 16K | 32K | First word | Questions right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ2_XXS, the listed file | 129.3 | 45.5 | 605 | 1,421 | 1,875 | 2,126 | 883 ms | 11 of 11 |
| [UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 114.0 | 51.7 | 873 | 1,602 | 1,953 | 2,187 | 731 ms | 10 of 10 |

Writing and reading in tokens per second. Where only ten questions are listed, the model had no picture reader beside it.

## What to know about these numbers

- **Reading was 3 to 5% slower that night** than in the published runs, also for the listed Muse files. It is not this version: with the 3-bit Muse file and the same prompt, a build from
  25 December read 1,481 and 1,478 tok/s in turns with this one's 1,483 and 1,479. DeepSeek was compared the same way: 0.6.22 reads 1,737 and writes 49.5 tok/s, this version 1,748 and 49.
- **Two questions were asked again.** The sentence hidden in a long text first stood between random words, which made Muse IQ4_XS think without an end; between ordinary sentences it
  found it. The story of Muse IQ2_M first ran into a limit of 6,000 tokens; with 12,000 all four of four were whole.

## Files that got questions wrong

Is it the file or the engine? The same file ran in llama.cpp (Avalon; Avalon-TP for NemoChonk), and both continued the same text at 50 places:

| File | What went wrong | Same first choice | Mean KL | llama.cpp against itself (in one go / word by word) |
| --- | --- | ---: | ---: | ---: |
| NemoChonk Uncensored IQ1_S | thinks in circles in five of eleven | 48 of 50 | 0.0002 | 47 of 50 |
| Flash-Next UD-IQ3_XXS | never ends thinking about the story, four of four | 46 of 50 | 0.032 | 43 of 50, KL 0.100 |
| Muse Uncensored IQ2_M (for comparison) | nothing | 49 of 50 | 0.0005 | |
| Agent-Venus-35BA3B i1-IQ1_S (mradermacher, 18.6 GiB) | repeats itself; no speed in the table for that reason | 40 of 50 | | 35 of 50 |

So these files run as they are: one bit per number is too little for them.

## Why some write slower than others

- **Agent-Venus-35BA3B:** a step takes as long as with UD-Q4_K_XL (8.5 and 8.2 ms), but fewer guesses are right: 1.72 instead of 2.23 tokens per step. Its draft head was trained along
  and is another one than the original's.
- **NemoChonk IQ3_XXS** writes less than the 4-bit file though it is smaller: MXFP4 is quicker to calculate with, and the 1- to 3-bit formats have to be looked up in tables first.
  That also costs 6 to 29% when reading, most in short prompts.
- **DeepSeek UD-IQ1_S** is faster than the listed file because it is smaller: fewer of its experts have to come from the SSD.
