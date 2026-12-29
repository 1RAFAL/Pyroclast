# Pyroclast 0.6.6

Not published yet. PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM (6000 MT/s), WD_BLACK SN850X, Windows 11, ROCm 10.2. BetterBench was not run.

## Experts on the SSD: who gives up a place in RAM

When an expert comes from the SSD, another one has to leave RAM: the one that is missed least. Until 0.6.5 all 24,576 experts were looked at for every one that was missing. What a place is worth changes only at the end of a step,
so the 512 candidates of each size are now put in order once a step. If none of them can go, all are looked at as before. The idea is from [FasterFall](https://github.com/FasterFall) (#80).

`bench --temp 0 --learn off --pp 1500 --tg 300 --rounds 1`, in the order old, new, new, old, in tokens per second. `--ram` stands for a PC with less RAM.

| | Reads, 0.6.5 | Reads, new | Writes, 0.6.5 | Writes, new |
| --- | ---: | ---: | ---: | ---: |
| Flash-Next UD-IQ4_XS, `--ram 25 --reserve 2` | 393, 378 | 376, 378 | 54.7, 54.5 | **59.1, 59.0** |
| Flash-Next UD-IQ4_XS, `--ram 50` | 881, 882 | 895, 895 | 88.3, 88.5 | **91.8, 91.3** |
| DeepSeek GSQ-RCO IQ2_XXS | 353, 362 | 365, 370 | 54.9, 54.5 | 54.3, 54.8 |
| Qwen4 UD-Q8_K_XL, `--ram 25 --ssd on` | 3,427, 3,434 | 3,429, 3,437 | 203.2, 203.8 | 203.2, 203.4 |
| NemoChonk MXFP4, `--ram 32 --ssd on` | 2,085, 2,085 | 2,077, 2,092 | 144.6, 144.1 | 143.9, 144.9 |

Longer answers gain more with `--ram 25`, measured with a trial build of the same change: 53.3 to 61.0 with 400 words (201 guesses right in both), 62.9 to 74.9 with 600 (385 right in both).

Also tried from #80, without a clear gain on top of it: reading every guessed expert ahead, up to six a layer (60.3 to 60.8), and moving a guess up in the queue once it is needed (60.6).

## Not taken

#136 (NemoChonk's attention, search and dense kernels), its branch against 0.6.4, `--guess 0`, in turns. It gives the same results, but is not faster on this card:

| Prompt | Reads, 0.6.4 | Reads, #136 | Writes, 0.6.4 | Writes, #136 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 (rounds 2 and 3) | 5,259 to 5,395 | 5,198 to 5,358 | 131.4 to 131.9 | 130.6 to 131.4 |
| 16,384 | 5,567 to 5,627 | 5,518 to 5,636 | 129.0 to 129.5 | 127.1 to 127.3 |
| 64,000 | 5,368, 5,366 | 5,365, 5,357 | 124.4, 124.4 | 124.0, 124.1 |

## Drawing a word

`check` draws three words one after another with `top_p` 0.95 in 374 to 376 instead of 479 to 486 microseconds, and three at once in 128 to 140 instead of 156 to 158. `same` with Qwen4 UD-Q4_K_XL writes the same 150 words as before at temperature 0, 0.7 and 1.

## NemoChonk's picture reader in Q8_0

The file was made here from the BF16 one, with ggml's rounding. `eyes-test`: the products are off by at most 1.3e-5 of their mean size. A picture is read in 1.65 instead of 1.84 seconds, another one in 0.81 instead of 0.93.
What the model gets to see is 99.9% like that of the BF16 file on average, but single parts of a picture differ more (85% in the worst case): that is the rounding of the file. With enough RAM the BF16 file is the better choice.
The server test passes all 49 checks with it.

## Checks

- 268 unit tests. Built for all 13 chips and for Linux; no kernel spills more registers than before.
- `eyes-test` with this card's kernels and with those for RDNA 2 and RDNA 4, run on this card.
- `same` with Flash-Next and `--ram 25`: 100 of 100 words identical at temperature 0, 0.7 and 1, and all 25,088 experts have the bytes of the file.
- `tools/server_test.py`: all 49 checks with NemoChonk MXFP4, Qwen4 UD-Q4_K_XL and Flash-Next with `--ram 25`; all 9 with Muse Glimmer IQ3_XXS and several chats.
- The changes for Linux (#138, `pyroclast.sh`) were only compiled here, and the logic of the script was tested with a stand-in for the engine. sonjek and D4rkTT ran theirs on Linux.
