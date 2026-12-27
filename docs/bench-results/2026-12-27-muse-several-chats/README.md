# Several agents at once with Muse Glimmer

RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB of RAM, Windows 11, 27 December 2026, version 0.6.24. One run each.

Each agent got a short question of its own and wrote 350 tokens, as in [the test of the other models](../2026-12-26-several-chats/README.md). Tokens per second of all agents together, from sending
the questions to the last answer's end:

| Agents | INT4 | 3-bit |
| ---: | ---: | ---: |
| 1 | 114 | 123 |
| 2 | 145 | 164 |
| 4 | 201 | 222 |
| 6 | 243 | 269 |
| 8 | 273 | 302 |
| 16 | 417 | 448 |

Up to 8 agents with `--slots 8`, 16 with `--slots 16`. Output: [int4.txt](int4.txt), [3-bit.txt](3-bit.txt).

**Why the gain is smaller than with Qwen4 for few agents.** Muse Glimmer goes through all of its weights for every pass, for one token or for 16. A single chat already fills the pass with guesses. Several
chats share those 16 places, and each needs a guess of its own from the draft model, which takes 4 ms.

**A short question while a long prompt is read** (INT4): 3 seconds into a prompt of 36,000 tokens, its first word came after 1.4 s. The longest pause in its answer was 0.8 s.

**What was checked**
- The same chats alone and beside others give the same text, token for token: 8 of 8 (INT4), 4 of 4 (3-bit), 4 of 4 with `--kv int8` and with `--kv k6v4`.
- A pass for four chats gives the same bits as single passes.
- Three chats that outgrow a memory of 8,192 tokens, so that one steps aside in the middle of its answer and comes back: the same texts as alone, INT4 and 3-bit.
- `tools/server_test.py --only-slots` with `--slots 4`: all passed. With `--ctx 65536` the check of chats that outgrow the memory failed: they fitted, so none had to step aside. With INT4 one of its three
  answers also had a mistake in the counting.
- One slot against 0.6.23: the same six texts, and 28.0 against 28.2 ms per pass (20 rounds each).

Measured only on this card.
