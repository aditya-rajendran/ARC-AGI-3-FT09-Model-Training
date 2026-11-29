# FT09 Baseline Evaluation: Levels 1–5

Qwen3.5-4B solved **0 of 25 attempts** on Levels 1–5 before fine-tuning. It sometimes found interactive tiles, but on every level it misread the board, repeated clicks without effect and produced many replies in an invalid format. Details and further examples are in the per-level reports in `reports/`.

These results cover Levels 1–5. Level 6 has not yet been evaluated.

## Evaluation setup

All runs used the same code (commit `68a0680`), prompt and settings: `unsloth/Qwen3.5-4B` (revision `3764fa35…`, BF16), temperature 1.0, top p 0.8, top k 20, at most 1,024 generated tokens per reply, thinking disabled. Each turn's input was the current screenshot (512 × 512), the text grid, previous-click feedback and the model's own memory. Each level was played five times from a fresh board with empty memory, with up to two retries after an invalid reply. The turn limit is the baseline action count multiplied by 1.5, rounded up. Levels 1–2 ran on an NVIDIA A100 MIG 1g.10gb, Levels 3–5 on an NVIDIA RTX 4000 Ada; the package versions were identical.

The original configuration for each session is saved with its logs in `runs/`.

## Results

| Level | Turn limit | Solved | Executed clicks | Unchanged clicks | Turns without a valid action | Requests | Rejected requests | Generated tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 65 | 0/5 | 311 | 301 (96.8%) | 14 | 517 | 206 (39.8%) | 197,997 |
| 2 | 18 | 0/5 | 86 | 82 (95.3%) | 4 | 154 | 68 (44.2%) | 61,480 |
| 3 | 35 | 0/5 | 162 | 132 (81.5%) | 13 | 280 | 118 (42.1%) | 111,256 |
| 4 | 42 | 0/5 | 194 | 145 (74.7%) | 16 | 353 | 159 (45.0%) | 142,946 |
| 5 | 98 | 0/5 | 450 | 341 (75.8%) | 40 | 820 | 370 (45.1%) | 337,530 |
| **Total** | | **0/25** | **1,203** | **1,001 (83.2%)** | **87** | **2,124** | **921 (43.4%)** | **851,209** |

All 25 attempts reached the turn limit, with no timeouts or technical failures. Clicks needed to solve a level are N/A because no attempt succeeded. Token totals include rejected replies and retries (column `generated_tokens_known` in `results.csv`). Overall, 83.2% of executed clicks changed nothing; on Levels 1 and 2 almost every click missed the tiles.

## Common errors across levels

**The move bar was mistaken for the goal.** The bar shows the remaining move budget, but on every level the model treated it as a row to fill or empty and clicked into it repeatedly. Examples: Level 1, attempt 1, turn 1; Level 3, attempt 4, turns 9–16; Level 4, attempt 5, turns 9–13; Level 5, attempt 3, turns 43–48.

**Clicks without effect were repeated.** Failed hypotheses were not discarded. Examples: `(0, 0)` seven times in Level 1, attempt 3; `(26, 11)` four times in Level 2, attempt 3; `(8, 10)` five times in Level 4, attempt 4; `(27, 3)` four times in Level 5, attempt 2.

**Colour changes were not recognised as a toggle or cycle.** The model clicked the same tile several times until it returned to its starting colour, without identifying the rule. Examples: Level 3, attempt 5, turns 9–13; Level 4, attempt 2, turns 2–7; Level 5, attempt 5, turns 22–25.

**Incorrect memory overrode accurate feedback.** After a click with zero changes, the model claimed that it had changed 37 cells, taking the result from an earlier click in its memory. Examples: Level 3, attempt 1, turn 11; Level 4, attempt 1, turn 12; Level 5, attempt 2, turn 21.

**Changed-pixel counts were misread.** A count of 36–38 is one tile plus up to two bar pixels in the native 64 × 64 observation. The model read such counts as large interactions or chain reactions.

## Response formatting and truncation

**What counts as a valid reply.** A reply is accepted only if it consists of a `REASONING:` line, an `ACTION: ACTION6 x y` line with integer coordinates from 0 to 63 and an optional `MEMORY:` line, in this order and with nothing else. Blank lines between the fields and end-of-sequence tokens are ignored. Replies cut off at the token limit are rejected. Our parser rejected replies with additional prose, several actions or a different field order. Some rejected replies still contained a clear action, so formatting problems also affected the results. The same format is used for the fine-tuning data, so the rule stays fixed for the comparison after fine-tuning. Blank lines are tolerated because they carry no meaning; rejecting them would measure whitespace rather than play.

43.4% of all requests were rejected. About half of the rejected replies (452 of 921) were cut off at the 1,024-token limit. Most of the rest omitted the `ACTION` line or placed `MEMORY` before `ACTION`. Retries recovered many failures, leaving 87 of 1,290 turns without an executed click.

## Interpretation and later comparison

Under this configuration the model did not develop a usable understanding of FT09 on any level. Its failures involve both game understanding and response compliance. After fine-tuning, repeat the same configuration and compare success, rejected replies, unchanged and repeated clicks, recognition of the tile toggles and whether actual feedback takes priority over memory.
