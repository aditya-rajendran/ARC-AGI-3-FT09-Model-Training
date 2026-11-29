# FT09 Level 5 Baseline Evaluation

Qwen3.5-4B solved **0/5 attempts within 98 decision turns per attempt**. It sometimes found interactive tiles, but failed to turn the observed changes into a consistent understanding of the game. Formatting errors and truncation also affected performance.

## Evaluation setup

This evaluation measures the pretrained model before fine-tuning on the FT09 dataset. Each attempt started with a fresh Level 5 board and empty model memory. The rules were hidden.

| Setting | Value |
| --- | --- |
| Model | `unsloth/Qwen3.5-4B` |
| Model revision | `3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636` |
| Precision | BF16 |
| GPU | NVIDIA RTX 4000 Ada Generation |
| Temperature | 1.0 |
| Top p and top k | 0.8 and 20 |
| Maximum generated tokens per reply | 1,024 |
| Maximum context length configured | 8,192 tokens |
| Extended thinking | Disabled |
| Screenshot | 512 × 512 pixels, rendered from the 64 × 64 board |
| Input each turn | Current screenshot, text grid, previous-click feedback and saved model memory |
| Attempts | 5 |
| Decision-turn limit per attempt | 98 |
| Retries after an invalid reply | Up to 2 |

The turn limit is the agreed baseline action count of 65 multiplied by 1.5, rounded up. A turn counts towards the limit even if all three requests fail. An accepted reply contains a parsable `ACTION6 x y` with coordinates in range; this does not establish that its reasoning or move is correct.

## Results

| Attempt | Solved | Executed clicks | Clicks with a visible change | Unchanged clicks | Turns without a valid action | Generated tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | No | 90 | 14 | 76 | 8 | 61,823 |
| 2 | No | 90 | 21 | 69 | 8 | 77,935 |
| 3 | No | 91 | 17 | 74 | 7 | 67,444 |
| 4 | No | 88 | 13 | 75 | 10 | 72,289 |
| 5 | No | 91 | 44 | 47 | 7 | 58,039 |
| **Total** | **0/5** | **450** | **109** | **341** | **40** | **337,530** |

All attempts reached the turn limit, with no recorded timeouts or technical failures. **75.8% of executed clicks changed nothing.** Visible changes do not necessarily indicate progress. Clicks needed to solve the level are N/A because no attempt succeeded.

Token totals include rejected replies and retries. Summary counts agree with the request log. Visible changes match the tile positions defined for Level 5 in the local `ft09.py`.

In Level 5, ordinary tiles switch between two colours (indices 14 and 15). Three special tiles switch themselves and several neighbouring tiles at once. Only clicks on a tile use the move budget of 128; the bar shows the remaining budget and loses one pixel for every two tile clicks.

## Game reasoning and use of feedback

**The move bar was mistaken for the goal.** In attempt 3, turns 43–45, the model clicked `(0, 63)`, `(30, 63)` and `(63, 63)` in the bar row. At turn 45 it explained that "63 out of 64 cells of color 12 are present, but one is missing". At turn 48 it clicked `(63, 63)` again. Every click changed zero cells. The bar actually displays remaining moves.

**The two-colour toggle was not recognised.** In attempt 5, turns 22–25, the model clicked `(24, 20)` four consecutive times. The tile switched colour on every click and was back in its starting colour after the fourth, while the bar fell from 56 to 54. Throughout, its memory still said that the previous click on `(20, 20)` had changed nothing, and each explanation proposed `(24, 20)` as a new test.

**Incorrect memory overrode accurate feedback.** In attempt 2, turn 20, clicking `(26, 36)` changed zero cells. The next user message correctly reported this, but the model claimed in turn 21 that the click had changed 37 cells. That result belonged to `(40, 40)` in turns 18–19. The model saved the incorrect association in memory and continued reasoning from it. In attempt 1, turn 45, the input reported `ACTION6 0 1`, but the model referred to an earlier click at `(28, 14)`.

**Effects of the special tiles were misread.** In attempt 1, turn 83, clicking `(24, 14)` switched a special tile and its neighbours (165 changed pixels). In turn 84 the model concluded that clicking changes "all connected cells of the same color". In attempt 5, turn 34, after the same click, it claimed that a block of 16 green cells had been resolved and that the bar had increased from 33 to 53. The bar had actually decreased from 54 to 53.

**Descriptions and click positions did not always match.** In attempt 1, turn 44, request 1, the model split a text-grid row into pairs of characters ("x=28,29: 42"), although each character is one position at x = 2 × column. The reply was cut off before an action.

The model also interpreted 36–37 changed cells as a large interaction. These counts are pixels in the native 64 × 64 observation: 36 pixels for one tile, sometimes with one additional pixel in the move bar.

## Response formatting and truncation

The five attempts produced 820 requests, including retries:

| Request outcome | Count |
| --- | ---: |
| Accepted reply | 450 |
| Rejected reply marked as truncated | 189 |
| Other rejected reply | 181 |
| **Total** | **820** |

Among the 181 other rejected replies, 89 omitted the `ACTION` line, 49 placed `MEMORY` before `ACTION`, and 43 had other formatting problems such as extra lines, repeated fields or coordinates above 63. For example, attempt 1, turn 1, request 2 put `MEMORY` before `ACTION`.

Overall, 45.1% of requests were rejected. Retries recovered many failures, leaving 40 of 490 turns without an executed click. Truncated replies were rejected even if part of an action was present.

## Interpretation and later comparison

The model sometimes found interactive tiles but did not identify the two-colour toggle, understand the special tiles or revise failed hypotheses about the bar. The result describes this model, prompt, parser and budget, rather than proving that Level 5 could never be solved with another setup.

After fine-tuning, repeat the same configuration. Compare success, formatting failures, recognition of the toggle and the special tiles, repeated bar clicks, coordinate accuracy and whether actual feedback takes priority over unsupported memory.

## Saved evidence

Run folder relative to the project root:

```text
eval/runs/unsloth--Qwen3.5-4B/bf16/level_5/baseline_01/
```
