# FT09 Baseline Evaluation — Levels 1–5

## Aim

We evaluated Qwen3.5-4B before fine-tuning on our FT09 dataset. The model played each of Levels 1–5 five times, with the game rules hidden. These results will be used for comparison after training. Level 6 has not yet been evaluated.

## Setup

| Setting | Value |
| --- | --- |
| Model | unsloth/Qwen3.5-4B, revision 3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636 |
| Precision | BF16 |
| Temperature | 1.0 |
| Top p / top k | 0.8 / 20 |
| Output limit | 1,024 tokens per request |
| Context limit | 8,192 tokens |
| Extended thinking | Disabled |
| Attempts | 5 per level, each with a fresh board and empty memory |
| Input | Current 512 × 512 screenshot, text grid, previous-click result and saved model memory |
| Retries | Up to 2 after an invalid reply |
| Seed | 1234 + 1000 × level + attempt |
| Game | Offline ft09-0d8bbf25, ARC-AGI SDK 0.9.9 |
| Implementation | Shared Python modules from commit 68a0680 |

Levels 1–2 ran on an NVIDIA A100 MIG 1g.10gb; Levels 3–5 ran on an NVIDIA RTX 4000 Ada. The model, prompt, generation settings and recorded package versions were the same across sessions.

The prompt asked the model to discover the rules through play, explain each click and retain useful findings in memory. It did not provide the game rules or solutions. Each new request included the current board, the latest click result and memory, rather than the full conversation history.

Replies required REASONING, ACTION: ACTION6 x y and an optional MEMORY line, in that order. Coordinates had to be integers from 0 to 63. Truncated replies were rejected. A decision turn counted towards the limit even if all three requests were rejected and no click was executed.

## Results

Turn limits were the metadata baseline action counts multiplied by 1.5, rounded up. Success was determined by the game, not by the model's explanation.

| Level | Turn limit | Solved | Executed clicks | Unchanged clicks | Turns without an action |
| --- | --- | --- | --- | --- | --- |
| 1 | 65 | 0/5 | 311 | 301 (96.8%) | 14 |
| 2 | 18 | 0/5 | 86 | 82 (95.3%) | 4 |
| 3 | 35 | 0/5 | 162 | 132 (81.5%) | 13 |
| 4 | 42 | 0/5 | 194 | 145 (74.7%) | 16 |
| 5 | 98 | 0/5 | 450 | 341 (75.8%) | 40 |
| *Total* | — | *0/25* | *1,203* | *1,001 (83.2%)* | *87* |

| Level | Requests, including retries | Rejected replies | Generated tokens |
| --- | --- | --- | --- |
| 1 | 517 | 206 | 197,997 |
| 2 | 154 | 68 | 61,480 |
| 3 | 280 | 118 | 111,256 |
| 4 | 353 | 159 | 142,946 |
| 5 | 820 | 370 | 337,530 |
| *Total* | *2,124* | *921* | *851,209* |

All 25 attempts reached their turn limits. There were no recorded timeouts or technical failures. Generated-token totals include rejected replies and retries. Average clicks needed to solve are N/A because no attempt succeeded. A changed observation does not necessarily indicate progress.

## Main findings

- *Level 1:* Only 10 of 311 clicks changed the observation. The model treated the move bar as a goal and repeatedly clicked background positions. In attempt 3, it returned to (0, 0) seven times without effect.
- *Level 2:* Only 4 of 86 clicks changed the observation. The model repeated ineffective tests and sometimes gave coordinates that did not match its explanation. In attempt 5, turn 1, it described the last cell of the bottom row but returned (31, 63).
- *Level 3:* The model found interactive tiles but did not recognise their two-colour toggle. In attempt 5, it clicked (40, 14) five times while the tile alternated between red and orange. Memory also confused earlier click results with the latest feedback.
- *Level 4:* The three-colour cycle was not reliably recognised. In attempt 2, six clicks on the same tile returned it to its original colour. The model also repeatedly clicked the move bar and questioned the text grid even though it matched the saved board.
- *Level 5:* The model did not reliably understand the ordinary toggle or the special tiles. After a special-tile click changed 165 pixels, it incorrectly concluded that clicking changed all connected cells of the same colour. Earlier results were again carried into memory as if they belonged to the latest action.

Across levels, the model often kept a wrong hypothesis despite contradictory feedback. It also interpreted changed-pixel counts as changes to many separate tiles. For example, 36 changed pixels could represent one tile changing colour.

## Formatting problems and limitations

Of all requests, *43.4% were rejected*. Of the 921 rejected replies, 452 reached the 1,024-token limit. Other replies omitted the action, placed memory before the action or contained extra lines. Retries recovered many failures, but 87 of 1,290 decision turns still ended without an executed click.

Some rejected replies contained a clear action but failed our format requirements. The results therefore reflect both game reasoning and response handling. They do not prove that the model could never solve FT09 with another prompt, parser or budget.

These runs used screenshots and text grids together, so they do not show which input representation was more useful. Different GPUs also mean that elapsed times should not be compared directly between levels.

## Conclusion

Qwen3.5-4B solved *0/25 attempts* before fine-tuning. It sometimes found playable tiles but did not consistently learn the colour cycles, interpret the clues or revise failed assumptions. Most clicks left the board unchanged, and formatting errors consumed additional requests and tokens.

After fine-tuning, we will repeat the evaluation with the same settings and compare success, clicks, generated tokens and error patterns. If the setup changes, it needs a new baseline. Level 6 remains separate for the held-out generalization test.

The original configurations, exact prompt, request logs, attempt records and detailed reports are retained in the repository under eval/.

[Project repository](https://github.com/aditya-rajendran/ARC-AGI-3-FT09-Model-Training)