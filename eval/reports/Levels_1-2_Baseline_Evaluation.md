# FT09 baseline: error analysis for Levels 1 and 2

Model `unsloth/Qwen3.5-4B` (BF16, revision `3764fa35…`), before fine-tuning. Code at commit `68a0680`, `max_new_tokens` 1024, temperature 1.0. GPU: NVIDIA A100-SXM4-80GB MIG 1g.10gb.
Run folder: `eval/runs/unsloth--Qwen3.5-4B/bf16/levels_1_2/baseline_01/`. Five attempts per level. The decision-turn limit is 65 on Level 1 and 18 on Level 2.

Metrics come from `requests.jsonl`, using the same checks as the Level 5 analysis. The result of a click is taken from the `Previous click` line of the next request. Example turns are given as **A**ttempt / **T**urn.

## 1. Results

### Level 1

| Attempt | Solved | Executed clicks | Invalid turns | Invalid replies (incl. retries) | Truncated replies | Generated tokens | Time |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | no | 63 | 2 | 49 | 22 | 44,927 | 36 min |
| 2 | no | 61 | 4 | 39 | 23 | 41,147 | 33 min |
| 3 | no | 63 | 2 | 47 | 20 | 40,058 | 32 min |
| 4 | no | 63 | 2 | 39 | 22 | 40,061 | 32 min |
| 5 | no | 61 | 4 | 32 | 14 | 31,804 | 25 min |
| **Total** | **0 / 5** | **311** | **14** | **206** | **101** | **197,997** | |

### Level 2

| Attempt | Solved | Executed clicks | Invalid turns | Invalid replies (incl. retries) | Truncated replies | Generated tokens | Time |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | no | 18 | 0 | 9 | 3 | 8,700 | 7 min |
| 2 | no | 17 | 1 | 13 | 5 | 12,518 | 10 min |
| 3 | no | 16 | 2 | 15 | 7 | 13,101 | 10 min |
| 4 | no | 18 | 0 | 15 | 5 | 11,756 | 9 min |
| 5 | no | 17 | 1 | 16 | 9 | 15,405 | 12 min |
| **Total** | **0 / 5** | **86** | **4** | **68** | **29** | **61,480** | |

No attempt solved either level, and all ten ended at the turn limit (`turn_limit`). There were no technical failures or timeouts. Average clicks when solved: not applicable. Token totals are `generated_tokens_known`.

Level 1 made 517 requests for 325 decision turns. Of these, 206 replies were rejected, 39.8% of all requests. Level 2 made 154 requests for 90 decision turns, and 68 replies were rejected, 44.2%. The two retries per turn kept most turns playable: only 14 Level 1 turns (4%) and 4 Level 2 turns (4%) ended without an executed click. **69% of all generated tokens on each level went into rejected replies.** A truncated reply took about 48 s on average, an accepted one about 10 s.

## 2. Click behaviour

The result of the last executed click in an attempt is not in the following request when that click ends the attempt. Those clicks are counted in `results.csv` and were unchanged. The table below uses the clicks whose result is in the log.

| Metric | Level 1 | Level 2 |
|---|---:|---:|
| Executed clicks with known result | 307 | 81 |
| Clicks that changed the board | 10 (3%) | 4 (5%) |
| Clicks with no effect (`changed cells: 0`) | 297 (97%) | 77 (95%) |
| Distinct coordinates clicked | 186 | 59 |
| Distinct coordinates with an effect | 9 | 4 |
| Click on a coordinate that had already had no effect in the same attempt | 86 (28%) | 14 (17%) |
| Same coordinate as the immediately preceding click | 52 | 9 |
| Clicks on the border (x or y = 0 or 63) | 73 (24%) | 11 (14%) |
| Clicks in the bar rows (y ≥ 62) | 63 | 5 |
| Effective click followed by another effective click | 2 / 10 | 0 / 4 |

Every effective click changed 38 cells. The model did not follow one of those hits with another, except twice on Level 1. On both levels almost every click missed a playable tile. This matches the merged totals: 301 of 311 Level 1 clicks and 82 of 86 Level 2 clicks changed nothing.

## 3. Rejected replies

Blank lines between fields are tolerated by the parser and are not counted as errors. The first matching reason is used.

### Level 1 (206 rejected replies)

| Reason (first match) | Count | Share |
|---|---:|---:|
| Truncated at the 1024-token limit | 101 | 49.0% |
| No `ACTION:` line, the click is only described in prose | 54 | 26.2% |
| Wrong field order (`MEMORY` before `ACTION`) | 27 | 13.1% |
| Extra lines (multi-line reasoning, notes) | 12 | 5.8% |
| Coordinate out of range (> 63) | 9 | 4.4% |
| Field repeated | 3 | 1.5% |

### Level 2 (68 rejected replies)

| Reason (first match) | Count | Share |
|---|---:|---:|
| Truncated at the 1024-token limit | 29 | 42.6% |
| Wrong field order (`MEMORY` before `ACTION`) | 17 | 25.0% |
| No `ACTION:` line, the click is only described in prose | 14 | 20.6% |
| Extra lines (multi-line reasoning, notes) | 7 | 10.3% |
| Coordinate out of range (> 63) | 1 | 1.5% |

## 4. Error categories with examples

### Misread clues
- **The bar was read as the goal.** 143 of 311 accepted Level 1 replies mention the bar, and 114 relate it to filling, emptying or solving. On Level 2 the counts are 36 of 86 and 30. Example, L1 A1 T1: "The bar at the bottom shows `64/64`, meaning all cells in the bottom row are color 12 (dark gray). The goal is likely to make the bottom row empty." The click is `ACTION6 0 63`.
- **The text grid was treated as the picture itself.** The same turn reads `64/64` as a full bottom row of one colour. Later replies keep that reading and click the bar rows again. Level 1 has 63 clicks with y ≥ 62.

### Incorrect coordinates
- The stated target and the action disagree. L2 A5 T1: "I will click on the last cell in the bottom row (index 63)." The action is `ACTION6 31 63`, the middle of that row, not cell 63.
- Coordinates outside 0–63 were rejected 9 times on Level 1 and once on Level 2.
- Border clicks were common on Level 1 (73, 24% of clicks with a known result), including the corner clicks in A1.

### Repeated ineffective clicks
- 86 Level 1 clicks and 14 Level 2 clicks returned to a coordinate that had already done nothing in that attempt.
- L1 A3: `(0, 0)` on turns 4, 7, 26, 44, 45, 46 and 49. Turns 44–46 are three times in a row.
- L2 A3 T8–10: `(26, 11)` three times in a row, and again on turn 12. Each click changed 0 cells.

### Forgotten or wrong findings
- **Wrong previous click.** Of the accepted replies that name a previous click, 50 of 306 on Level 1 (16%) and 17 of 81 on Level 2 (21%) give a coordinate other than the one in the prompt. Example, L1 A1 T4: the input says `Previous click: ACTION6 0 62`, but the model writes "The previous click at (0, 63) had 0 changes."
- **Invented feedback.** L1 A5 T35: the input says `ACTION6 32 4 | changed cells: 0`. The model writes "The previous click on grey (5) changed 38 cells" and chooses the next click from that claim.
- **Successful clicks are not followed up.** Only 2 of 10 effective Level 1 clicks are followed by another effective click. None of the 4 effective Level 2 clicks are.

### Invalid format
- The reply runs until the token limit and never reaches an action. This is 49% of rejected Level 1 replies and 43% of rejected Level 2 replies. Example: all three tries can be spent counting grid cells, as in the truncated replies around L1 A1 T10.
- The click is only described in prose, with no `ACTION:` line (26% on Level 1, 21% on Level 2).
- `MEMORY` is written before `ACTION` (13% on Level 1, 25% on Level 2).

## 5. Summary

Levels 1 and 2 are not solved in any attempt. The main problems are:
1. **Format and length.** About 40% of requests are rejected, and 69% of the tokens go into those rejected replies.
2. **Misreading the board.** The bar is read as the goal, and most clicks land off the playable tiles. On Level 1, 97% of clicks with a known result change nothing.
3. **Lack of systematic exploration.** Failed coordinates are clicked again, including `(0, 0)` seven times in one attempt, and the previous result is sometimes remembered wrongly.

The model does use `MEMORY` (302 of 311 accepted Level 1 replies, 82 of 86 on Level 2), but the memory often repeats a wrong reading of the bar or an outdated click.

## 6. Method and limitations

- Metrics are computed from `requests.jsonl`. The result of a click is taken from the `Previous click` line of the next request. The last executed click of an attempt has no following result in that log when it ends the attempt (4 clicks on Level 1, 5 on Level 2). Those clicks are unchanged in the saved attempt files. `results.csv` is the source for solved, executed clicks, invalid turns, tokens and time.
- Rejection reasons, "previous click wrong" and "bar as goal" are determined with regular expressions. They are heuristics: individual replies can be classified wrongly. The examples above were checked by hand.
- Suggested figures for the report (render with `ft.review_steps`): L1 A1 T1 (bar read as the goal), L1 A3 T44–46 (repeated click on `(0, 0)`), L2 A5 T1 (coordinates do not match the sentence), L1 A5 T35 (invented feedback).
