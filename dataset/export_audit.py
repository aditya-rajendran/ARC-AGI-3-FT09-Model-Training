"""Export every training attempt as one text file for the AI audit."""
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

COLUMNS = ["level", "attempt", "step", "source", "reasoning", "action", "memory", "history"]
files = [Path("dataset/ft09_train_levels_1_5.parquet"), *sorted(Path("dataset/editor").glob("*.parquet"))]

attempts = defaultdict(list)
for path in files:
    for row in pq.read_table(path, columns=COLUMNS).to_pylist():
        attempts[(row["level"], row["attempt"])].append(row)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "audit/attempts")
out.mkdir(parents=True, exist_ok=True)
for (level, attempt), steps in sorted(attempts.items()):
    steps.sort(key=lambda row: row["step"])
    lines = [f"Level {level} | attempt {attempt} | source {steps[0]['source']}", ""]
    memory_before = ""
    for row in steps:
        history = row["history"] or []
        lines += [
            f"STEP {row['step']}",
            f"Previous click: {history[-1] if history else 'None (first turn)'}",
            f"Memory before: {memory_before or '(empty)'}",
            f"Reasoning: {row['reasoning'] or '(invalid turn)'}",
            f"Action: {row['action'] or '(none)'}",
            f"Memory after: {row['memory'] or '(empty)'}",
            "",
        ]
        memory_before = row["memory"] or ""
    (out / f"L{level}_A{attempt}.txt").write_text("\n".join(lines), encoding="utf-8")

print(len(attempts), "attempts exported to", out)