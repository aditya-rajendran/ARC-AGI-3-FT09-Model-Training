"""Convert FT09 step records into fine-tuning conversations.

Person 3's notebook should call ``load_original_splits`` and
``trainer_messages``. Editor levels use ``load_editor_splits`` once they are
saved under ``dataset/editor/``. ``assemble_submission`` copies the notebook,
both adapters, settings and loss logs after training.

The input of an example is the system prompt, the screenshot before the click,
the text grid, the previous click and the memory already available. The target
is the reasoning, the action and the updated memory. The current click's
result and the after-image are not part of the input.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from ft09_shared import GAME_PROMPT, build_turn_text, parse_answer

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
ORIGINAL_PARQUET = DATASET_DIR / "ft09_train_levels_1_5.parquet"
EDITOR_DIR = DATASET_DIR / "editor"
SPLIT_PATH = DATASET_DIR / "training_splits.json"
REPORT_PATH = DATASET_DIR / "training_conversion_report.json"
EDITOR_SPLIT_PATH = EDITOR_DIR / "training_splits.json"
SUBMISSION_DIR = PROJECT_DIR / "submission" / "ft09_finetune"

# One human attempt and one generated attempt from every level.
# A whole attempt stays in one split.
ORIGINAL_VALIDATION_ATTEMPTS = {
    (level, attempt)
    for level in range(1, 6)
    for attempt in (103, 302)
}

READ_COLUMNS = (
    "level",
    "attempt",
    "step",
    "source",
    "valid",
    "action",
    "reasoning",
    "memory",
    "history",
    "grid_text",
    "image_before",
    "changed_cells",
    "level_solved",
)

SUBMISSION_REQUIREMENTS = {
    "notebook": PROJECT_DIR / "notebooks" / "04_finetuning.ipynb",
    "original_adapter": PROJECT_DIR / "finetune" / "original" / "adapter",
    "original_settings": PROJECT_DIR / "finetune" / "original" / "settings.json",
    "original_log": PROJECT_DIR / "finetune" / "original" / "trainer_state.json",
    "editor_adapter": PROJECT_DIR / "finetune" / "editor" / "adapter",
    "editor_settings": PROJECT_DIR / "finetune" / "editor" / "settings.json",
    "editor_log": PROJECT_DIR / "finetune" / "editor" / "trainer_state.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _one_line(value) -> str:
    return " ".join(str(value or "").split())


def _bytes(value) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, memoryview):
        return value.tobytes()
    raise TypeError(f"Expected PNG bytes, got {type(value).__name__}.")


def _history(value) -> list[str]:
    if value is None:
        return []
    return [str(item) for item in value]


def _duckdb_rows(path: Path) -> list[dict]:
    import duckdb

    columns = ", ".join(READ_COLUMNS)
    cursor = duckdb.execute(
        f"SELECT {columns} FROM read_parquet(?)",
        [str(path)],
    )
    names = [item[0] for item in cursor.description]
    return [dict(zip(names, record)) for record in cursor.fetchall()]


def read_rows(path: Path | str) -> list[dict]:
    """Read the step columns used for training. After-grids are not loaded."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        table = pq.read_table(path, columns=list(READ_COLUMNS))
        return table.to_pylist()
    except Exception as first_error:
        try:
            return _duckdb_rows(path)
        except ImportError:
            raise first_error
        except Exception as fallback_error:
            raise RuntimeError(
                f"Could not read {path.name} with pyarrow ({first_error}) "
                f"or DuckDB ({fallback_error})."
            ) from first_error


def _grouped_attempts(rows: list[dict]) -> dict[tuple[int, int], list[dict]]:
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    seen = set()
    for row in rows:
        key = (int(row["level"]), int(row["attempt"]), int(row["step"]))
        if key in seen:
            raise ValueError(f"Duplicate step {key}.")
        seen.add(key)
        groups[(key[0], key[1])].append(row)
    for group in groups.values():
        group.sort(key=lambda row: int(row["step"]))
    return groups


def _target_text(reasoning: str, action: str, memory: str) -> str:
    lines = [f"REASONING: {reasoning}", f"ACTION: {action}"]
    if memory:
        lines.append(f"MEMORY: {memory}")
    return "\n".join(lines)


def _open_png(blob: bytes) -> Image.Image:
    if not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The screenshot is not a PNG.")
    with Image.open(BytesIO(blob)) as image:
        image.load()
        if image.format != "PNG":
            raise ValueError(f"Expected a PNG screenshot, found {image.format}.")
        return image.convert("RGB")


def convert_attempt(rows: list[dict], *, kind: str) -> list[dict]:
    """Convert one complete attempt. Rows must already be in step order."""
    examples = []
    memory_before = ""
    previous_step = None
    for row in rows:
        if not bool(row["valid"]) or not _one_line(row.get("action")):
            memory_before = _one_line(row.get("memory"))
            previous_step = int(row["step"])
            continue
        reasoning = _one_line(row.get("reasoning"))
        action = _one_line(row.get("action"))
        memory = _one_line(row.get("memory"))
        history = _history(row.get("history"))
        grid_text = str(row.get("grid_text") or "").strip()
        if not reasoning or not action or not grid_text or not row.get("image_before"):
            raise ValueError(
                f"Level {row['level']} attempt {row['attempt']} step {row['step']} "
                "is missing reasoning, an action, the text grid, or the screenshot."
            )
        user_text = build_turn_text(grid_text, history, memory_before)
        target = _target_text(reasoning, action, memory)
        current_outcome = (
            f"{action} | changed cells: {int(row['changed_cells'])} "
            f"| level solved: {'yes' if bool(row['level_solved']) else 'no'}"
        )
        examples.append(
            {
                "kind": kind,
                "level": int(row["level"]),
                "attempt": int(row["attempt"]),
                "step": int(row["step"]),
                "source": str(row.get("source") or ""),
                "messages": [
                    {"role": "system", "content": GAME_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": user_text},
                        ],
                    },
                    {"role": "assistant", "content": target},
                ],
                "image_png": _bytes(row["image_before"]),
                "memory_before": memory_before,
                "history": history,
                "current_outcome": current_outcome,
                "flattened": (
                    reasoning != str(row.get("reasoning") or "").strip()
                    or memory != str(row.get("memory") or "").strip()
                    or action != str(row.get("action") or "").strip()
                ),
                "gapped": previous_step is not None and int(row["step"]) != previous_step + 1,
            }
        )
        memory_before = memory
        previous_step = int(row["step"])
    return examples


def _split_for(level: int, attempt: int, validation_attempts: set[tuple[int, int]]) -> str:
    if (level, attempt) in validation_attempts:
        return "validation"
    return "training"


def convert_rows(rows: list[dict], *, kind: str, validation_attempts: set[tuple[int, int]]) -> list[dict]:
    examples = []
    for (level, attempt), group in sorted(_grouped_attempts(rows).items()):
        for example in convert_attempt(group, kind=kind):
            example["split"] = _split_for(level, attempt, validation_attempts)
            examples.append(example)
    return examples


def trainer_messages(example: dict) -> list[dict]:
    """Conversation for the trainer, with the screenshot attached to the user turn."""
    image = _open_png(example["image_png"])
    system, user, assistant = example["messages"]
    return [
        system,
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                user["content"][1],
            ],
        },
        assistant,
    ]


def check_examples(examples: list[dict]) -> dict:
    """Open every screenshot and check that each conversation can be parsed."""
    problems = []
    flattened = 0
    gapped = []
    opened = 0
    for example in examples:
        label = f"level {example['level']} attempt {example['attempt']} step {example['step']}"
        try:
            image = _open_png(example["image_png"])
            image.close()
            opened += 1
        except Exception as exc:
            problems.append(f"{label}: image: {exc}")
        messages = example["messages"]
        roles = [message["role"] for message in messages]
        if roles != ["system", "user", "assistant"]:
            problems.append(f"{label}: unexpected roles {roles}")
        if messages[0]["content"] != GAME_PROMPT:
            problems.append(f"{label}: system prompt differs from the baseline prompt")
        user_parts = messages[1]["content"]
        if [part.get("type") for part in user_parts] != ["image", "text"]:
            problems.append(f"{label}: user turn is not an image followed by text")
        user_text = user_parts[1].get("text", "")
        if "Text grid of the current board:" not in user_text or "Previous click:" not in user_text:
            problems.append(f"{label}: user text is missing the grid or the previous click")
        if example["current_outcome"] in user_text and example["current_outcome"] not in example["history"]:
            problems.append(f"{label}: the current click result is in the input")
        if "grid_after" in example or "image_after" in example:
            problems.append(f"{label}: an after-image field is present")
        expected_previous = example["history"][-1] if example["history"] else "None. This is the first turn."
        if f"Previous click: {expected_previous}" not in user_text:
            problems.append(f"{label}: previous click does not match the stored history")
        if example["memory_before"]:
            if f"Model's memory from this run: {example['memory_before']}" not in user_text:
                problems.append(f"{label}: input memory does not match the previous step")
        elif "Model's memory from this run:" in user_text:
            problems.append(f"{label}: the first step includes a memory note")
        parsed = parse_answer(messages[2]["content"])
        if parsed is None:
            problems.append(f"{label}: target does not match REASONING / ACTION / MEMORY")
        else:
            _, x, y, _memory = parsed
            action_parts = messages[2]["content"].splitlines()[1].split()
            if action_parts != ["ACTION:", "ACTION6", str(x), str(y)]:
                problems.append(f"{label}: parsed coordinates do not match the action")
        if example["flattened"]:
            flattened += 1
        if example["gapped"]:
            gapped.append(
                {"level": example["level"], "attempt": example["attempt"], "step": example["step"]}
            )
    if problems:
        raise ValueError("Training conversion failed:\n" + "\n".join(problems[:20]))
    return {
        "examples": len(examples),
        "images_opened": opened,
        "targets_parsed": len(examples),
        "fields_flattened_to_one_line": flattened,
        "steps_following_a_gap": gapped,
        "outcome_leaks": 0,
        "missing_fields": 0,
    }


def _attempt_summary(examples: list[dict], split: str) -> list[dict]:
    counts: dict[tuple[int, int, str], int] = defaultdict(int)
    for example in examples:
        if example["split"] != split:
            continue
        counts[(example["level"], example["attempt"], example["source"])] += 1
    return [
        {"level": level, "attempt": attempt, "source": source, "steps": steps}
        for (level, attempt, source), steps in sorted(counts.items())
    ]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def original_examples() -> list[dict]:
    rows = read_rows(ORIGINAL_PARQUET)
    found = {(int(row["level"]), int(row["attempt"])) for row in rows}
    missing = sorted(ORIGINAL_VALIDATION_ATTEMPTS - found)
    if missing:
        raise ValueError(f"Validation attempts are missing from the merged dataset: {missing}")
    outside = sorted(level for level, _attempt in found if level not in range(1, 6))
    if outside:
        raise ValueError(f"Original data contains levels outside 1–5: {outside}")
    return convert_rows(
        rows,
        kind="original",
        validation_attempts=ORIGINAL_VALIDATION_ATTEMPTS,
    )


def prepare_original_dataset() -> dict:
    """Write the fixed Levels 1–5 split and the conversion report."""
    examples = original_examples()
    check = check_examples(examples)
    training = _attempt_summary(examples, "training")
    validation = _attempt_summary(examples, "validation")
    manifest = {
        "dataset": str(ORIGINAL_PARQUET.relative_to(PROJECT_DIR)).replace("\\", "/"),
        "sha256": _sha256(ORIGINAL_PARQUET),
        "rule": (
            "Validation is the complete attempts 103 and 302 on each of levels 1–5. "
            "Every other attempt is training. Steps from one attempt are never divided."
        ),
        "excluded": "model_raw is not in the merged file. Level 6 is not included.",
        "training_attempts": training,
        "validation_attempts": validation,
    }
    _write_json(SPLIT_PATH, manifest)
    report = {
        "original": {
            **check,
            "training_attempts": len(training),
            "validation_attempts": len(validation),
            "training_steps": sum(item["steps"] for item in training),
            "validation_steps": sum(item["steps"] for item in validation),
            "split_file": str(SPLIT_PATH.relative_to(PROJECT_DIR)).replace("\\", "/"),
        }
    }
    _write_json(REPORT_PATH, report)
    return report


def _editor_files() -> list[Path]:
    if not EDITOR_DIR.is_dir():
        return []
    return sorted(path for path in EDITOR_DIR.rglob("*.parquet") if path.is_file())


def editor_validation_attempts(rows: list[dict]) -> tuple[set[tuple[int, int]], list[str]]:
    """Hold out the highest attempt id of each editor level when another attempt exists."""
    by_level = defaultdict(set)
    for row in rows:
        level = int(row["level"])
        if level in range(1, 7):
            raise ValueError(
                f"Editor file uses level {level}. Editor levels need identifiers outside 1–6."
            )
        by_level[level].add(int(row["attempt"]))
    chosen = set()
    notes = []
    for level, attempts in sorted(by_level.items()):
        if len(attempts) < 2:
            notes.append(
                f"Level {level} has one attempt, so it stays in training until a second complete attempt exists."
            )
            continue
        chosen.add((level, max(attempts)))
    return chosen, notes


def prepare_editor_dataset() -> dict:
    """Convert editor Parquet files when they exist. The original split is not changed."""
    files = _editor_files()
    if not files:
        status = {
            "status": "waiting",
            "directory": str(EDITOR_DIR.relative_to(PROJECT_DIR)).replace("\\", "/"),
            "detail": "No editor-level Parquet files yet. The same conversion runs when they are added.",
        }
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
        report["editor"] = status
        _write_json(REPORT_PATH, report)
        return status
    rows = []
    for path in files:
        for row in read_rows(path):
            row["source_file"] = str(path.relative_to(PROJECT_DIR)).replace("\\", "/")
            rows.append(row)
    validation, notes = editor_validation_attempts(rows)
    examples = convert_rows(rows, kind="editor", validation_attempts=validation)
    check = check_examples(examples)
    training = _attempt_summary(examples, "training")
    held_out = _attempt_summary(examples, "validation")
    manifest = {
        "files": [str(path.relative_to(PROJECT_DIR)).replace("\\", "/") for path in files],
        "sha256": {str(path.relative_to(PROJECT_DIR)).replace("\\", "/"): _sha256(path) for path in files},
        "rule": (
            "For each editor level with at least two attempts, the highest attempt id is validation. "
            "All steps of an attempt stay together. Editor rows stay out of the Levels 1–5 file."
        ),
        "notes": notes,
        "training_attempts": training,
        "validation_attempts": held_out,
    }
    _write_json(EDITOR_SPLIT_PATH, manifest)
    status = {
        "status": "ready",
        **check,
        "files": manifest["files"],
        "notes": notes,
        "training_steps": sum(item["steps"] for item in training),
        "validation_steps": sum(item["steps"] for item in held_out),
        "split_file": str(EDITOR_SPLIT_PATH.relative_to(PROJECT_DIR)).replace("\\", "/"),
    }
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    report["editor"] = status
    _write_json(REPORT_PATH, report)
    return status


def _public_example(example: dict) -> dict:
    """Drop check-only fields so the current click result cannot be used as model input."""
    return {
        "kind": example["kind"],
        "level": example["level"],
        "attempt": example["attempt"],
        "step": example["step"],
        "source": example["source"],
        "split": example["split"],
        "messages": example["messages"],
        "image_png": example["image_png"],
    }


def _load_manifest_examples(manifest_path: Path, parquet_paths: list[Path], kind: str) -> tuple[list[dict], list[dict]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if kind == "original":
        current = _sha256(parquet_paths[0])
        if current != manifest["sha256"]:
            raise ValueError("The merged dataset changed. Run prepare_original_dataset() again before training.")
        validation = {
            (item["level"], item["attempt"]) for item in manifest["validation_attempts"]
        }
        examples = convert_rows(read_rows(parquet_paths[0]), kind=kind, validation_attempts=validation)
    else:
        for path in parquet_paths:
            key = str(path.relative_to(PROJECT_DIR)).replace("\\", "/")
            if _sha256(path) != manifest["sha256"][key]:
                raise ValueError(f"{key} changed. Run prepare_editor_dataset() again before training.")
        rows = []
        for path in parquet_paths:
            rows.extend(read_rows(path))
        validation = {
            (item["level"], item["attempt"]) for item in manifest["validation_attempts"]
        }
        examples = convert_rows(rows, kind=kind, validation_attempts=validation)
    training = [_public_example(example) for example in examples if example["split"] == "training"]
    held_out = [_public_example(example) for example in examples if example["split"] == "validation"]
    return training, held_out


def load_original_splits() -> tuple[list[dict], list[dict]]:
    """Return ``(training, validation)`` conversations for Levels 1–5."""
    if not SPLIT_PATH.exists():
        prepare_original_dataset()
    return _load_manifest_examples(SPLIT_PATH, [ORIGINAL_PARQUET], "original")


def load_editor_splits() -> tuple[list[dict], list[dict]]:
    """Return editor conversations, kept separate from Levels 1–5."""
    if not EDITOR_SPLIT_PATH.exists():
        status = prepare_editor_dataset()
        if status.get("status") != "ready":
            raise FileNotFoundError(status["detail"])
    files = [PROJECT_DIR / Path(item) for item in json.loads(EDITOR_SPLIT_PATH.read_text(encoding="utf-8"))["files"]]
    return _load_manifest_examples(EDITOR_SPLIT_PATH, files, "editor")


def submission_status() -> dict:
    """Say which Person 3 outputs are present. This does not create missing files."""
    missing = []
    present = []
    for name, path in SUBMISSION_REQUIREMENTS.items():
        if name.endswith("_adapter"):
            ready = (path / "adapter_config.json").is_file() and any(path.glob("adapter_model.*"))
        else:
            ready = path.is_file()
        (present if ready else missing).append(name)
    return {"status": "ready" if not missing else "waiting", "present": present, "missing": missing}


def assemble_submission(output_dir: Path | str = SUBMISSION_DIR) -> Path:
    """Copy the conversion outputs and Person 3's notebook, adapters, settings and logs."""
    status = submission_status()
    if status["missing"]:
        raise FileNotFoundError(
            "The submission package needs Person 3's files: " + ", ".join(status["missing"])
        )
    output = Path(output_dir)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    shutil.copy2(PROJECT_DIR / "training_data.py", output / "training_data.py")
    shutil.copy2(SPLIT_PATH, output / "training_splits.json")
    if EDITOR_SPLIT_PATH.exists():
        shutil.copy2(EDITOR_SPLIT_PATH, output / "editor_training_splits.json")
    if REPORT_PATH.exists():
        shutil.copy2(REPORT_PATH, output / "training_conversion_report.json")
    for name, path in SUBMISSION_REQUIREMENTS.items():
        destination = output / name
        if path.is_dir():
            shutil.copytree(path, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    return output


def prepare_person2_outputs() -> dict:
    """Prepare the original split, check for editor data, and record the submission state."""
    report = prepare_original_dataset()
    report["editor"] = prepare_editor_dataset()
    report["submission"] = submission_status()
    _write_json(REPORT_PATH, report)
    return report
