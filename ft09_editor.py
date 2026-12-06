"""Editable FT09 templates, manual testing and editor-attempt recording."""
from __future__ import annotations

import ast
from contextlib import chdir
from copy import copy
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import ft09_shared as ft
from data_pipeline import RENDER_SCALE, image_to_png_bytes, make_record, write_parquet

EDITOR_ID = "ft09edit"
VERSION = "0d8bbf25"
BASE_LEVELS = {101: 2, 102: 3, 103: 4}
LEVEL_INDICES = {level: i for i, level in enumerate(BASE_LEVELS)}


def _root(project_dir=None):
    return Path(project_dir or Path(__file__).resolve().parent).resolve()


def _paths(project_dir=None):
    root = _root(project_dir)
    return root, root / "environment_files" / EDITOR_ID / VERSION


def _level_nodes(source):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "levels" for target in node.targets
        ) and isinstance(node.value, ast.List):
            return node, node.value.elts
    raise ValueError("The game source must contain levels = [...].")


def create_editable_copy(project_dir=None):
    """Create three starting templates once; never overwrite existing edits."""
    root, folder = _paths(project_dir)
    destination = folder / "ft09.py"
    if folder.exists():
        if not destination.is_file() or not (folder / "metadata.json").is_file():
            raise FileExistsError(f"Incomplete editable copy at {folder}; inspect it before continuing.")
        return destination
    original = root / "environment_files" / "ft09" / VERSION
    source = (original / "ft09.py").read_text()
    assignment, nodes = _level_nodes(source)
    blocks = []
    for level, base in BASE_LEVELS.items():
        expression = ast.get_source_segment(source, nodes[base - 1])
        expression, count = re.subn(r'\bname="[^"]*"', f'name="editor_{level}"', expression)
        if count != 1:
            raise ValueError(f"Could not name the template for editor level {level}.")
        blocks.append(f"    # Editor {level}: starting template from original Level {base}.\n    " + expression + ",")
    lines = source.splitlines(keepends=True)
    source = "".join(lines[:assignment.lineno - 1]) + "levels = [\n" + "\n".join(blocks) + "\n]\n" + "".join(lines[assignment.end_lineno:])
    compile(source, str(destination), "exec")
    metadata = json.loads((original / "metadata.json").read_text())
    metadata.update(game_id=f"{EDITOR_ID}-{VERSION}", title="FT09 editor levels", class_name="Ft09")
    # Original benchmark action counts do not describe the new puzzles.
    metadata.pop("baseline_actions", None)
    metadata.pop("local_dir", None)
    folder.mkdir(parents=True, exist_ok=False)
    destination.write_text(source)
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return destination


def _signature(node):
    node = copy(node)
    if isinstance(node, ast.Call):
        node.keywords = [kw for kw in node.keywords if kw.arg != "name"]
    return ast.dump(node, include_attributes=False)


def _sprites_signature(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "sprites" for t in node.targets
        ):
            return ast.dump(node.value, include_attributes=False)
    return ""


def level_status(project_dir=None):
    """Show definition locations and whether a level still matches its template."""
    root, folder = _paths(project_dir)
    source = (folder / "ft09.py").read_text()
    original = (root / "environment_files" / "ft09" / VERSION / "ft09.py").read_text()
    _, edited = _level_nodes(source)
    _, bases = _level_nodes(original)
    if len(edited) != len(BASE_LEVELS):
        raise ValueError("Keep three editor levels in the order 101, 102, 103.")
    same_sprites = _sprites_signature(source) == _sprites_signature(original)
    return [dict(level=level, index=index, based_on=BASE_LEVELS[level],
                 line=edited[index].lineno,
                 template=same_sprites and _signature(edited[index]) == _signature(bases[BASE_LEVELS[level] - 1]))
            for level, index in LEVEL_INDICES.items()]


class EditorGame(ft.FT09Game):
    def __init__(self, level, project_dir=None):
        if level not in LEVEL_INDICES:
            raise ValueError("Choose editor level 101, 102 or 103.")
        self.root, self.folder = _paths(project_dir)
        self.level = level
        self.source = self.folder / "ft09.py"
        if not self.source.is_file():
            raise FileNotFoundError("Run create_editable_copy() first.")
        compile(self.source.read_text(), str(self.source), "exec")
        import arc_agi
        import arc_agi.local_wrapper as local
        from arc_agi import OperationMode
        # Match the Lab 2 reload workflow, clearing only this edited game's cache.
        prefix = str(self.source.resolve()) + "::"
        with local._game_class_cache_lock:
            for key in list(local._game_class_cache):
                if key.startswith(prefix):
                    local._game_class_cache.pop(key)
        with chdir(self.root):
            self.arcade = arc_agi.Arcade(
                operation_mode=OperationMode.OFFLINE,
                environments_dir=str(self.root / "environment_files"),
                recordings_dir=str(self.root / "recordings" / "editor"),
            )
            super().__init__(self.arcade, game_id=EDITOR_ID)
        self.solved = False
        self.initial_completed = 0

    def reset(self):
        with chdir(self.root):
            start = self.env.reset()
        if start is None:
            raise RuntimeError("The edited game did not reset. Check the SDK error above.")
        self.env._game.set_level(LEVEL_INDICES[self.level])
        self.obs = copy(start)
        self.obs.frame = [self.env._game.camera.render(self.env._game.current_level.get_sprites())]
        if self.env._game.cgj():
            raise ValueError("All clues are already satisfied at reset. Make the starting puzzle unsolved.")
        self.initial_completed = self.obs.levels_completed
        self.solved = False
        return self.obs

    def step(self, x, y):
        if self.solved or self.done():
            raise RuntimeError("This attempt has ended. Reset before another attempt.")
        if type(x) is not int or type(y) is not int or not (0 <= x < 64 and 0 <= y < 64):
            raise ValueError("Click coordinates must be integers from 0 to 63.")
        with chdir(self.root):
            obs = super().step(x, y)
        if obs is None:
            raise RuntimeError("The SDK did not return an observation.")
        self.solved = obs.levels_completed > self.initial_completed or obs.state.name == "WIN"
        return obs


class EditorSession:
    """One manual test or recorded attempt; writing never changes the original data."""
    def __init__(self, level, *, attempt=None, source="human", max_steps=100,
                 project_dir=None, allow_template=False):
        if level not in LEVEL_INDICES:
            raise ValueError("Choose editor level 101, 102 or 103.")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        if source not in {"human", "llm-assisted"}:
            raise ValueError("source must be human or llm-assisted.")
        self.root, _ = _paths(project_dir)
        self.level, self.attempt, self.source = level, attempt, source
        self.limit, self.output = max_steps, None
        if attempt is not None:
            if type(attempt) is not int or not 1 <= attempt <= 32767:
                raise ValueError("Use a positive attempt ID up to 32767.")
            if not allow_template and next(s for s in level_status(self.root) if s["level"] == level)["template"]:
                raise ValueError("This is still an original-level template. Edit and test your new puzzle first.")
            self.output = self.root / "dataset" / "editor" / f"ft09_editor_{level}_attempt_{attempt:03d}.parquet"
            if self.output.exists():
                raise FileExistsError(f"{self.output.name} already exists. Use another attempt ID.")
        self.game = EditorGame(level, self.root)
        self.obs = self.game.reset()
        self.initial_frame = self.obs.frame[-1].copy()
        self.source_hash = hashlib.sha256(self.game.source.read_bytes()).hexdigest()
        self.records, self.history, self.clicks = [], [], []
        self.pending = False
        self.finished = False
        self.widget = None

    @property
    def solved(self):
        return self.game.solved

    def apply(self, x, y, reasoning="", memory=""):
        if self.finished:
            raise RuntimeError("This attempt has ended.")
        if self.pending:
            raise RuntimeError("Save the pending move before applying another click.")
        if hashlib.sha256(self.game.source.read_bytes()).hexdigest() != self.source_hash:
            raise RuntimeError("The edited game source changed. Start a fresh attempt.")
        if self.output and not reasoning.strip():
            raise ValueError("Enter the reason before executing the click.")
        if self.output and not self.records and self.output.exists():
            raise FileExistsError("Another session already saved this attempt ID.")
        before = self.obs.frame[-1].copy()
        image = self.game.render(scale=RENDER_SCALE)
        self.obs = self.game.step(x, y)
        self.clicks.append([x, y])
        if self.output:
            row = make_record(
                level=self.level, attempt=self.attempt, step=len(self.records) + 1,
                temperature=0.0, image=image, grid_before=before, grid_after=self.obs.frame[-1],
                grid_text=ft.grid_to_text(before), history=list(self.history),
                reasoning=reasoning.strip(), memory=memory.strip(), action=f"ACTION6 {x} {y}",
                valid=True, retries=0, changed_cells=int(np.count_nonzero(before != self.obs.frame[-1])),
                state=self.obs.state.name, level_solved=self.solved, completion_tokens=0, source=self.source,
            )
            row["temperature"] = None
            self.records.append(row)
            self.pending = True
            self.retry_save()
        else:
            changed = int(np.count_nonzero(before != self.obs.frame[-1]))
            self.history.append(f"ACTION6 {x} {y} | changed cells: {changed} | level solved: {'yes' if self.solved else 'no'}")
            self.finished = self.solved or self.game.done() or len(self.clicks) >= self.limit
        return self.obs

    def retry_save(self):
        if not self.pending:
            return
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.output.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            write_parquet(self.records, temporary)
            temporary.replace(self.output)
        finally:
            temporary.unlink(missing_ok=True)
        row = self.records[-1]
        self.history.append(f"{row['action']} | changed cells: {row['changed_cells']} | level solved: {'yes' if row['level_solved'] else 'no'}")
        self.pending = False
        self.finished = self.solved or self.game.done() or len(self.clicks) >= self.limit


    def reset_manual(self):
        """Reload the source and reset a manual test without touching recordings."""
        if self.output is not None:
            raise ValueError("Start a new attempt ID instead of resetting a recording.")
        game = EditorGame(self.level, self.root)
        obs = game.reset()
        self.game, self.obs = game, obs
        self.initial_frame = obs.frame[-1].copy()
        self.source_hash = hashlib.sha256(game.source.read_bytes()).hexdigest()
        self.records, self.history, self.clicks = [], [], []
        self.pending = self.finished = False


def controls(session):
    """Direct clicks for solving; select-and-confirm clicks when recording."""
    import ipywidgets as widgets
    from ipyevents import Event
    board = widgets.Image(value=image_to_png_bytes(session.game.render()), format="png")
    board.layout = widgets.Layout(width="512px", max_width="100%")
    title = widgets.Label(value=f"Editor level {session.level}" + (f" · attempt {session.attempt}" if session.output else " · manual test"))
    action = widgets.Text(placeholder="x y, for example 30 24", description="Click:")
    reason = widgets.Textarea(description="Reason:", layout=widgets.Layout(width="100%", height="85px"))
    memory = widgets.Textarea(description="Memory:", layout=widgets.Layout(width="100%", height="85px"))
    apply = widgets.Button(description="Apply click", button_style="primary", disabled=True)
    finish = widgets.Button(description="Finish")
    reset = widgets.Button(description="Reset level")
    status = widgets.Label(value=(
        "Click the image or enter coordinates, then add a reason and apply."
        if session.output else "Click a tile to play. Reset level starts a fresh test."
    ))
    events = Event(source=board, watched_events=["click"])
    last_manual_click = dict(position=None, stamp=None, received=None)

    def position():
        m = re.fullmatch(r"\s*(\d+)[,\s]+(\d+)\s*", action.value)
        if m and all(0 <= int(v) < 64 for v in m.groups()):
            return tuple(map(int, m.groups()))
        return None

    def update(change=None):
        apply.disabled = session.finished or (not session.pending and (position() is None or bool(session.output and not reason.value.strip())))

    def select(event):
        if session.finished or session.pending:
            return
        x, y = event.get("dataX"), event.get("dataY")
        image = session.game.render()
        if x is not None and y is not None and 0 <= x < image.width and 0 <= y < image.height:
            coordinates = (int(x * 64 / image.width), int(y * 64 / image.height))
            if session.output is None:
                stamp = event.get("timeStamp")
                stamp = float(stamp) if isinstance(stamp, (int, float)) else None
                received = time.monotonic()
                if coordinates == last_manual_click["position"]:
                    if stamp is not None and last_manual_click["stamp"] is not None:
                        elapsed = (stamp - last_manual_click["stamp"]) / 1000
                    else:
                        elapsed = received - last_manual_click["received"]
                    if 0 <= elapsed < 0.25:
                        status.value = "Duplicate click ignored. Wait briefly before clicking the same tile again."
                        return
                action.value = f"{coordinates[0]} {coordinates[1]}"
                previous_count = len(session.clicks)
                run(apply)
                if len(session.clicks) > previous_count:
                    last_manual_click.update(position=coordinates, stamp=stamp, received=received)
            else:
                action.value = f"{coordinates[0]} {coordinates[1]}"

    def run(button):
        if apply.disabled:
            return
        apply.disabled = True
        try:
            if session.pending:
                session.retry_save()
            else:
                session.apply(*position(), reasoning=reason.value, memory=memory.value)
        except Exception as exc:
            status.value = str(exc)
            apply.description = "Retry save" if session.pending else "Apply click"
            action.disabled = reason.disabled = memory.disabled = session.pending
            finish.disabled = session.pending
            update()
            return
        board.value = image_to_png_bytes(session.game.render())
        status.value = session.history[-1] + (f" · saved {len(session.records)} moves" if session.output else "")
        action.value = reason.value = memory.value = ""
        apply.description = "Apply click"
        action.disabled = reason.disabled = memory.disabled = session.finished
        finish.disabled = session.finished
        if session.finished:
            events.watched_events = []
            status.value += " · " + ("Solved." if session.solved else "Attempt ended.")
        update()

    def end(button):
        if not session.pending:
            session.finished = True
            events.watched_events = []
            action.disabled = reason.disabled = memory.disabled = finish.disabled = True
            status.value = f"Finished. {len(session.records)} moves saved." if session.output else "Manual test finished."
            update()

    def restart(button):
        try:
            session.reset_manual()
        except Exception as exc:
            status.value = str(exc)
            return
        board.value = image_to_png_bytes(session.game.render())
        action.value = reason.value = memory.value = ""
        action.disabled = reason.disabled = memory.disabled = False
        finish.disabled = False
        last_manual_click.update(position=None, stamp=None, received=None)
        events.watched_events = ["click"]
        status.value = "Reset. Click a tile to play."
        update()

    events.on_dom_event(select)
    action.observe(update, names="value")
    reason.observe(update, names="value")
    apply.on_click(run)
    finish.on_click(end)
    reset.on_click(restart)
    children = [title, board]
    if session.output:
        children += [action, widgets.Label(value="Write reasoning and updated memory before applying the click. Memory can be empty."), reason, memory,
                     widgets.HBox([apply, finish])]
    else:
        children += [widgets.HBox([reset, finish])]
    children.append(status)
    session.widget = widgets.VBox(children)
    session._controls = dict(board=board, action=action, reason=reason, memory=memory,
                             apply=apply, finish=finish, reset=reset, events=events, status=status)
    return session.widget


def play_editor_level(level, project_dir=None):
    session = EditorSession(level, project_dir=project_dir)
    controls(session)
    return session


def record_editor_attempt(level, attempt, *, source="human", max_steps=100, project_dir=None):
    session = EditorSession(level, attempt=attempt, source=source, max_steps=max_steps, project_dir=project_dir)
    controls(session)
    return session


def verify_solution(session, *, save=False):
    """Replay a manually found solution, check reset, and optionally save its clicks."""
    if not session.solved:
        raise ValueError("Solve the level first; the game must report completion.")
    if hashlib.sha256(session.game.source.read_bytes()).hexdigest() != session.source_hash:
        raise ValueError("The source changed after this solution. Test the edited version again.")
    replay = EditorGame(session.level, session.root)
    start = replay.reset().frame[-1].copy()
    if not np.array_equal(start, session.initial_frame):
        raise ValueError("The reset board differs from the start of this test.")
    for index, (x, y) in enumerate(session.clicks):
        replay.step(x, y)
        if replay.solved and index != len(session.clicks) - 1:
            raise ValueError("The sequence includes clicks after completion.")
    if not replay.solved:
        raise ValueError("The saved clicks did not solve the reset level.")
    if not np.array_equal(replay.reset().frame[-1], start):
        raise ValueError("Reset did not reproduce the initial board.")
    result = dict(level=session.level, clicks=session.clicks, solved=True, source_sha256=session.source_hash)
    if save:
        folder = session.root / "docs" / "editor_solutions"
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"editor_{session.level}.json"
        if file.exists() and json.loads(file.read_text()) != result:
            raise FileExistsError(f"A different verified solution exists at {file}. Rename it before saving a replacement.")
        file.write_text(json.dumps(result, indent=2) + "\n")
        result["file"] = str(file)
    return result
