"""Settings that define a review are fixed once it has started.

The first time a review is saved, the review-defining settings (LOCKED: the topic, and the run-file settings marked
fixed in settings.SETTINGS: the human-involvement condition, sampling) are recorded in store.json (meta.config_lock). Every later load compares the
current config with that record and refuses to continue when they differ, whichever way the config was
edited (web interface, text editor, a changed include, --run-dir onto an existing folder). Nothing is
spent and no output is mixed.

Each stage's model cells (models.<stage>.writer and .verifier, as they resolve: config.model_for) are fixed the
same way once that stage has started (STAGE_STARTED); the cells of a stage that has not started can change freely.

Three ways on: revert the edit; make a new run file (its own runs/ folder); or accept the change on
purpose (`sragent accept-config --reason ...` or the web interface). An accepted change is written to
meta.config_changes and to provenance.jsonl, and the report and every evaluation of the run show it.
Other settings (budget, contact email, the models of stages not yet started, the feedback cells, feedback.*,
eval.*) can change at any time.
"""
from __future__ import annotations

import copy
import json
import time

from . import settings, stagespec

LOCKED = (
    "topic.key", "topic.question", "topic.seed_eligibility", "topic.protocol_file", "topic.screening_rules",
    "topic.records", "topic.extraction_fields", "topic.rob_tool_name", "topic.rob_domains",
) + settings.FIXED      # the run-file settings marked fixed in the one list of settings


# a stage with a model has started when its first output exists (stagespec.STAGES)
STAGE_STARTED = {s.key: s.started for s in stagespec.STAGES if s.llm}


# Compare resolved model settings, including inherited defaults, rather than raw YAML.
def cell(cfg: dict, stage: str, role: str) -> dict:
    """What is fixed of one model cell: provider, model and reasoning effort as they resolve."""
    from .config import model_for
    c = model_for(cfg, stage, role)
    return {"provider": c.get("provider"), "model": c.get("model"), "reasoning_effort": c.get("reasoning_effort")}


# Record every role belonging to a started stage under its dotted config key.
def cells(cfg: dict, stage: str) -> dict:
    """The fixed cells of a started stage, keyed models.<stage>.<role>."""
    return {f"models.{stage}.{r}": cell(cfg, stage, r) for r in stagespec.roles_of(stage)}


# Stage outputs determine when their model choices become fixed.
def started_stages(store) -> list[str]:
    """Identify stages whose first output fixes their model settings."""
    return [s for s, f in STAGE_STARTED.items() if f(store)]


class ConfigChanged(Exception):
    """The config differs from the settings recorded when the review started."""

    # Keep the structured differences available to CLI and UI callers.
    def __init__(self, changes: list[dict], run_dir=None):
        """Describe the recorded settings that differ from the current config."""
        self.changes, self.run_dir = changes, run_dir
        keys = ", ".join(c["key"] for c in changes)
        super().__init__(
            f"settings that define this review were changed after it started: {keys}. "
            "Revert the edit, make a new run file for the changed design, or accept the change on purpose "
            "(sragent accept-config --config <run file> --reason \"...\", or Accept in the web interface; "
            "it is recorded and shown in the report and evaluations).")


# Missing intermediate mappings are treated as absent values.
def _get(cfg: dict, dotted: str):
    """Look up a nested config value by its dotted key."""
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


# Normalize values to JSON-compatible data before storing and comparing them.
def locked_values(cfg: dict, stages=()) -> dict:
    """The review-defining settings as plain JSON values (the effective value where a default applies),
    plus the model cells of each given (started) stage."""
    out = {k: v for s in stages for k, v in cells(cfg, s).items()}
    for k in LOCKED:
        v = _get(cfg, k)
        if k == "topic.screening_rules" and v is None:
            # An omitted rule list means the built-in rules, not an empty list.
            from .rules import DEFAULT_RULES
            v = list(DEFAULT_RULES)
        out[k] = json.loads(json.dumps(v, default=str))
    return out


# Only stages already recorded in the lock are checked for model changes.
def _stages(recorded: dict) -> list[str]:
    """Find stages whose model cells are present in the recorded settings."""
    return list(dict.fromkeys(k.split(".")[1] for k in recorded if k.startswith("models.")))


# Compare recorded keys rather than locking stages that have not started yet.
def diff(recorded: dict, cfg: dict) -> list[dict]:
    """Compare recorded review settings and started-stage models with the current config."""
    now = locked_values(cfg, _stages(recorded))
    keys = [k for k in LOCKED if k in recorded] + [k for k in now if k.startswith("models.") and k in recorded]
    return [{"key": k, "old": recorded.get(k), "new": now[k]} for k in keys if recorded.get(k) != now[k]]


# Refuse changed settings before work can mix outputs from different designs.
def check(cfg: dict, store, run_dir=None) -> None:
    """Raise ConfigChanged when a started review's config no longer matches what it started with."""
    rec = (store.meta.get("config_lock") or {}).get("values")
    if rec:
        ch = diff(rec, cfg)
        if ch:
            raise ConfigChanged(ch, run_dir)


# Preserve earlier settings while adding model cells as stages begin.
def record_if_new(cfg: dict, store) -> None:
    """Called on every save: the first save of a review records its settings, and the first save after a
    stage has started records that stage's model cells."""
    lock = store.meta.get("config_lock")
    if not lock:
        lock = store.meta["config_lock"] = {"recorded": time.time(), "values": locked_values(cfg)}
    new = [s for s in started_stages(store) if s not in _stages(lock["values"])]
    for s in new:   # only the newly started stages; the settings recorded earlier are never overwritten here
        lock["values"].update(cells(cfg, s))


# Acceptance is explicit and leaves an audit trail explaining the change.
def accept(ctx, reason: str, actor: str = "user") -> list[dict]:
    """Accept the current config on purpose: record what changed and why, then continue with it."""
    from . import provenance
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("give a reason for changing the review's settings; it is recorded and shown in the report")
    rec = (ctx.store.meta.get("config_lock") or {}).get("values")
    if not rec:
        return []
    ch = diff(rec, ctx.cfg)
    if not ch:
        return []
    # Save the old and new values before replacing the baseline lock.
    entry = {"ts": time.time(), "actor": actor, "reason": reason, "changes": copy.deepcopy(ch)}
    ctx.store.meta.setdefault("config_changes", []).append(entry)
    ctx.store.meta["config_lock"] = {"recorded": time.time(), "values": locked_values(ctx.cfg, _stages(rec))}
    provenance.record(ctx, "config_change", "accepted", reason=reason, changes=ch)
    ctx.save()
    ctx.log(f"[config] accepted changed settings ({', '.join(c['key'] for c in ch)}): {reason}")
    return ch


# Most stores put metadata near the front; fall back to parsing the whole file.
def read_meta(store_path) -> dict:
    """store.json's meta without parsing the (large) nodes: it is written first."""
    from pathlib import Path
    p = Path(store_path)
    if not p.exists():
        return {}
    with open(p) as f:
        head = f.read(1 << 21)
    i = head.find('"meta":')
    if i >= 0:
        try:
            return json.JSONDecoder().raw_decode(head, head.index("{", i))[0]
        except ValueError:
            pass
    try:
        return json.loads(p.read_text()).get("meta", {})
    except ValueError:
        return {}


# An unstarted run has no recorded configuration to compare.
def pending(cfg: dict, run_dir) -> list[dict]:
    """Changes not yet accepted for the review in run_dir ([] when it has not started)."""
    from pathlib import Path
    rec = (read_meta(Path(run_dir) / "store.json").get("config_lock") or {}).get("values")
    return diff(rec, cfg) if rec else []


# Reports show the recorded writer for started stages, not a later configuration.
def models_by_stage(cfg: dict, store) -> list[tuple[str, str]]:
    """[(stages, "writer model (effort)")] grouped: the writer each started stage ran with (as recorded when it
    started), else the configured one."""
    from .config import STAGE_LABELS
    rec = (store.meta.get("config_lock") or {}).get("values") or {}
    groups: dict[str, list[str]] = {}
    for st in STAGE_STARTED:
        m = rec.get(f"models.{st}.writer") or cell(cfg, st, "writer")
        key = f"{m.get('model')}" + (f" ({m['reasoning_effort']} effort)" if m.get("reasoning_effort") else "")
        groups.setdefault(key, []).append(STAGE_LABELS[st].lower())
    return [(", ".join(v), k) for k, v in groups.items()]


# Expose a copy of the list so callers do not replace the stored collection.
def changes(store) -> list[dict]:
    """Return accepted configuration changes recorded for the review."""
    return list(store.meta.get("config_changes") or [])


# Flatten multiline values before placing them in a compact display.
def short(v, n: int = 160) -> str:
    """Format a configuration value as a compact single-line summary."""
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"
