"""Claim 1 with people: the light reading study scored like the simulated reviewer.

Each participant reads one error set in one version (report_only or evidence_linked) per session, under a time
limit, and writes one row per error found in an answer sheet (one CSV per session):

    participant,set,version,session_start,session_end,time_found,location,error_type,description,proposed_correction

session_start and session_end (HH:MM) go on the first row; a session in which nothing was found is that one row with
the other columns empty. A flag is matched to the set's planted errors and judged exactly as the simulated
reviewer's flags are (claim1.score: location match, then the judge decides whether it finds the error and whether
the correction is right); every unmatched flag is checked by the judge as a genuine error or a false alarm.
"""
from __future__ import annotations

import csv
from datetime import datetime

from ..context import Ctx
from . import claim1
from .common import Judge, wilson

COLUMNS = ["participant", "set", "version", "session_start", "session_end", "time_found", "location", "error_type",
           "description", "proposed_correction"]
VERSIONS = ("report_only", "evidence_linked")


def _minutes(start: str, end: str) -> float | None:
    """Compute session minutes from clock times, allowing a midnight crossing."""
    try:
        a, b = (datetime.strptime(x.strip(), "%H:%M") for x in (start, end))
    except ValueError:
        return None
    m = (b - a).total_seconds() / 60
    return m + 24 * 60 if m < 0 else m          # a session that crossed midnight


def read_sheet(path: str) -> dict:
    """One session's answer sheet. Refused (ValueError) when a column is missing, the rows name more than one
    participant, set or version, or the version is not one of the two."""
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
    if not rows:
        raise ValueError(f"{path}: no rows; a session with nothing found is one row with its participant, set, "
                         "version and times")
    missing = [c for c in COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; the header is {','.join(COLUMNS)}")
    key = lambda r, c: (r.get(c) or "").strip()
    ids = {(key(r, "participant"), key(r, "set").upper(), key(r, "version").lower().replace("-", "_").replace(" ", "_"))
           for r in rows}
    if len(ids) != 1:
        raise ValueError(f"{path}: one session per sheet, but the rows name {sorted(ids)}")
    participant, set_id, version = ids.pop()
    if version not in VERSIONS:
        raise ValueError(f"{path}: version must be one of {VERSIONS}, not {version!r}")
    flags = [{c: key(r, c) for c in ("location", "error_type", "description", "proposed_correction", "time_found")}
             for r in rows if key(r, "location") or key(r, "description")]
    return {"file": str(path), "participant": participant, "set": set_id, "version": version,
            "minutes": _minutes(key(rows[0], "session_start"), key(rows[0], "session_end")), "flags": flags}


def score_sessions(sctx: Ctx, judge: Judge, planted_by_set: dict, sessions: list[dict], prev: dict | None = None) -> dict:
    """Score each session against its set's planted errors; a session imported again replaces its earlier score."""
    kept = {(s["participant"], s["set"], s["version"]): s for s in (prev or {}).get("sessions", [])}
    for s in sessions:
        planted = planted_by_set.get(s["set"])
        if planted is None:
            raise ValueError(f"{s['file']}: set {s['set']!r} is not in this run (sets: {sorted(planted_by_set)})")
        sc = claim1.score(sctx, judge, planted, s["flags"], sctx, max_genuine_checks=len(s["flags"]),
                          meta={"claim": "1-human", "participant": s["participant"], "set": s["set"],
                                "version": s["version"]})
        n_rep = sum(x["correction_correct"] for x in sc["per_error"])
        sc.update({k: s[k] for k in ("participant", "set", "version", "minutes", "file", "flags")})
        sc["minutes_per_resolved_error"] = round(s["minutes"] / n_rep, 1) if n_rep and s["minutes"] else None
        kept[(s["participant"], s["set"], s["version"])] = sc
    out = sorted(kept.values(), key=lambda x: (x["participant"], x["set"]))
    agg = {}
    for v in VERSIONS:
        runs = [r for r in out if r["version"] == v]
        if not runs:
            continue
        planted = sum(r["n_planted"] for r in runs)
        ident = sum(sum(x["identified"] for x in r["per_error"]) for r in runs)
        rep = sum(sum(x["correction_correct"] for x in r["per_error"]) for r in runs)
        by_type = {}
        for r in runs:
            for x in r["per_error"]:
                t = by_type.setdefault(x["type"], [0, 0])
                t[0] += x["identified"]
                t[1] += 1
        minutes = [r["minutes"] for r in runs if r["minutes"]]
        agg[v] = {"sessions": len(runs), "participants": sorted({r["participant"] for r in runs}),
                  "planted": planted, "identified": ident, "recall": round(ident / planted, 3) if planted else None,
                  "recall_95ci": wilson(ident, planted), "repaired": rep,
                  "repair_rate": round(rep / planted, 3) if planted else None,
                  "precision_est_mean": round(sum(r["precision_est"] or 0 for r in runs) / len(runs), 3),
                  "false_alarms_est_total": round(sum(r["false_alarms_est"] for r in runs), 2),
                  "flags_total": sum(r["n_flags"] for r in runs),
                  "recall_by_type": {k: f"{a}/{b}" for k, (a, b) in by_type.items()},
                  "minutes_total": round(sum(minutes), 1) if minutes else None,
                  "minutes_per_resolved_error": round(sum(minutes) / rep, 1) if minutes and rep else None}
    by_participant = {}
    for r in out:
        by_participant.setdefault(r["participant"], {})[r["version"]] = {"set": r["set"], "recall": r["recall"],
                                                                         "repair_rate": r["repair_rate"]}
    return {"sessions": out, "aggregate": agg, "by_participant": by_participant,
            "scoring": "the simulated reviewer's scoring (claim1.score) with the same judge; every unmatched flag "
                       "is checked as a genuine error or a false alarm",
            "note": "Each participant reads different sets in the two versions, so a comparison within one run is "
                    "between sets; pair the versions by participant across topics."}
