"""The review's own outputs, judged as they stand (suite `review`).

The stage-wise suites rebuild extraction, risk of bias and synthesis with the agent on the gold includes, so a
person's work in the human-in-the-loop condition is not in them. This suite reads the evaluated review itself, the
same way in both conditions, so the two can be compared on what each actually produced:

  extraction    every reported value of each included study against that study's own text (one judge call per
                study, SOURCE_CHECK_STUDY), not against the sentences it cites: a value a person corrected keeps
                the agent's citation, and would otherwise be marked down for being right.
  risk of bias  share of domain judgments whose cited evidence was located in the source; drafts a person confirmed
                or edited.
  synthesis     every active statement against the review's own extraction data it cites (as the stage-wise
                synthesis test does).

Values, assessments and statements a person edited or confirmed are counted apart, so the reader can see what
the people changed. Nothing is written to the review.
"""
from __future__ import annotations

from collections import Counter

from .. import prompts
from ..context import Ctx
from ..evidence import grounding_summary, packed
from ..graph import human_pinned
from . import synthesis_eval
from .common import Judge, short


def _extraction(ctx: Ctx, judge: Judge, inc: list[str], max_studies: int | None) -> dict:
    """Judge extracted values against source texts and group results by author."""
    st = ctx.store
    desc = {f["name"]: f.get("description", "") for f in ctx.topic.get("extraction_fields") or []}
    labels, by_who, by_source = Counter(), {"person": Counter(), "agent": Counter()}, {}
    issues, studies = [], 0
    for rid in (inc if not max_studies else inc[:max_studies]):
        n = st.get(f"ext:{rid}")
        if not n:
            continue
        fields = {k: v for k, v in n["data"]["fields"].items() if not str(v.get("value", "NR")).strip().upper().startswith("NR")}
        if not fields:
            continue
        text, kind = st.text_of(rid)
        items = "\n".join(f"- name: {k}\n  description: {desc.get(k, '')}\n  VALUE: {v['value']}" for k, v in fields.items())
        res = judge("review_value", prompts.SOURCE_CHECK_STUDY.format(rid=rid, items=items, kind=kind,
                                                                       source=packed(text, 40000)), "items", {"rid": rid})
        studies += 1
        for it in res.get("items", []) if isinstance(res.get("items"), list) else []:
            name, lab = it.get("name"), it.get("label")
            if name not in fields:
                continue
            who = "person" if isinstance(fields[name].get("edited"), dict) else "agent"
            labels[lab] += 1
            by_who[who][lab] += 1
            by_source.setdefault(kind, Counter())[lab] += 1
            if lab in ("partially_supported", "unsupported"):
                issues.append({"rid": rid, "field": name, "label": lab, "by": who, "issue": short(it.get("issue", ""), 300)})
    total = sum(labels.values())
    rate = lambda c: round(c["supported"] / sum(c.values()), 3) if sum(c.values()) else None
    return {"studies_judged": studies, "values_judged": total, "counts": dict(labels), "supported_rate": rate(labels),
            "by_who": {w: {"n": sum(c.values()), "counts": dict(c), "supported_rate": rate(c)} for w, c in by_who.items()},
            "by_source_kind": {k: dict(c) for k, c in by_source.items()}, "issue_examples": issues[:15]}


def _rob(ctx: Ctx, inc: list[str]) -> dict:
    """Summarize assessment evidence and human involvement for included studies."""
    st = ctx.store
    nodes = [st.get(f"rob:{rid}") for rid in inc if st.get(f"rob:{rid}")]
    ev = [e for n in nodes for e in n["evidence"]]
    return {"assessments": len(nodes), "evidence": grounding_summary(ev),
            "confirmed_or_edited_by_a_person": sum(1 for n in nodes if human_pinned(n))}


def run(ctx: Ctx, judge: Judge, max_studies: int | None = None) -> dict:
    """Evaluate the review's current extraction, bias, and synthesis outputs."""
    inc = ctx.store.included_ids()
    syn = synthesis_eval.run(ctx, judge, {"what": "the review's own synthesis and extraction data, as they stand",
                                          "supplied": False})
    pinned = {n["id"] for n in ctx.store.by_type("synthesis", active_only=True) if human_pinned(n)}
    syn["edited_by_a_person"] = sum(1 for r in syn["statements"] if f"syn:{r['id']}" in pinned or r["id"] in pinned)
    return {"input": "the evaluated review itself (not supplied): its included studies and their outputs",
            "included_studies": len(inc),
            "extraction": _extraction(ctx, judge, inc, max_studies),
            "risk_of_bias": _rob(ctx, inc),
            "synthesis": syn}
