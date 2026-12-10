"""End-to-end orchestration. The stages are a registry (REGISTRY): each knows how to run itself on a review,
skips finished work, and can be left out with `pipeline.skip_stages`. `sragent run --until <stage>` stops
after that stage; the order is the registry's order."""
from __future__ import annotations

from . import audit, stagespec
from . import state as review_state
from .context import Ctx
from .stages import extraction, fulltext, planning, report, rob, screening, search, synthesis


# Save the protocol before subsequent stages consume it.
def _protocol(ctx, state):
    """Load or draft the protocol and save the review."""
    with ctx.at("protocol"):
        state["protocol"] = planning.plan(ctx)
    ctx.save()


# An existing search is a checkpoint, so resuming does not issue it again.
def _search(ctx, state):
    """Run and save the search if it has not already completed."""
    if ctx.store.get("search") is None:
        with ctx.at("search"):
            search.search(ctx, state["protocol"])
        ctx.save()


# A protocol change may invalidate decisions even after ordinary screening finishes.
def _screen(ctx, state):
    """Screen records, update stale decisions, and run any enabled audit."""
    with ctx.at("screen"):
        screening.screen_all(ctx, state["protocol"])
        # records screened before the protocol changed: re-assessed on the changed criteria only
        from . import engine
        p = engine.plan(ctx)
        if any(i["type"] in ("screen", "eligibility") and i["action"] in ("recompute", "rederive") for i in p["items"]):
            cs = engine.execute(ctx, {"id": "pipeline_screen", "changes": []}, tag="pipeline", render=False, max_rounds=1)
            ctx.log(f"[screen] protocol changed since screening: {p['summary']}; "
                    f"{len([c for c in cs['changes'] if c['node'].startswith('screen:')])} decisions re-derived")
    if audit.wanted(ctx, "screen"):          # pipeline.stage_audits: exclusions that may be eligible, read again
        audit.screen_audit(ctx, state["protocol"])


# Retrieval is separate from the model-assisted full-text eligibility stage.
def _retrieve(ctx, state):
    """Retrieve full texts for forwarded studies."""
    with ctx.at("retrieve"):
        screening.retrieve_all(ctx)                           # the full text of every forwarded record (no model calls)


# Full-text eligibility consumes the protocol selected at the start of the run.
def _eligibility(ctx, state):
    """Screen retrieved studies against the full-text criteria."""
    with ctx.at("eligibility"):
        screening.eligibility_all(ctx, state["protocol"])     # every retrieved record screened on its full text


# Citation chasing follows the studies currently included in the review.
def _snowball(ctx, state):
    """Run citation chasing from included studies."""
    from .stages import snowball
    with ctx.at("snowball"):
        snowball.snowball(ctx, state["protocol"])             # citation chasing from the included studies


# Track changed extractions for the synthesis preservation decision.
def _extract(ctx, state):
    """Extract study data and optionally audit the resulting values."""
    with ctx.at("extract"):
        state["changed"] += extraction.extract_all(ctx)
    if audit.wanted(ctx, "extract"):         # pipeline.stage_audits: values unlike the others, read against the paper
        audit.extract_audit(ctx)


# Bias assessments contribute to the same change count as extractions.
def _rob(ctx, state):
    """Draft risk-of-bias assessments and count changed outputs."""
    with ctx.at("rob"):
        state["changed"] += rob.rob_all(ctx)


# Do not replace a person's synthesis edits during an automatic pipeline run.
def _synthesis(ctx, state):
    """Create or update synthesis without silently replacing human edits."""
    st = ctx.store
    considered = set(review_state.considered(st) or [])
    human_edited = any(n["data"].get("edited") for n in st.by_type("synthesis", active_only=True))
    if human_edited and (state["changed"] or considered != set(st.included_ids())):
        ctx.log("[pipeline] the synthesis has human edits; it is not re-written (use 'Update outputs' on the Synthesis page)")
    elif not st.by_type("synthesis", active_only=True):
        with ctx.at("synthesis"):
            synthesis.synthesize(ctx)
    else:
        # an existing synthesis is updated, not re-written: only what the changes reach (the update engine)
        from . import engine
        cs = engine.execute(ctx, {"id": "pipeline", "changes": []}, tag="pipeline", render=False)
        ctx.save()
        if cs["changes"]:
            ctx.log(f"[pipeline] brought up to date: {sorted({c['node'] for c in cs['changes']})}")
        if cs["kept"]:
            ctx.log(f"[pipeline] kept as decided or edited by a person: {[k['node'] for k in cs['kept']]}")


# Reporting reads the current store after upstream stages finish.
def _report(ctx, state):
    """Render the review reports from the current store."""
    report.write_reports(ctx)


# what runs each stage of stagespec.STAGES (key, label, model: stagespec)
_RUN = {"protocol": _protocol, "search": _search, "screen": _screen, "retrieve": _retrieve, "eligibility": _eligibility,
        "snowball": _snowball, "extract": _extract, "rob": _rob, "synthesis": _synthesis, "report": _report}
REGISTRY: list[dict] = [{"key": s.key, "label": s.label, "run": _RUN[s.key], "llm": s.llm} for s in stagespec.STAGES]
STAGES = list(stagespec.KEYS)


# Filtering here preserves registry order for the stages that remain enabled.
def enabled(ctx: Ctx) -> list[str]:
    """Return registered stage keys except those disabled for this run."""
    skip = set(ctx.cfg["pipeline"].get("skip_stages") or [])
    return [s["key"] for s in REGISTRY if s["key"] not in skip]


# An existing search never waits for a new confirmation.
def search_waits(cfg: dict, st) -> bool:
    """pipeline.confirm_search: the search runs only with a query the review team confirmed (Search page: the agent's
    query, alternatives with their PubMed counts, changes asked in plain words). Once the search exists, nothing waits."""
    return bool(cfg["pipeline"].get("confirm_search")) and not st.get("search") and not review_state.confirmed_query(st)


# Draft alternatives once, then pause rather than searching an unconfirmed query.
def _waiting_for_search(ctx: Ctx) -> bool:
    """The run stops before the search until a query is confirmed. The first time, it drafts what there is to choose
    from: the agent's query and five alternatives with their PubMed counts (search.suggest_queries, two calls)."""
    if not search_waits(ctx.cfg, ctx.store):
        return False
    if not review_state.strategy(ctx.store)["variants"]:
        with ctx.at("search"):
            search.suggest_queries(ctx, ctx.store.get("protocol")["data"])
    ctx.save()
    ctx.log("[pipeline] the search waits for a confirmed query (pipeline.confirm_search): choose one of the queries "
            "on the Search page (Search strategy), or write one, confirm it, then run again.")
    return True


# A first synthesis can wait for requested PDFs; existing syntheses remain updatable.
def _waiting_for_pdfs(ctx: Ctx) -> bool:
    """pipeline.wait_for_pdfs: the first synthesis is written only once every requested full text has arrived or
    been declared not obtainable, so it is written once, on the settled set, instead of revised study by study.
    A synthesis that already exists is never held back (later PDFs propagate through the update engine)."""
    n = fulltext.waiting_for_pdfs(ctx)
    if not n:
        return False
    fulltext.write_needed_pdfs(ctx)
    ctx.save()
    ctx.log(f"[pipeline] the synthesis waits for {n} full text(s) (pipeline.wait_for_pdfs): add them to "
            f"{fulltext.fulltext_dir(ctx)} as <PMID>.pdf or mark them not obtainable, then run again (the list is "
            f"{fulltext.fulltext_dir(ctx) / 'needed_pdfs.csv'}).")
    return True


# Each early return leaves saved state available for the next run.
def run(ctx: Ctx, until: str = "report", stop_after_plan: bool = False):
    """Run enabled stages in order, stopping at the requested stage or a checkpoint."""
    until = stagespec.run_until(until)
    # The requested endpoint determines the prefix; skip settings filter that prefix.
    order = STAGES[: STAGES.index(until) + 1]
    run_now = set(enabled(ctx))
    state = {"protocol": None, "changed": 0}
    for stage in REGISTRY:
        key = stage["key"]
        if key not in order:
            break
        if key not in run_now:
            ctx.log(f"[pipeline] stage {key} skipped (pipeline.skip_stages)")
            continue
        # Checkpoints stop before their stage starts; previously saved work remains resumable.
        if key == "synthesis" and _waiting_for_pdfs(ctx):
            return
        if key == "search" and _waiting_for_search(ctx):
            return
        stage["run"](ctx, state)
        # A manually changed protocol must be explicitly imported or discarded.
        if key == "protocol" and planning.file_differs(ctx):
            ctx.log(f"[pipeline] protocol.yaml was edited by hand ({', '.join(planning.file_differs(ctx))}): import it "
                    "(sragent op protocol.import_file, or Import on the protocol card) or discard the edit "
                    "(sragent op protocol.export_file), then run again.")
            ctx.save()
            return
        if key == "protocol" and (stop_after_plan or until == "protocol"):
            ctx.log(f"[pipeline] protocol written to {ctx.run_dir / 'protocol.yaml'} — review/edit it, then run again.")
            return
    ctx.save()
    ctx.log(f"[pipeline] done. cost so far: {ctx.hub.tracker.summary()['spent_usd']} USD")
