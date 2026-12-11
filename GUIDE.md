# sragent · Guide

A human-in-the-loop agent for systematic reviews, built from the proposal *"A Human-in-the-Loop Agent Platform for Systematic Reviews"* and the advisor's comment:

> The interesting parts of this project are the hypotheses about what the LLM will do. Perhaps you will get a nice clear signal from LLM as a judge, in which case you can go light on the difficult human judgment evals.

So the code does two things.

1. **The agent.** It runs the whole review workflow (planning, search, screening, extraction, risk of bias, synthesis, report). Every output is a versioned node in a dependency graph and is linked to the source sentences that support it (section and character offsets, so every claim is trackable). User feedback is checked against that evidence and then propagated to every affected output.
2. **The evaluation.** Each claim is turned into hypotheses about LLM behaviour. Gold answers come **by construction** (planted errors with known corrections, plus a published benchmark), so an LLM judge can score most things. The judge itself is validated with known-answer controls and a second judge, and only a small audit sheet is left for humans.

How the pipeline works, stage by stage (what each stage reads, decides and writes, the dependency graph, the update engine, the models and what each sees): **[docs/pipeline.md](docs/pipeline.md)**.

Contents

1. Quick start
2. Repository layout
3. Environment setup (conda, API keys)
4. Local mode (your own vLLM servers)
5. Data, and why these data
6. Workflow
7. Usage (web interface, PDFs, command line)
8. Inputs and outputs
9. Validation elements inside the agent
10. Evaluation design (hypotheses, Claim 1, Claim 2, judge validation)
11. Results (v4, development sizes)
12. Cost control
13. Limitations and next steps
14. Troubleshooting

---

## 1. Quick start

```bash
conda env create --prefix "$PWD/.conda" --file environment.yml && conda activate "$PWD/.conda"
python -m pip install -e ".[dev]"
cp api_env.example.yaml api_env.yaml  # your keys; never commit this file
pytest -q tests/                      # offline tests with a mock LLM (no cost)

# the web interface: the Configs page opens any run file and sets up a new review (New review form)
sragent ui                                                         # opens http://127.0.0.1:8765
sragent ui --config configs/review/<your_topic>/run.yaml          # or open one run file directly

# the benchmark (known answer): five topics, each with an agent-only and a human-in-the-loop run file (section 10.0)
sragent run    --config configs/benchmark/emicizumab_pk/v4_agentonly.yaml
sragent eval   --config configs/benchmark/emicizumab_pk/v4_agentonly.yaml --suite all

# the same on your own vLLM servers (free; section 4): a run file with models: {default: {writer: {provider: local, model: auto}}}
sragent local-endpoints --config configs/benchmark/emicizumab_pk/v4_agentonly.yaml --probe
```

`configs/benchmark/` holds topics with a known answer (to measure the agent; `sragent eval` works); `configs/review/` holds real reviews (no known answer). A run file's path is its name: `configs/<kind>/<topic>/<run>.yaml` writes to `runs/<kind>/<topic>/<run>/`. `sragent runs` lists every run file with the state of its outputs; `configs/README.md` explains the files.

Open `runs/<name>/report_evidence.html` in a browser to inspect the review with its evidence (the UI's "Report" tab shows the same page).

---

## 2. Repository layout

```
SRAgent/
  README.md                      short overview
  GUIDE.md                       this file
  api_env.example.yaml           template for api_env.yaml (keys; never committed)
  local_endpoints.yaml           your vLLM servers and the roles each may serve (section 4)
  environment.yml                client env (CPU; vLLM runs in your server environment)
  pyproject.toml                 installs the `sragent` command
  configs/                       see configs/README.md
    models.yaml                  the model catalog: provider and price of each model (run files choose by name)
    benchmark/                   topics WITH a known answer: measure the agent (`sragent eval`)
      <topic>/                     emicizumab_pk, bpd_psychotherapy, biosimilar_retransition, mas_still_therapy, selenium_rodents
        topic.yaml                   question, seed criteria, records, extraction fields
        v4_agentonly.yaml            all records, agent only (evaluation condition 1)
        v4_humanloop.yaml            the same, human in the loop (evaluation condition 2)
    review/                      topics WITHOUT a known answer: real reviews
      _template/                   topic.yaml + run.yaml to copy
  sragent/
    llm.py         provider layer (openai | gemini | anthropic | local | mock): per-stage and per-role clients, disk cache, reply shapes (structured outputs), message batches, the tool-use loop, cost tracker and budget
    local.py       reloadable vLLM endpoint pool, managed SSH tunnels, `sragent local-endpoints`
    config.py      config loading with `include:` layering, model_for (the model of a stage and role), key loading from api_env.yaml
    settings.py    the one list of run-file settings: defaults, allowed values, meaning, fixed or not; the checks, the Settings form and the README tables come from it
    config_lock.py review-defining settings (and each started stage's model) fixed once a review has started
    stagespec.py   the one list of stages, their model roles and the tags of their calls
    context.py     the run context (config, run folder, store, LLM clients; a parallel map that saves as it goes)
    store.py       ReviewStore = versioned nodes + dependency graph + change log
    graph.py       node types, what each is derived from and which part of it it reads (`READS`), and staleness
    engine.py      the update engine: plans what is out of date (with its cost) and brings it up to date in dependency order
    state.py       review state kept as nodes (protocol approval, search strategy, cohort, full-text requests, search counts)
    selection.py   where a study's eligibility stands, from its title/abstract and full-text decisions
    attention.py   notes a person should see that follow from the graph (awaiting, differs from your decision, your edits)
    impact.py      the preview before an operation: what it changes and what follows, with the cost, in two sentences
    lease.py       one writer per run folder
    ops/           every change to a review is an operation (`sragent op --list`), the same from the page, the study page and the command line
    evidence.py    sentence segmentation and located evidence (ids -> section + offsets), section-aware packing
    terms.py       term validation via RxNorm, PubChem, ChEMBL, MONDO (OLS4)
    rules.py       deterministic screening rules (conference abstracts, reviews, off-topic, date range)
    gold.py        known answers of benchmark topics, kept outside the agent's store (eval_private/gold.json)
    provenance.py  human-involvement mode (agent_only / human_in_the_loop) and the log of human input
    prompts.py     every prompt as a named, versioned template (usage.jsonl records the template of each call)
    schemas.py     the reply shape of each per-record and per-study prompt
    tools.py       tools a model may call before it answers (sentences and sections of a paper, outputs and their dependents, PubMed counts)
    rows.py        rows items: one row per result, every number checked against its sentences
    figures.py     results shown only in a figure, estimated from the PDF page (marked as estimates)
    meta.py        quantitative synthesis by code: effect sizes, random-effects pooling, forest plots
    audit.py       stage audits after title/abstract screening and after extraction (`pipeline.stage_audits`)
    reportplan.py  the report for readers rendered from `report_plan.yaml`; figlib.py draws its figures
    sources/       PubMed, Europe PMC, Crossref, OpenAlex, Unpaywall, SYNERGY loader, cached HTTP
    stages/        planning, search, screening, fulltext, snowball (citation chasing), extraction, rob, synthesis, report
    feedback.py    feedback -> verify -> revise -> propagate -> propose / accept
    pipeline.py    orchestration (resumable)
    todos.py       the items that wait for a person (Needs you), their options and the operation each answer runs
    sync.py        updates outputs after a person's decisions (dependency-aware)
    actions.py     comments, manual edits (no LLM, versioned), per-study re-runs and updates (proposals)
    studies.py     study list / study page / exports / global history views
    estimate.py    cost estimate of the remaining work per stage and model, from this review's own call sizes
    pdf.py         PDF -> page-marked text; local text recognition for scans; the PDF's own title
    docparse.py    full-text parsing: Azure Content Understanding, pdftotext (with text recognition for scans), page images, supplements
    ui/            local web interface (server.py; stagepage.py: every stage page from one template; configs.py: the Configs page; steps.py; static/)
    cli.py         command line
    eval/          run_all (one evaluation run), screening_eval, stagewise, grounding_eval, synthesis_eval,
                   inject, claim1, claim2, judge_validation, stats, common
  tests/           offline tests + a schema-valid mock LLM
  docs/            pipeline.md (how the pipeline works, stage by stage), screenshots, RESULTS.md (results log), roadmap.md (what is left to do)
  data/            resolved benchmark records, one file per topic (`sragent data --synergy <key>`)
  runs/          run outputs (git-ignored); the same path as the run file under configs/
    benchmark/<topic>/v4_agentonly/   a review and its evaluation runs (eval/runs/<run_id>/)
```

---

## 3. Environment setup

### 3.1 Conda (client side, any machine including an OSC login node)

```bash
conda env create --prefix "$PWD/.conda" --file environment.yml
conda activate "$PWD/.conda"
python -m pip install -e ".[dev]"   # provides the `sragent` command
python -m pytest -q tests/          # offline tests, a few seconds; network access is blocked in tests
```

Python 3.10+ works. Dependencies are small (openai, anthropic, pyyaml, requests, rapidfuzz, pandas, pypdf). Optional: `pip install -e ".[gemini-batch]"` (google-genai) for batches with the gemini provider; poppler (`pdftotext`, `pdftoppm`, `pdfinfo`) and `tesseract` for better PDF text and for reading scanned PDFs.

### 3.2 API keys

Keys are read from `api_env.yaml`, never from the configs. Run files point to it with `api_env: ../../../api_env.yaml` (paths in a config file are relative to that file, so the file sits in the project root). The loader tolerates the mixed `key: "value"` and `KEY= value` lines in your file. Environment variables `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `LOCAL_API_KEY` override the file. `api_env.example.yaml` lists the keys.

Add `api_env.yaml` to `.gitignore` (already done in this repo). Other keys read from the same file:

| Key | Used for | Needed? |
|---|---|---|
| `AZURE_CONTENT_AI_ENDPOINT`, `AZURE_CONTENT_AI_API_KEY` (or `azure_cu_endpoint`, `azure_cu_key`) | Azure AI Content Understanding: PDF -> sections, tables, figure descriptions (section 7.2) | optional; without it PDFs use the local parser |
| `contact_email` | Unpaywall (required by its terms), polite access to OpenAlex / NCBI | recommended |
| `openalex_api_key` | OpenAlex citation graph and OA locations; the free shared budget is often used up | optional (NCBI links are the fallback) |
| `ncbi_api_key` | higher E-utilities rate limit | optional |

### 3.3 Optional

`contact_email` and `ncbi_api_key` in a config make NCBI E-utilities faster and more polite (10 instead of 3 requests per second).

---

## 4. Local mode (your own vLLM servers)

The same pipeline runs on vLLM servers that are already running, for example on OSC GPU nodes. SRAgent does not start vLLM; it keeps a live list of endpoints and spreads requests over them. The agent side only needs HTTP and SSH clients.

### 4.1 Register the servers

```bash
sragent local-endpoints --config configs/benchmark/emicizumab_pk/v4_agentonly.yaml --nodes <node1> <node2> --probe
```

`local-endpoints` takes any run file (it only reads the endpoint list path). To run on local servers, copy a run file (e.g. `v4_agentonly.yaml` as `local_agentonly.yaml`), write `models: {default: {writer: {provider: local, model: auto}}}` and `llm_defaults: {concurrency: 32}` in it, and run it: `sragent run --config configs/benchmark/emicizumab_pk/local_agentonly.yaml`. Its outputs go to `runs/.../local_agentonly/`.

* `--nodes` rewrites `local_endpoints.yaml` (project root) with one entry per SSH host. `--add` appends to the current list instead, and `--roles writer` (or `verifier`, `judge`, `reviewer`, `judge2`) restricts the new entries to those roles; the file's comment header is kept. SRAgent opens its own SSH tunnel to each node (`BatchMode`, the host key must already be known) and closes only the tunnels it started.
* `--urls http://127.0.0.1:18002/v1 ...` registers servers you reach through your own tunnel instead.
* `--probe` connects and lists the served models (no inference).
* Rerun it with the full new list at any time; active runs pick it up. Removed endpoints finish their active requests, a failed endpoint cools down and is retried, and an invalid update is ignored (the last valid list is kept).

The file format is explained in the comments of `local_endpoints.yaml`: `ssh_host` (with `remote_host`, `remote_port`) or `url`, `model` (`auto` for a single-model server, or the served model ID), `max_concurrency`, and optionally `roles`, `revision`, `api_key_env` and `enabled`.

### 4.2 Backend settings

A local run file sets `provider: local` and `model: auto` under `llm_defaults`; the pool settings under `local:` have defaults (`sragent/config.py`) and are written only to change them:

* `poll_interval` and `retry_interval` (cool-down after a failed endpoint), `probe_timeout`, and `wait_timeout` (`null` waits for endpoints until you cancel).
* `concurrency` is the number of parallel requests from this process; `max_concurrency` per endpoint limits the active requests on each server.
* Responses are cached per endpoint and `revision`. Change `revision` when different weights are served under the same model ID.
* JSON output uses `response_format: json_object` (`json_mode: true`). The parser strips `<think>` blocks and code fences, and one repair retry is made if the JSON is invalid. Model-specific request options go in `extra_body` (e.g. Qwen `chat_template_kwargs`).
* If a server needs a key, put `local_api_key` in `api_env.yaml` or set `LOCAL_API_KEY` (or name another variable with `api_key_env` per endpoint).
* For a local 32k-token model keep `context_chars: 30000` and `fulltext_screen_chars: 12000` in the run file; longer papers are then read in parts and merged (an extra call per study). API models take `context_chars: 120000` and `fulltext_screen_chars: 60000`, a whole paper in one read for extraction and for full-text screening (a short screening window makes the screener say "not reported" for data it was not shown).

### 4.3 Judge choice in local mode

By default the judge, reviewer and judge2 roles also use the local model (free). For the paper, a judge from a **different model family** than the agent is better (it reduces self-preference). A cheap compromise is a local agent, a strong API judge and `gemma-4-31b-it` as judge2 (an open model reachable with the same gemini key, almost free). That judge2 comes from the same provider as the gemini judge, so the two share a family: their agreement (section 10.5) bounds judge noise, not family bias. For an independent second judge use a model of a third family (e.g. the openai provider with `openai_api_key`), added to `configs/models.yaml`. Set `eval.models.judge` and `eval.models.judge2` in your run file as in the v4 run files (judge `gemini-4-neon`, judge2 `gpt-6.1-sol`, reviewer `gemini-3.8-flash`; the models must be in the catalog). The judge validation suite (section 10.5) tells you whether the local judge agrees with an API judge, so you can measure this instead of guessing.

---

## 5. Data, and why these data

| Data | Source | Used for | Why |
|---|---|---|---|
| SYNERGY `Donners_2021`, `Oud_2018`, `Meijboom_2021`, `Bindoli_2024b`, `Ferreira_2022` | github.com/asreview/synergy-dataset | gold screening labels, study set | The five benchmark topics: emicizumab pharmacokinetics (Donners 2021; 253 records, 15 included), psychotherapy for borderline personality disorder (Oud 2018), transitioning back from a TNF-alpha biosimilar (Meijboom 2021; 816 records, 33 included), macrophage activation syndrome in Still's disease (Bindoli 2024, the MAS part) and selenium in rodents (Ferreira 2022; 773 records, 13 included). Published eligibility text seeds each protocol; open licence. |
| PubMed E-utilities | NCBI | search execution, record metadata (title, abstract, MeSH, publication type, PMCID) | standard biomedical database, free |
| Crossref | api.crossref.org | metadata for records not in PubMed (conference abstracts) | about a third of the SYNERGY records are ASH/ISTH abstracts |
| Europe PMC | ebi.ac.uk/europepmc | open-access full text (JATS XML) | the only free full-text source with a stable API; non-OA papers fall back to the abstract |
| RxNorm (RxNav) | NLM | drug normalisation, brand/ingredient synonyms | clinical drug vocabulary; maps Hemlibra and ACE910 to emicizumab |
| PubChem | NCBI | drug identity (compound or substance; biologics are substances) | broad chemical coverage |
| ChEMBL | EBI | drug identity, synonyms, development phase | covers research codes such as ACE910 |
| MONDO (via OLS4) | EBI | disease normalisation | unified disease ontology with cross-references |

How the benchmark is loaded. SYNERGY gives DOIs and labels. OpenAlex (SYNERGY's own source) is IP-rate-limited on shared networks, so `sources/synergy.py` resolves DOIs to PMIDs in PubMed in batches and falls back to Crossref. A handful of DOIs (mostly duplicated conference abstracts) could not be resolved, and records without any identifier (all labelled excluded) are dropped. The result is cached in `data/<key>_records.jsonl`, one file per topic. Labels are kept in the record but are **never put in a prompt**.

Other SYNERGY reviews (26 in total) can be used by changing `records.synergy_key` and writing a topic file. A non-benchmark topic uses `records.source: pubmed` (live search) or `file` (your own JSONL export).

---

## 6. Workflow

The outline below; every stage in detail (what it reads, how it decides, what it writes, where a person comes in, what brings it up to date) is in [docs/pipeline.md](docs/pipeline.md).

```
 question + seed criteria
        │
  [1] PLAN ──► protocol.yaml (PICO, atomic criteria I*/E*/P*, key concepts)
        │        key concepts validated in RxNorm/PubChem/ChEMBL/MONDO -> synonyms
        │        HUMAN CHECKPOINT: edit protocol.yaml, then `sragent rescreen` or rerun
  [2] SEARCH ─► LLM writes PubMed query using DB synonyms; executed; strategy, hit count,
        │        query translation recorded; de-duplication by PMID, DOI, fuzzy title
  [3] SCREEN ─► title/abstract: per-criterion met / not_met / unclear + cited sentence ids;
        │        decision by a transparent rule (see 9.3): EXCLUDE or FORWARD only (nothing is
        │        included at this stage)
  [3b] FULL TEXT ► every forwarded record needs its full text: your PDF > Europe PMC open access
        │        > a legal open-access copy (Unpaywall / OpenAlex); PDFs parsed by Azure Content
        │        Understanding when configured, else pdftotext; scans read by local text recognition.
        │        PDFs you add later are read and screened here. The whole text is kept; prompts pack
        │        it by section.
        │        Not obtained -> "full text not retrieved" + PDF request (PMID/DOI, reason);
        │        unreadable file -> "full text unreadable"; otherwise full-text screening with the
        │        same rule -> include / exclude / undecided ("awaiting classification")
  [3c] CITATION CHASING ► references and citing works of every included study (OpenAlex, or NCBI
        │        links as fallback), same date limit as the search; new candidates that mention an
        │        intervention concept go through rules, title/abstract and full-text review
        │        (citation_chasing_adds_records off, as in the v4 benchmark runs: nothing new is
        │        added; records already in the review that it finds are only marked)
  [4] EXTRACT ► topic fields, each value + cited sentence ids (1-4, anywhere); drug/disease
        │        entities validated in external DBs (a marker beside the value); a rows item gives
        │        one row per result for pooling; figure-only results estimated from the PDF page
        │        optional STAGE AUDITS after screening and after extraction (pipeline.stage_audits):
        │        one look across the stage, each suspect read again by the stage's verifier
  [5] RoB ────► domain judgments + rationale + cited sentences (draft)
  [6] SYNTHESIS ► with a pooling plan (topic.meta_analysis): effect sizes and random-effects
        │        pooling by code (meta/, forest plots); one statement per pooled group plus the
        │        results not pooled; without a plan, statements one claim at a time. Each statement
        │        cites study ids and is checked against the data it was written from
        │        (errors flagged, notes shown), with one repair round for errors
  [7] REPORT ─► report.md (report only), report_evidence.html (evidence linked) and, with a
        │        report_plan.yaml, manuscript.html (the report for readers: figures and tables
        │        chosen for the review, every number a computed token)
        │
  FEEDBACK ◄──► verify against evidence -> revise target -> find related outputs in the graph
                -> revise affected ones -> change set -> human accepts / rejects
```

### 6.1 The dependency graph

| Node id | Content | Depends on | Brought up to date by |
|---|---|---|---|
| `cfg:question`, `cfg:seed_eligibility`, `cfg:screening_rules`, `cfg:records`, `cfg:human_mode`, `cfg:rob_tool`, `field:<name>`, `dom:<name>` | the review's settings, one node each (written from the config; a version changes only when the value does) | | a settings change (section 8.1, `accept-config`) |
| `protocol`, `crit:I1` | protocol, criteria (a criterion removed from the protocol is retired, not deleted) | cfg:question, cfg:seed_eligibility | re-planning |
| `search` | strategy and hits | protocol, cfg:records | re-searching |
| `rec:<id>` | bibliographic record | search | |
| `screen:<id>` | title/abstract decision (forward / exclude) | rec, protocol, criteria (+ the rule setting for a rule exclusion) | re-assessing the criteria that changed |
| `elig:<id>` | full-text decision (include / exclude / awaiting); a person's eligibility decision | screen, ft, protocol, criteria, the full-text-unclear setting | re-assessing the criteria that changed; screening again on a new full text |
| `ft:<id>` | full text or abstract | rec | retrieval |
| `ext:<id>` | extracted data | elig, ft, the `field:` definitions, cfg:question | extracting again |
| `rob:<id>` | risk-of-bias draft | ext, ft, the domains (the `dom:` definitions of the topic file, or the protocol's risk-of-bias part) | assessing again |
| `syn:S<k>` | synthesis statement | ext and rob of every cited study, cfg:question, the pooling plan (`cfg:meta_analysis`) | a pooled statement follows the analysis by rule (no model call); others are revised where the change reaches them; a changed pooling plan asks for the synthesis to be written again |
| `report` | rendered report | synthesis statements | rendering |

`<id>` is the PMID when available (e.g. `ext:31003963`), otherwise a stable hash (`d6d14f1146b`). Every update keeps the previous version in `history`, and every change is written to `store_changelog.jsonl` with actor (agent, user, injector) and reason.

Every edge carries the version of the dependency at the time the node was computed (`dep_versions`), so whether a node is **out of date** is a comparison, not a guess: it is stale when a dependency was retired or is gone, or when **the part of it the node reads** changed since that version (`graph.READS`: the search reads the protocol's question, PICO and key concepts; risk of bias reads the extracted values and, when the domains are the protocol's, only its risk-of-bias part; a statement reads the values and quotes of its studies and their domain judgments and overall rating). A change to a part a node does not read makes it not out of date: a criterion's wording leaves the search current (the screening decisions that read that criterion do go out of date), naming a criterion group changes no decision, changing a risk-of-bias domain leaves every screening decision current, and confirming a risk-of-bias draft without changing a rating leaves the statements current (`sragent/graph.py`; `sragent status` counts them). A node a person decided, confirmed or edited is *pinned*: an update is proposed, never applied over it. The node types, their inputs and how each is brought up to date are declared in `graph.TYPES`. One **update engine** (`sragent/engine.py`) acts on the stale set: `plan` lists what is out of date and what to do (re-assess a screening on the criteria that changed, extract or assess again, retire the outputs of a study that left the review, revise the statements a change reaches, integrate a study the synthesis never saw) with an estimated cost and no model call; `execute` runs it in dependency order, in rounds, until nothing is stale, and renders the report last. The same engine serves the next `sragent run`, "Update now" in the Needs you (applied) and feedback or a manual edit (on a sandbox, as a proposal). `update_policy` in the run file decides per kind of output whether the engine applies its update, proposes it for acceptance or only lists it (configs/README.md). The pipeline's stages are a registry (`pipeline.REGISTRY`): `pipeline.skip_stages` leaves stages out, and `--until` stops after one. A recomputation that returns the same content is not a new version, so it reaches nothing downstream. A store written by an older version of SRAgent is not read (the review is run again in a new run folder).

`related(node)` is what a dependency-aware revision revisits. It is the node's descendants plus the other outputs derived from the same study (so a corrected population can reach the eligibility decision as well as the synthesis).

---

## 7. Usage

### 7.1 The web interface (recommended)

```bash
sragent ui                                                    # opens http://127.0.0.1:8765 on the Configs page
sragent ui --config configs/review/<your_topic>/run.yaml      # or straight into one run file
# on OSC or a remote machine:  sragent ui --no-browser --port <free port>, then
#   ssh -N -L <port>:localhost:<port> <user>@<the same login node>   (or VS Code's Ports panel)
```

The **Configs** page lists every run file under `configs/` with its models, people mode, status and spend; click one to open that review (the address carries it: `/?config=<run file>`, so several reviews can be open in different tabs). It also lists the topic files and the model catalog, edits any of them with a check on every change (a run file is loaded with its includes, as `sragent run` would), and creates a new review (a topic folder with its `topic.yaml` and first run file) or another run file for a topic from a short form. Jobs from all open run files share one queue: one job runs at a time. A review whose fixed settings were edited after it started opens on a panel that shows the changes, with three ways on: set them back, copy as a new run file, or accept the change with a reason (configs/README.md, rule 6).

It runs on your machine only (standard library web server, no extra install, no external scripts or fonts). A sidebar shows the run, its review question, the human-involvement mode, the cost so far and any running job (with **Stop**); on a phone it folds into a menu. Every view has its own address (`#/needs`, `#/stage/eligibility`, `#/studies/<rid>`, ...), so the browser's back button, reloads and bookmarks work. Light and dark themes follow the system setting; the button next to the cost overrides it. Every page starts with one **Next step** banner that says, in plain words, the single most useful thing to do now, with a button that takes you there. You never have to work out the order yourself.

| Tab | What you do there |
|---|---|
| **Overview** | The Next step banner, a notice when outputs are out of date (how many, of what kind, how many are kept as you decided them, and the cost of updating), the record counts (records, included, pending, excluded, spent; click one to open those studies), then the review pipeline: one row per step with its status (`done`, `to do`, `needs you`, or `ready to run` when its inputs are complete and only the run is missing, e.g. a confirmed query), a summary, **Review** (what waits for you there) and **Run to here**; a row opens its stage page. |
| **Stage pages** (the ten stages in the sidebar) | One page per stage, the same layout on every one: its status, models and spend; the toolbar (**Run pending**, **Re-run all (fresh)**, **Clear stage…**, **Verify**, **Audit** (Audit exclusions on Title/abstract screening, Audit values on Data extraction), **Stop**; a button a stage does not have is greyed out with the reason (Citation chasing has no Run of its own: it runs as part of a later stage's Run, e.g. Data extraction); Run first shows what will run and its estimated cost, or that no model calls are expected); spent so far against the stage's limit (**Edit**); the stage's decisions that wait for you (the protocol card, the search strategy, the eligibility table, the full texts to supply, the risk-of-bias table); its inputs, in words, and what uses it; and every output of the stage in one table with filters (needs you, out of date, each decision; a person's decision carries a "by you" badge), what you can do to each row, and checkboxes with select-all where an action takes several studies at once (Not obtainable, Restore, Confirm, Extract). The Synthesis page also shows the pooled table with its forest plots; Data extraction has **Read figures** and the rows as a CSV. Anything that reaches other outputs (a decision, an edit, clearing a stage) first shows, in two sentences and then in detail, what it changes, what follows, what your decisions keep and the cost; Apply or Cancel. While a job runs the sidebar shows its step, a progress bar and the time left; a job stopped by a budget limit says which limit and offers **Raise and resume**. |
| **Needs you** | Everything waiting for a person, by stage, each with a link to its row on the stage page (where it is decided), and the agent's answers to your feedback (proposals to accept or reject, questions, disagreements), answered here. |
| **Settings** | The **model and reasoning effort per stage** and the verifier (saved into the run file; a stage's model is fixed once it has started), the **budget** (the total and each stage's limit), the **run settings** (every other setting of the run file as a field, by group, the advanced ones folded; a fixed setting is locked once the review has started; Edit as file opens the run file), a model test, and evaluation suites for benchmark topics. |
| **Studies** | Every record with its current status (included / pending / excluded, and by whom: agent, rule or you), the reason, source used, open flags, RoB, which synthesis statements cite it and comments. Filter, search, copy the PMIDs of what is shown, download the table (CSV) or everything (JSON). A box to comment on the whole review. Click a row for the **study page** (7.1b). When you start an edit there, an **impact preview** says what the change would reach (e.g. 1 risk of bias, 2 statements) and what bringing them up to date would cost, before you save. |
| **Activity** | The global history. **LLM jobs**: every agent task started from the interface (runs, re-runs, comments sent to the agent, updates after your edits) with status (queued, running, done, failed, cancelled), model, cost, duration and the full log; queued jobs can be cancelled. **Agent proposals** (all change sets, accept / reject the open ones), **Comments**, **Your decisions**, **Change history** (every version of every output, filter by agent / you / rules or by output id, CSV download) and **LLM calls by stage**. |
| **Report** | The evidence-linked report (a large one in parts, with links between them). Under every item, *comment / ask the agent* sends your comment straight to the agent (or saves it as a comment only). **For readers**, for a review with a `report_plan.yaml`: the planned report, rebuilt from the current data and plan when opened. |

What the stage pages ask of you (the *Needs you* part of each stage page)

| Section | What you do | Effort |
|---|---|---|
| Protocol | The criteria with their any-of groups and the groups' names (a label for people, drafted by the planner and editable: naming a group changes no decision, makes nothing out of date and keeps an approval; screening prompts do not read it). **Ask the agent to change it** in plain words (one call to the protocol stage's model; the revised criteria, the explanation and the changed ids appear, approval is asked again) or **Edit criteria** in place (text, type, stage, any-of group, remove, add; no model call); then approve. Below the criteria, the **risk of bias**: the tool and its domains the agent drafted (unless the topic file writes them), approved with the criteria; **Edit risk of bias** (tool, domains, add, remove; no model call) or ask the agent. Nothing is screened on them, so a change keeps the approval and makes only the risk-of-bias assessments out of date. After approval the card stays, collapsed, for later changes: dependent decisions go stale and "Out-of-date outputs" brings them up to date. | one click, or a sentence |
| Data items and quality domains | At any stage (collapsed): the extraction items (name, kind, what to extract) and the quality domains, editable in place, add or remove (domains drafted with the protocol are shown here and changed on the Protocol page). Saving rewrites the topic file, accepts the review-defining change on your behalf (recorded in provenance and the report) and lists what "Out-of-date outputs" will do: a new or changed item is extracted for every included study (one call each; values you edited are kept), a removed one dropped, a new domain judged (your confirmed judgments kept). | a few clicks |
| Search strategy | Before the search runs: the agent's PubMed query and five alternatives with their live hit counts and a rationale each; **Ask for a change** in plain words ("exclude reviews and editorials": the agent revises, counts, and says what the change would lose); write or edit a query and **Count on PubMed**; **Confirm** the one to run. After the run the card stays read-only with the query, the counts and a warning when hits exceeded the record cap. | a few clicks |
| The agent's answers to your feedback | Accept or reject a proposed revision (before and after shown), or, when the agent disagreed with you, agree or "apply my change anyway". | one click each |
| **Eligibility** (one table) | Only studies the agent genuinely could not decide. Each row shows the title, PubMed/DOI links, which criteria are undecided, the abstract, and a **pre-selected suggestion** (Include / Exclude + reason / Need full text). Change what you disagree with and press **Save** once. "Need full text" moves the study to the PMID list. | one Save |
| Out-of-date outputs | **Update now**: the update engine's plan with its estimated cost. It re-assesses screened records on the criteria that changed (only those), extracts and assesses newly included studies, retires the outputs of studies that left, and revises only the affected synthesis statements. Outputs you decided or edited are listed as kept. | one click |
| Full texts | The PMID list to copy into PubMed, the folder, and what became of the files added: new PDFs for forwarded studies (read and screened at Full-text screening), files ignored (a name no forwarded study has) and files that look like another paper. | copy, download |
| Points the agent flagged | A few self-check or evidence flags: "it is fine" or "ask the agent to fix it" with your comment. For an evidence flag ("number not found as written"), a comment that points to the sentence makes the agent cite that sentence and close the flag; a real correction becomes a proposal. | a few |
| Your edits | After a manual edit (7.1b) of an output that others depend on: "Yes, propose updates" (the agent revises only the dependent outputs, proposal for your approval) or "No, they are fine". | one click |
| **Risk of bias** (one table) | Only drafts with a reason for a second look that is still open: the agent doubted a domain itself, a low or high judgment cites no sentence, or the overall is milder than a domain. Each row shows the reason and, with `verify_rob: flagged`, the verifier's reading (it settles most of them; you see what it could not). The other drafts sit folded below as optional ("nothing to settle"); the report marks them as drafts. Every domain judgment is a coloured chip (hover for the rationale). Tick the rows you agree with, **Confirm selected**; "change" opens all domains at once (one drop-down per domain, with the agent's rationale beside it): **Save changes and confirm**, or **Ask the agent to re-assess instead** with your note. | one click |
| Excluded automatically | No action needed. Records excluded by the screening rules (section 9.3b), grouped by rule with the reason; **restore** sends one back to the eligibility table. | none |

Decisions stay in sync: excluding a study removes it from the PMID list and from risk of bias immediately; "Update now" (or the Needs-you item that appears after any change) brings extraction and synthesis in line.

Screenshots (2026-12-03) of a human-in-the-loop benchmark review on `emicizumab_pk` (one low-cost model everywhere; the whole pipeline with a person's steps): `docs/ui_overview.png` (Overview), `docs/ui_protocol.png` (the Protocol page: toolbar, the criteria with their group, asking the agent for a change, inputs and what uses it), `docs/ui_search.png`, `docs/ui_fulltexts.png` (Full texts), `docs/ui_eligibility.png` (Full-text screening, with the toolbar and the items table), `docs/ui_rob.png`, `docs/ui_synthesis.png`, `docs/ui_needs_you.png`, `docs/ui_settings.png`, `docs/ui_studies.png`, `docs/ui_study_page.png` (the eligibility review after extraction, settled by the verifier), `docs/ui_activity.png`, `docs/ui_configs.png` (the Configs page) and `docs/ui_config_editor.png` (editing the run file, with its check).

![Overview](docs/ui_overview.png)

![A stage page: Full-text screening](docs/ui_eligibility.png)

![Needs you](docs/ui_needs_you.png)

![Configs: every run file, topic and the model catalog](docs/ui_configs.png)

Every answer goes to `human_decisions.jsonl` (time-stamped, with your note), which is both an audit trail and research data on human-agent interaction. A decision you made is never overwritten by the agent: a new PDF, the next run, the screening rules and a protocol edit all leave it in place (the agent's own assessments are refreshed and shown beside it), and only a re-run you ask for replaces it, as a proposal. A decision kept on a full-text decision that was withdrawn (retired) is not applied again; the agent's new full-text decision stands. Values you edited and risk-of-bias ratings you confirmed survive a re-extraction or re-assessment the same way. Answers given while a job is running are queued and applied when it finishes, so a job never overwrites your decisions. Answers that need the LLM (fix this, update now, ask for a re-assessment) start a job that uses each stage's own models (`models.<stage>.<role>`; your feedback and its revisions use `models.feedback`); a model chosen for one job replaces that job's writers only.

### 7.1b The study page: everything about one study, and what you can do with it

Open it from the Studies tab, a RoB row ("study page") or any job in Activity.

| Section | Shows | You can |
|---|---|---|
| Header | title, authors, journal, PubMed / DOI / PMC / Europe PMC links, status and reason, which source the agent used (abstract or full text and where it came from), PDF state | **Copy as Markdown**, download `.md` or `.json` (the full text included) |
| Ask the agent (collapsed; open it from the section links below the header) | | **Re-run one step** (screening, extraction, risk of bias) with **any model** from the list (API with price, or local) and an optional **note** that is added to the prompt. The result and, if ticked, the revisions it causes downstream are computed on a copy and shown as a **proposal**; accepting it updates all of them together (for screening, an exclusion removes the study from RoB and synthesis, an inclusion extracts, assesses and integrates it). The cost estimate is shown before you click. |
| Eligibility | decision, stage, the rule or your decision if any, the agent's reason, every criterion with its assessment and cited sentences; the members of a criterion group shown together ("Group A · name (any one is enough): met via I4"); the verifier's independent reading | **Edit** the decision (include / exclude with reason / awaiting) without the LLM |
| Extracted data | each value with its sentence ids and section, database term checks and numbers not found as written (markers beside the value), the rows of a rows item as a table (≈ for values estimated from a figure), "edited by you" marks | **Edit values** without the LLM |
| Risk of bias | each domain with judgment, rationale and evidence; the agent's original judgment when you or the verifier changed it; why it was flagged and the verifier's reading | **Edit domains** (judgment and rationale, several at once) without the LLM |
| Cited in the synthesis | the statements that cite this study, with self-check status | **edit** a statement's text and citations without the LLM |
| Change proposals | every proposal that touched this study (feedback, re-runs, updates), with what would change | accept / reject open ones |
| Flags | every flag on the study's outputs, open and resolved, with source (evidence check, self-check, eligibility doubt, stage audit, feedback, your edit) and resolution | |
| Comments | your comments on the study or on one of its outputs | **Send to the agent** (it checks the comment against the source; proposes a revision or explains why not) or **Save as a comment only**; mark resolved |
| History | every version of every output of this study: when, what changed (e.g. `sample_size: "48" → "64"`), who (agent, rule, you) and why (including your notes) | |

Manual edits never call the LLM. Each one is a new version with `actor=user` and your note in the history; earlier versions stay in `store.json`. If other outputs use the one you edited (for example synthesis statements citing a value), a "Your edits" item on Needs you asks whether the agent should propose updates to them.

All writes are serialized: while a job is running, your answers, edits and comments are queued (the interface says so) and applied the moment it finishes, so no job overwrites them.

### 7.2 Full texts: where they come from, how they are read

**Retrieval order** for every record forwarded to full-text review:
1. your file in `runs/<name>/fulltext/<PMID>.pdf` (or `.txt`);
2. Europe PMC open-access JATS XML (the PMC open-access subset plus Europe PMC manuscripts; NCBI PMC serves the same subset, so it is not queried separately; articles that are free to read on PMC but not open-licensed cannot be downloaded by either API);
3. a legal open-access copy found by Unpaywall (needs `contact_email`), then by OpenAlex if none of Unpaywall's could be fetched, repositories before publishers; the exact address, version, license and time of the copy used are recorded and shown on the study page. Many publisher sites refuse scripts; the link is then shown in the PDF request so you can download it in a browser;
4. otherwise the record becomes "full text not retrieved" and is requested.

**Changing the protocol with the agent.** The protocol card on the Protocol stage page shows the criteria with their any-of groups and offers two ways to change them before approval: ask the agent in plain words ("widen the design criterion to case series and case reports", "add an English-language criterion"), one call to the protocol stage's model that returns the revised protocol with an explanation and the ids it changed, applied at once and listed under the card; or edit criteria in place (text, type, stage, any-of group, remove, add) with no model call. Either way the protocol file and node are updated, the criterion nodes synced, rule-only decisions re-derived, the change recorded in provenance as the team's judgment (refused in agent-only mode), and approval is asked again. **Choosing the search strategy.** In a human-in-the-loop review the Search page has a "Search strategy" card before the search runs: the agent's PubMed query and five alternatives it proposes (a third concept block, MeSH-heavy, design-restricted, precise, maximally sensitive), each with its live PubMed hit count and a sentence on what it gains and loses; a box to ask for a change in plain words ("exclude reviews and editorials", "add a block for the management strategies"), answered with a revised query, its count and an explanation, including what the change would lose; a field to write or edit a query and count it; and Confirm. The search stage then runs the confirmed query (`search.query_source`, with who confirmed it and when) instead of the agent's. With `pipeline.confirm_search: true` (the form's default for human-in-the-loop reviews) the run stops before the search until a query is confirmed; the first run that gets there drafts the agent's query and the five alternatives (two calls), so Run on the Search page puts the choices on the card, and Run after Confirm searches. The agent is told never to add a NOT clause for publication types on its own (section 9.3's rules remove those records visibly after retrieval); if the team asks for one, it does it and says what may be lost. **Waiting for PDFs.** By default the run never waits for a person: forwarded reports without a text are listed in `needed_pdfs.csv`, the synthesis is written on what exists, and a PDF added later is read and screened at the next full-text screening; a study it brings in is then extracted, assessed and taken into the synthesis by the update engine (each with its cost first). With `pipeline.wait_for_pdfs: true` (real reviews) the run stops before the first synthesis while requested texts are missing, and continues on the next `sragent run` once every one has been supplied or declared not obtainable, so the synthesis is written once on the settled set. Either way the report's synthesis section states how many forwarded reports had no full text when the synthesis was written and how many are still missing. **Files kept.** What the agent fetched is kept beside your PDFs in `fulltext/auto/`: the parsed text of every fetched article (`<id>.txt`) and the publisher's PDF when the article has a PMC id (`<id>.pdf`, from Europe PMC or NCBI; best effort). The study page links to them (and to your own file). `sragent fetch-files` adds them to an existing review; `pipeline.keep_fetched_files: false` turns it off. **Retrieval.** A full text comes from the user's file first, then Europe PMC (JATS XML), then NCBI's PMC copy of the same article (efetch) when Europe PMC answers with server errors (the text's origin then reads "NCBI PMC (Europe PMC down)"), then an open-access copy located through Unpaywall or OpenAlex (PDF, parsed). **Reading.** The whole text is stored (`max_stored_chars`, 400,000). Nothing is cut blindly: prompts get the text **packed by section** (references, acknowledgements, funding, conflicts and similar sections are dropped; abstract, results, tables and methods come before discussion and introduction; omitted parts are marked), and a paper longer than the prompt budget (`context_chars`) is **read in consecutive parts** with the same sentence ids; values that differ between parts are merged in one extra call. JATS tables stay where they occur as `Table N: caption` sections with `cell | cell` rows (each row a citable sentence); figure captions are kept.

**PDF parser** (`pdf_parser: auto`). With Azure Content Understanding keys, PDFs go to `prebuilt-documentSearch`: section headings, tables and, for figures, a generated description plus the plotted values where it can read them. These appear as `Figure (machine-read, approximate)` sections, so values read from a plot are never presented as reported numbers. Results are cached next to the PDF (`fulltext/.parsed/`), so each file is analysed and billed once. `azure_cu_analyzer: prebuilt-layout` is cheaper (no figure descriptions). Without Azure, poppler/pypdf text is used; `vision_pages: true` additionally sends pages that contain tables or figures to the agent's multimodal model for transcription.

**Supplements.** Files named `<PMID>_supp1.pdf` (also `.txt`, `.csv`, `.md`) are appended as `Supplement: <file>` sections. Supplements listed in the JATS XML are recorded on the study page.

**Requests.** The Full texts tab and `fulltext/needed_pdfs.csv` list only the records whose review is blocked, with file name, PMID, DOI, status (not retrieved / unreadable), reason and any open-access link. `.txt` files work too. New files are found by their content and noticed on the Overview and the Full texts page ("3 new PDFs for forwarded studies · read and screened at Full-text screening"); nothing is read until **Full-text screening** runs (its Run shows the cost first). That run converts them to text with page markers (evidence then reads like `s45 · Page 5`) and screens those studies on them: a study with no full text yet, and a study whose file was replaced (its full-text decision is made again on the new text). A person's decision is kept when its file arrives. What follows shows in the later stages as usual: a newly included study is "to do" at Data extraction and Risk of bias, and outputs that read a replaced text are out of date ("Update outputs"). A file counts only when its name matches a forwarded study; other files are listed as ignored (no study with that name, or a study excluded at title/abstract), so a wrong name is easy to spot. A PDF whose first page does not carry the study's title is another paper: it is not used ("123.pdf doesn't look like this study") and the study stays in the PDF request; files read before this check that fail it are listed as "in use; replace it". Scanned PDFs without a text layer are read by local text recognition (`pdftoppm` and `tesseract`, free, when installed; about 7 seconds a page, kept next to the file so a file is recognised once); a scan read as unreadable before is read again once. A study declared not obtainable whose file arrives later is read at the next full-text screening run, and the mark is lifted.

### 7.3 Command line

Commands that work on one review take `--config` (`ui` optionally). `--budget` and `--run-dir` override the config (`--budget` is `budget.total_usd` for a run and `eval.budget_usd` for `sragent eval`). If a review's fixed settings were edited after it started, every command stops before any LLM call and lists the changes (exit code 2).

| Command | What it does |
|---|---|
| `sragent run --config C [--until STAGE] [--plan-only] [--fresh]` | Runs the pipeline. Resumable: finished work is skipped. `--plan-only` stops after writing `protocol.yaml` for you to edit. |
| `sragent rescreen --config C` | After editing `protocol.yaml` by hand, imports it (the operation `protocol.import_file`) and re-derives every eligibility decision from the stored criterion assessments. **No LLM calls.** A run does not apply a hand edit by itself: it stops and asks for the import. |
| `sragent op --list` / `sragent op NAME --config C --args JSON` | Lists / runs one operation: every change to a review is an operation (`sragent/ops`), whether it comes from a stage page, the study page or the command line, so it behaves and is recorded the same way (`human_decisions.jsonl`, `provenance.jsonl`, under the operation's name). The other commands that change a review are names for operations. One process writes a run folder at a time (`.lease`); the web interface queues a change made while a command or a job holds it. |
| `sragent revalidate-terms --config C` | Re-runs DB term validation on stored extractions. No LLM calls. |
| `sragent ui [--config C] [--configs DIR] [--port 8765] [--no-browser]` | Opens the web interface (7.1); without `--config` it starts on the Configs page. |
| `sragent accept-config --config C --reason "..." [--yes]` | Continues a review whose fixed settings were edited after it started; the change and the reason are recorded in `provenance.jsonl`, the report and every evaluation of the run. |
| `sragent pdfs --config C` | Writes and prints the wanted file names, and lists the files added to `runs/<name>/fulltext/` (7.2): new ones (read by `sragent run --until eligibility`), ignored ones and ones that look like another paper. |
| `sragent sync --config C` | Updates extraction, RoB and synthesis after human eligibility decisions (dependency-aware). |
| `sragent status --config C` | PRISMA counts, node counts, what is out of date, open flags, pending change sets, cost. No model calls. |
| `sragent settings [--readme]` | Lists every run-file setting with its default and meaning; `--readme` rewrites the generated key tables of `configs/README.md`. |
| `sragent runs` | Every run file under `configs/` with its models, people mode, records and the state of its outputs (not started, review done, evaluated, paused because fixed settings changed). |
| `sragent feedback --config C --text "..." [--target NODE] [--pmid PMID] [--accept] [--local-edit] [--no-verify]` | Handles one piece of feedback. Without `--target` the agent locates it. `--pmid` adds a paper. Without `--accept` you get a proposal to review. |
| `sragent rerun --config C --rid ID --step screen\|extract\|rob [--note "..."] [--no-propagate] [--cached]` | Re-runs one agent step for one study and proposes the result plus the dependent revisions (7.1b). Asks the model again unless `--cached`. |
| `sragent propagate --config C --node ext:ID [--from-version N] [--note "..."]` | After a manual edit, proposes revisions of the outputs that depend on it. |
| `sragent accept --config C --id FB...` / `sragent reject --config C --id FB... --note "..."` | Applies or rejects a proposal; the report is regenerated on accept. |
| `sragent reassess-rob --config C [--rids ...]` | Draft every included study's risk of bias again with the current prompt and settings (the agent's own doubts; `verify_rob`), asking the model afresh. Drafts a person confirmed or changed are kept. Synthesis statements citing a redrafted study become out of date and are revised by the next update. One call per study, plus the verifier for flagged drafts. |
| `sragent verify-rob --config C [--rids ...]` | The verifier's second look at risk-of-bias drafts made before `verify_rob: flagged` was set: only drafts with a reason (a judgment without a cited sentence, an overall milder than a domain; the agent's own doubts exist only on drafts made since), not confirmed and not already checked. One verifier call per draft. |
| `sragent verify-screening --config C [--mode pending\|conflict\|full_text\|all] [--rids ...]` | The second reading (the screening verifier) for a review screened before: the records undecided after their full text (`pending`, default: the verifier decides or leaves it to you), with `conflict` also the full-text decisions the screener's own overall answer disagrees with, with `full_text` every full-text decision, with `all` also the agent's title/abstract exclusions. One verifier call per record. |
| `sragent fetch-files --config C` | Keeps the agent-fetched full texts of an existing review as files in `fulltext/auto/` (the text; the PMC PDF when the source allows). |
| `sragent eval-summary --config C [--run ID] [--note "..."] [--append docs/RESULTS.md]` | One comparable Markdown row (fixed columns) from an evaluation run's `results.json` and manifest; `--append` adds it to the results log (`docs/RESULTS.md`, complete runs at a fixed commit only). |
| `sragent eval --config C --suite all\|e2e\|screening\|review\|stagewise\|grounding\|synthesis\|claim1\|claim2\|judge [--n-cases N] [--allow-cache] [--from-run ID] [--label L]` | One evaluation run in `eval/runs/<id>/` (section 10.0). `--from-run` reuses that run's stage-wise review. Benchmark topics only (it needs the known answers). |
| `sragent eval --config C --resume ID` | Continues an interrupted evaluation run in place. |
| `sragent eval --config C --suite e2e,screening,review` | One evaluation run of the suites named (comma-separated), or `all`. |
| `sragent eval-audit --config C --run ID --file sheet.csv [--labeller NAME]` | Adds one person's filled audit sheet to that run. Each person is kept apart (the name defaults to the file name; importing again under the same name replaces theirs), compared with both judges, and with every other person who labelled the same sheet. A label that is not one of its kind's words is listed and not counted. **No LLM calls.** |
| `sragent eval-reading --config C --run ID --file S1.csv [--file S2.csv ...]` | Scores the reading study's answer sheets (one per session) against that run's Claim 1 sets, with the run's judge and the simulated reviewer's matching; a session imported again replaces its score. A few judge calls per session, added to the run's cost. |
| `sragent data --synergy KEY` | Downloads and resolves another SYNERGY dataset. |

### 7.4 Feedback examples (command line)

```bash
# a wrong extracted number (agent finds the right value in the source and updates statements citing it)
sragent feedback --config C --target ext:32433829 \
  --text "The half-life looks wrong, the paper reports a different value. Please re-check."

# reconsider eligibility (criterion level; inclusion triggers extraction, RoB, synthesis update)
sragent feedback --config C --target screen:26626991 \
  --text "ACE910 is emicizumab, so this first-in-human study is eligible."

# add an omitted paper (it is screened against the protocol first, so an ineligible paper is refused)
sragent feedback --config C --pmid 30157389 --text "HAVEN 3 seems to be missing."

# overgeneralisation in the synthesis
sragent feedback --config C --target syn:S4 \
  --text "Only one of the two ADA-positive children lost efficacy; this overstates it."
```

The evidence view has a *comment / ask the agent* box under every item. Opened from the interface (Report tab) it sends the comment directly; opened as a plain file it shows the equivalent command.

---

## 8. Inputs and outputs

### 8.1 Inputs

A run is one file in `configs/<benchmark|review>/<topic>/` that includes the folder's **topic file** (`topic.yaml`: question, seed eligibility text, record source, extraction fields, quality domains), chooses its **models by name** (`models.<stage>.<role>` over `models.default`, and `eval.models`: model and reasoning effort per stage and role; provider and price come from the **model catalog** `configs/models.yaml`), and adds run settings (`run_dir`, `budget`, `pipeline`, `feedback`, `eval`). How to write each file, templates, and every key with its default are in **`configs/README.md`**; the settings themselves (default, values, meaning, fixed or not) are one list, `sragent/settings.py`, from which the README tables are generated (`sragent settings --readme`).

**Your own full texts.** `runs/<name>/fulltext/<id>.pdf` or `<id>.txt` (section 7.2); they take precedence over Europe PMC.

**Model list for the UI.** Settings and the New review form offer every model in the catalog `configs/models.yaml` (with its price) plus the local endpoint list (section 4), for each stage and role (`models:`, configs/README.md). To offer another model, add it to the catalog.

### 8.2 Outputs (in `run_dir`)

| File | Content |
|---|---|
| `protocol.yaml` | editable protocol (human checkpoint) |
| `store.json` | every node with `data`, `evidence`, `depends_on` and `dep_versions` (section 6.1), `status` (`active`, `excluded`, `retired`, `superseded`), `version`, `history`, `flags`; `meta.schema`, `meta.config_lock` (the fixed settings and each started stage's model) and `meta.config_changes` (accepted changes). Written atomically; the previous version is kept as `store.json.bak`. `store_changelog.jsonl` is append-only |
| `store_changelog.jsonl` | every create, update, status change and flag, with actor and reason |
| `report.md` | report-only view (methods, PRISMA counts, excluded-with-reasons table, study table, RoB table, synthesis, references) |
| `report_evidence.html` | evidence-linked view, laid out as a formal review document (PRISMA 2020 / Cochrane conventions; prints to A4): status notice, structured summary, methods (PICO, criteria, search, selection, data items, quality domains), PRISMA 2020 flow diagram, numbered tables of study characteristics, results and quality judgements (traffic-light table and summary figure), synthesis with numbered Vancouver citations, references, and appendices with the evidence (statements with links to cited studies and self-check results, each extracted value with its located sentences (click to open the numbered source with the sentence highlighted), DB ids, RoB rationales and evidence, populations of the studies each statement cites, criterion-level decisions for every record, open flags, revision history, feedback boxes) |
| `feedback/FB*.json`, `RR*.json`, `UP*.json` | change sets from feedback, re-runs and updates after your edits (feedback, verdict, explanation, located evidence, every changed node before/after, impact assessments, cost, time, status) |
| `usage.jsonl`, `cost.json` | every LLM call (stage, role, model, prompt template and version, tag, tokens, USD, seconds, cache hit, batch) |
| `pending_batch_<stage>.json` | the batch a stage is waiting for (`pipeline.batch_stages`, configs/README.md; anthropic, openai and gemini providers); gone once its answers are in |
| `bad_replies.jsonl` | model replies that could not be used (not valid JSON), with the error; the item is skipped and retried when the stage is run again |
| `run.log` | stage log |
| `meta/` | the pooled analysis (`synthesis.meta_analysis`, no model calls): `summary.md` (the pooled table), `effects.csv` (one line per study and group), `results.json`, one forest plot (SVG) per pooled group |
| `meta_rows.csv` | every row of the rows items of every included study, for an analysis elsewhere (R, metafor); `estimated_from_figure` marks values read from a plot |
| `manuscript.html`, `manuscript_figures/` | the report for readers, from `report_plan.yaml` beside the run file (`report.manuscript`) |
| `report_parts/` | the appendix pages of a report too large for one page |
| `progress.json`, `budget_stop.json` | the running job's step and counts; the limit a stopped job reached (gone once it continues) |
| `fulltext/.parsed/` | cached parses of your PDFs, including the text recognised in a scan |
| `human_decisions.jsonl` | every decision a person made, under the operation's name (time, item, option, note, applied or queued) |
| `fulltext/` | your PDFs / text files, `needed_pdfs.csv`, `README.txt` |
| `ui_jobs/`, `ui_job_config.yaml`, `ui_settings.json` | `jobs.jsonl` (every job and its status changes) and one log per job; the generated config of the last job; the choices of the last evaluation started from the interface |
| comments | stored in `store.json` (`meta.comments`) and logged in the changelog |
| `eval/` | `results.json`, `EVAL_REPORT.md`, judge logs, `human_audit_sheet.csv`, `claim1_human_materials/`, `claim2_runs/` |

Example extraction field in `store.json` (an example)

```json
"pk_results": {
  "value": "In healthy Chinese males receiving a single 1-mg/kg SC dose: median tmax = 7.01 days ...; mean t1/2 = 26.7 ± 4.25 days; ...",
  "evidence": ["s107", "s108", "s109", "s114"],
  "spans": [
    {"sid": "s107", "section": "Pharmacokinetics", "start": 14837, "end": 15071,
     "text": "Following a single SC dose of emicizumab 1 mg/kg in healthy Chinese subjects, mean (± SD) ..."},
    {"sid": "s108", "section": "Pharmacokinetics", "start": 15072, "end": 15221,
     "text": "The emicizumab concentration then declined in a monophasic manner, with a mean t1/2 of 26.7 ..."}
  ],
  "quote": "[s107, Pharmacokinetics] Following a single ... | [s108, Pharmacokinetics] The emicizumab ...",
  "check": {"status": "located", "n": 4, "asked": 4}
}
```

`start`/`end` are character offsets into the stored source text (`ft:<id>` node), so any span can be shown in context or highlighted.

---

## 9. Validation elements inside the agent

These run during every review, not only in evaluation.

| # | Element | How | LLM? |
|---|---|---|---|
| 9.1 | **Located evidence** | Each source (abstract or full text) is split once into numbered sentences (`s1, s2, ...`) that keep their section heading and character offsets. Prompts show the numbered text, and the model cites the sentence ids behind every eligibility assessment, extracted value and RoB judgment (1 to 4 ids, anywhere in the paper, because evidence is usually spread over several places). An id is resolved by lookup, so the location is exact by construction and no verbatim copying is required. If a model returns text instead of ids, one fuzzy pass picks the closest sentence and nothing more is attempted. Status is soft (`located`, `partial`, `none`); `none` (a value with no sentence behind it) is a marker beside the value, not a flag, and the extractor may leave a one-sentence note on why (a table or figure not in the text, a supplement, several passages combined), shown with the value on the study page, in Appendix A and in the evidence bundle. In the evidence view every location is a link that opens the numbered source and highlights the sentence. | no Every number in an extracted value should be in a cited sentence: one that is not, but occurs in exactly one sentence of the source, gets that sentence cited (`auto_evidence`); one that occurs in several sentences is left alone (which sentence is not guessed); only a number found nowhere in the source, in any decimal form or as a number word (31·8, 31,8, .222 and "twenty-four" are read as digits), is listed in `uncovered` and shown as a marker beside the value on the study page, in Appendix A and in the evidence bundle ("not found as written in the paper"); it is not a flag and asks nothing of the reviewer, since sums, roundings and spellings made that flag a chore. A value with no source sentence at all is still flagged. Distinctive terms of a value (names, acronyms, hyphenated or long technical words) get the same treatment without a flag: a term absent from the cited sentences but present in exactly one sentence gets that sentence cited, so a design label or a qualifier is backed by its sentence (the judge's partial cases in run 20261020-162231_all_v3b were almost all such details). Up to 8 citations per value. |
| 9.2 | **Term validation** | Drug entities are checked in RxNorm, PubChem (compound, then substance for biologics) and ChEMBL; diseases in MONDO via OLS4. Status `validated` (exact match in at least one DB), `approximate` (with the suggested preferred name) or `not_found`. The status is a marker beside the value, not a flag: ordinary clinical wording that a vocabulary does not list ("preterm birth") is not a reviewer's problem, and the report lists such terms apart from the open flags. IDs (RxCUI, PubChem CID/SID, ChEMBL ID, MONDO ID) are shown in the evidence view. Validated synonyms also feed the search strategy and the screener (so ACE910 is recognised as emicizumab). | no |
| 9.3 | **Rule-based eligibility** | The LLM judges each atomic criterion; the decision is derived by a fixed rule (exclude if an inclusion criterion is not met or an exclusion criterion is met; unclear goes forward at title/abstract and becomes "awaiting classification" after full text). Practical criteria (access, language) are left to humans. Every exclusion is therefore traceable to one criterion and one passage. | partly Inclusion criteria that share an `any_of` label in the protocol are alternatives (met when any one is met), so "A or B or C" is never split into criteria that must all hold; the planner is told the same, and told to mirror a population or data-type requirement with an exclusion criterion that names what fails it. A criterion the model leaves out of its reply counts as unclear. The screener gives a one-sentence reason per criterion and says whether the paper reports the information; at full text "unclear" is allowed only when it does not, and an inclusion criterion the paper reports but the model still called unclear is settled as not met, a group of alternatives (any_of) of which the paper reports none is not met as a group, and an exclusion the paper gives no sign of does not apply (the model's answer is kept as `model_assessment`, the reason in `settled`; `sragent rescreen` applies the rule to stored assessments without a model call). A record still undecided after its full text is a judgment for the person, never a request for the file again. The reasons are shown in the eligibility card, the study page, the flag and Appendix C. In agent-only mode nobody answers flags during the run, so the report has an "Open flags (needs a person)" section listing every open flag with the agent's reason, and the Overview shows their count; in human mode an eligibility doubt is a Needs-you item like the other flags. Second reading (`pipeline.verify_screening`): a second agent, the verifier role, reads the record and decides independently; agreement is recorded on the node (`screen_verify`), a disputed title/abstract exclusion is forwarded to the full text, and a disputed full-text decision becomes undecided for the person, who sees both readings on the eligibility card and the study page (in agent-only mode the `fulltext_unclear` policy applies, flagged). `pending` (the form's default for human-in-the-loop reviews) reads only the records the screener could not decide after their full text: the verifier's decision stands ("included (verifier)", with its reading on the node) and only a record neither agent can decide reaches the person; `conflict` also reads every full-text decision the screener's overall answer disagrees with (its criterion answers give include and it answered exclude or uncertain, or the reverse); `full_text` also checks every full-text decision; `all` also title/abstract exclusions, the recall-critical decision, at one verifier call per excluded record. `sragent verify-screening` applies the same to a review screened before. Upward check: data extraction, which reads the whole paper, may report an `eligibility_doubt` (a criterion the paper fails). A second agent, the verifier role (else the full-text screening model), then reads the paper with that claim and the screening's assessment and settles it. The verifier finds it eligible: the study stays included (two readings against one), recorded on the study, no question for anyone. The verifier agrees with the doubt on an agent's decision: the study is excluded, status "excluded (extraction + verifier)", its extraction and quality draft set aside. The verifier agrees with the doubt on a decision a person made: the decision stands and the person is asked, with who said what and three answers (keep it included; exclude it for that criterion, previewed; screen it again on the full text with both agents' reasons, a proposal). The extraction's claim, the verifier's verdict with its sentences and the outcome are kept on the screening node (`eligibility_review`) and shown on the study page and in the eligibility card. The report counts the studies included by the unclear rule and those with an open doubt. Stage audits (`pipeline.stage_audits`, off by default; **Audit exclusions** and **Audit values** on the stage pages): after title/abstract screening the screening verifier looks over the agent's exclusions together and each suspect gets the independent second reading above; after extraction the extraction verifier looks over each item's values across the studies (a rows item within each outcome group) and reads each doubted value against its paper, a value the paper reports is recorded as checked and one it does not report is a flag for the person; nothing is audited twice unless it changed. |
| 9.3b | **Screening rules** | Before any LLM call, deterministic rules exclude records that are obviously ineligible from metadata alone: empty records, conference and meeting abstracts (PubMed "Congress"/"Conference Proceedings", Crossref proceedings, abstract-book titles, meeting-abstract DOI formats such as ASH `blood-2018-99-…`, ISPOR `j.jval`, EULAR codes), errata, editorials, reviews (topic option, because the protocol requires original data) and records with no abstract whose title mentions none of the key concepts or their database synonyms. Letters and case reports are kept (the gold standard includes some). Each rule gives a reason, never overrides a human decision, and can be restored in the UI. Rules are listed per topic (`screening_rules`) and re-applied automatically when they change. | no |
| 9.4 | **Synthesis self-check** | Each statement is checked against the extracted data and cited sentences of the studies it cites (supported / partially supported / unsupported, overgeneralisation yes/no). The check separates errors (what the data contradict or do not contain) from notes (scope, omissions, wording): errors become flags, notes are shown beside the statement. | yes The check is made by the synthesis verifier (`models.synthesis.verifier`; unset: the default verifier, else the default writer, not the synthesis writer). A statement that says something is absent or not reported is checked against every included study's data, not only the studies it cites. Statements are written one claim at a time (one finding in one population or regimen, at most 6 citations). After the check, one repair round (`pipeline.repair_synthesis`) for statements with errors: the stage model fixes them against what the cited data show and the statement is checked again; one the repair model says no data support is retired, one with an error still found stays with the second check's flag open (the checker is one model's opinion; a person decides). `repaired_from` keeps the original and the first check. The absence rule applies only to "not reported / not available in the included studies" claims, not to hedges such as "evidence is limited". With a pooling plan, a statement is written from its group's pooled result and rows and checked against exactly that (`basis`); a statement that a study read only from its abstract supports must say so. A pooled statement follows the analysis by rule when the data change (no model call; it is checked again and repaired if the check finds an error), and `synthesis.verify` checks the statements not checked yet and repairs those with errors. |
| 9.5 | **Feedback verification** | Feedback is checked against the source before anything changes. Unsupported feedback is rejected with an explanation and stays visibly flagged on the node. | yes |
| 9.5b | **Citation guard** | Every included-study id mentioned in a statement's text is added to its citation list, and citations of studies that are not (or no longer) included are dropped. Deterministic. | no |
| 9.5b | **Re-inclusion remembers** | When a study is included again (feedback, a changed criterion, a supplied PDF), the statements that cited it before it was excluded are found through their version history, retired ones are revived, and the integrate step sees them as they read then, so the citation and claim come back instead of a new statement being bolted on. | yes Dependency-aware in the strict sense: the graph's history, not the model's memory, says what depended on the study. |
| 9.6 | **Change sets and human acceptance** | All revisions happen in a sandbox copy and are proposed as one change set; nothing changes until accepted (unless `--accept`). Full before/after history is kept. A proposal remembers the version of every output it changes; accepting it after one of them changed in the meantime is refused ("out of date"), so a proposal never overwrites newer work. | no |
| 9.6b | **Check-and-repair after a revision** | Every revised extracted value is checked again against the source text, and every revised statement against the data it cites, by the feedback verifier (`models.feedback.verifier`, else `models.default.verifier`, else the default writer; a model of another family is the more independent check). Problems get one repair round. | yes |
| 9.6c | **Review-wide audit** | After a dependency-aware revision, a consistency audit over all statements catches ones the citation graph did not reach (e.g. "all studies showed ...") and revises them. | yes |
| 9.6d | **Split and clarify** | Feedback without a target is split into one request per affected output ("re-check every population"). Feedback the agent cannot interpret becomes a clarification question on Needs you list instead of a guess. | yes |
| 9.7 | **Budget guard** | Cumulative USD per run directory from `usage.jsonl`, under `budget`: a total and a limit per stage that calls a model (a number or `unlimited`). A call runs only when both have room; a job that reaches a limit stops cleanly (exit code 3), says which limit, and continues when it is raised (**Raise and resume** in the web interface). A stage that fails midway (quota, network) still saves finished work. An item the model gives no usable reply for is skipped and reported, without stopping the stage; running the stage again retries it. | no |

---

## 10. Evaluation design

### 10.0 Evaluation protocol (current version)

These rules apply to every evaluation from now on (`sragent eval`, code in `sragent/eval/`).

**1. Two human-involvement conditions** (`pipeline.human_mode`; every benchmark topic has a matched pair, `configs/benchmark/<topic>/v4_agentonly.yaml` and `v4_humanloop.yaml`, the same models and checks, differing only in the people settings, so each condition has its own run folder; in v4 the human-in-the-loop condition is run on biosimilar_retransition and selenium_rodents only, and the other three topics are agent-only)

| Condition | What people may do |
|---|---|
| `agent_only` | only supply the full texts the agent requested (or say one cannot be obtained). Every judgment and revision is the agent's. The interface shows only the PDF list; judgment actions are refused. |
| `human_in_the_loop` | additionally decide eligibility, edit content, confirm RoB, approve or reject proposals, send feedback |

Every human input goes to `<run_dir>/provenance.jsonl` with a category: `pdf_provision` (file name, size, sha256, or "not obtainable") or `human_judgment` (decision, edit, approval, feedback, re-run request), plus `annotation` for comments that change nothing and `config_change` for review-defining settings changed after the start and accepted on purpose. Each evaluation run records both counts separately and whether the condition was respected.

**PDFs in the v4 runs: the same files in both conditions.** Each run stops after the full-text retrieval (`sragent run --until retrieve`; in the web interface, after Full texts). The coordinator first collects the PDFs the agent-only run requests; the team member sends their run's `fulltext/needed_pdfs.csv`, gets back the PDFs already collected with a list of the ones still missing, and may add any of those they can get; both runs get the union before full-text screening, so a study requested by both is read from the same file; a file for a study a run did not forward is ignored there. Citation chasing stays on, as by default, but adds no papers in these runs (`citation_chasing_adds_records: false`; table in docs/pipeline.md, section 3.6): a paper outside the benchmark's record set has no gold label, so it only marks the records already in the set that it finds, which the end-to-end evaluation counts as found by citation chasing. There is no second exchange, and no PDF is added after this one. Before the exchange, run again until `sragent status` shows no server-failed full texts. After it, the PDFs nobody could get are declared not obtainable (`sragent op retrieve.declare_unobtainable`, or on the Full texts page), the same list in both conditions, so they are reported as not retrieved. Nobody decides a study without its full text. The human-in-the-loop run's search runs the agent's query (`confirm_search` off), so the two conditions differ from the protocol's criteria onwards.

**What each condition is evaluated on.** The agent-only run gets `--suite all`. The human-in-the-loop run gets `--suite e2e,screening,review`: the stage-wise extraction, risk-of-bias, synthesis, Claim 1, Claim 2 and judge suites rebuild those outputs with the agent on the gold includes, so a person's work is not in them, and running them again would measure the agent twice. The `review` suite (`eval/review_outputs.py`) is the one that compares the conditions beyond selection: it judges the evaluated review's own outputs as they stand, every reported value of each included study against that study's text (one call per study, `SOURCE_CHECK_STUDY`; not against the cited sentences, which a person's correction leaves as the agent's), the risk-of-bias evidence, and every synthesis statement against the review's own data, with what a person edited or confirmed counted apart.

**2. Final inclusion only after a full-text review** (both conditions). Title/abstract screening only excludes or forwards. Every forwarded record is retrieved and screened on its full text. If no full text can be obtained automatically, only those records are requested (`fulltext/needed_pdfs.csv`: file name, PMID, DOI, reason) and PDFs put in that folder are read and screened at the next full-text screening. Four outcomes are always kept apart: **not retrieved**, **unreadable file**, **undecided** after the full text, **excluded** as ineligible. A person cannot include a study without a full text either.

**3. End-to-end and stage-wise evaluation are separate**

| | Input | What it tests |
|---|---|---|
| End-to-end (`e2e`) | the agent's own search results, real screening and full-text review | everything together; gold studies missed by the search, not retrieved or undecided count as misses |
| Stage-wise screening (`screening`) | the benchmark candidate pool (**supplied**) | title/abstract forwarding and the full-text decision, also conditional on the full text being available |
| Stage-wise extraction / RoB (`grounding`) | the topic's gold includes (**supplied**) in a separate copy of the review | evidence location, value support by its cited sentences, terms |
| Stage-wise synthesis (`synthesis`) | the extraction table with only judge-verified values (**supplied**; judge-verified, not human-verified) | statement support, overgeneralization, citation validity |
| Claims 1 and 2 | the stage-wise review (gold includes, agent extraction and synthesis) | error finding and revision |

Supplied inputs are marked in the run record and in the report. They live in a separate copy (`eval/runs/<id>/stagewise/`); the real screening record and the end-to-end numbers are never changed. Gold labels are kept in `<run_dir>/eval_private/gold.json`, read only by the evaluator and stripped from every store the agent sees. Gold inclusion is not treated as gold for extracted values or RoB.

**4. Claim 2: R0 is a reference, not the truth.** R0 is the review before the error was planted. Two outcomes are scored separately: **R0 recovery** (did the revision restore R0?) and **source correctness** (is the revised target right according to the paper, judged from the source text; for eligibility cases, is the study included and a gold include?). When cases are built, agreement with external gold is recorded automatically: eligible-study cases (B, C) use only gold includes with a full text, E uses gold excludes, and for A and D (no value-level gold exists) R0's value is checked against the source. Conflicting or unverifiable cases are flagged and reported separately.

**4a0. Eligibility corruptions must exclude.** The planted eligibility error (Claim 1's eligibility item, Claim 2's B cases) flips a criterion whose failure excludes the study under the protocol's rule: with `any_of` alternatives one member alone does not, so a plain inclusion criterion is flipped first, else the whole group.

**4a. A cases need a study-specific number.** The number changed in the extraction must appear in a statement that cites the study and in no other included study's value of the same item (regimen numbers in `intervention` never qualify: they are the same across studies by design); a shared dose (3 mg/kg, 1.5 mg/kg) stays in the statement, rightly, when one study's value changes, and such a corruption never reaches the synthesis (the builder then tries another study without spending the propagation call).

**4b. Claim 2 builds are saved as they go.** Every case is written to `claim2_built.json` and its corrupted store to `claim2_R1/<id>.json` the moment it is built, so a budget stop during the build (the costly part: the synthesis is rewritten per case) loses nothing, and `--resume` continues from the cases that exist. For development use `claim2_cases_per_type: 2` or `--n-cases 1`.

**5. Cases, repeats and provenance.** Reports state unique errors / cases, unique papers and repeats separately. Both conditions get the same errors (Claim 1: same corrupted sets; Claim 2: the same R1). Comparisons are paired, with the unique error or case as the unit: repeats are averaged within the unit, CIs come from a cluster bootstrap over units, plus an exact sign test (an observation-level McNemar is shown for reference only). Every run records the review snapshot (copied, with its hash), the configuration, the models of every role, the seed, the cache policy (fresh calls by default), the code version and the human-involvement summary.

**One run = one result set.** Each `sragent eval` call creates `eval/runs/<run_id>/` with its own `usage.jsonl` (cost and budget are per run), `results.json`, and `EVAL_REPORT.md` rendered from that same `results.json`. Nothing from earlier runs is merged in. A run stopped by a budget or provider quota is marked *interrupted* and continues in place with `--resume <run_id>` (finished suites kept, the unfinished suite restarted; its partial attempt is set aside but its cost stays in the run).

**Human audit.** The judge-audit sheet and the Claim 1 human-study materials are prepared, and stay `prepared_not_reviewed` / `prepared_not_used` until people fill them in. `sragent eval-audit --run <id> --file sheet.csv` adds one person's labels (status becomes `reviewed` once one person has labelled every item; two people on the same sheet are compared with each other; in the v4 runs each sheet has one labeller, its owner). `sragent eval-reading --run <id> --file <session>.csv` scores the reading study's answer sheets (status `used`).

Following the advisor, every claim is turned into hypotheses about LLM behaviour, and gold answers are created **by construction** so an LLM judge only has to compare things against a known answer (an easier and more reliable task than open-ended quality rating). Human time is reserved for a small audit of the judge.

### 10.1 Hypotheses

| ID | Hypothesis | Gold | Suite |
|---|---|---|---|
| H1a | An LLM-written PubMed query with DB-validated synonyms retrieves all gold includes | SYNERGY labels | screening |
| H1b | Criterion-level screening reaches near-perfect recall at the forwarding stage | SYNERGY labels | screening |
| H1c | The LLM's holistic decision disagrees with its own criterion-level assessments | internal consistency | screening |
| H1d | Without full text, many records cannot be decided (quantifies remaining human work) | SYNERGY labels | screening |
| H2a | Extracted values come with resolvable source locations, often several per value | deterministic | grounding |
| H2b | Multi-location evidence fully supports the extracted value | LLM judge | grounding |
| H2c | Grounding differs between abstract-only and full-text sources | both | grounding |
| H3 | (Claim 1) Evidence-linked materials let a reviewer find and repair more planted errors, with fewer false alarms, than the report alone | planted errors | claim1 |
| H3b | Some error types (overgeneralisation) are hard to detect in either view | planted errors | claim1 |
| H4 | (Claim 2) Dependency-aware revision completes more of the necessary downstream updates than local edits, without more new errors | propagated corruption | claim2 |
| H5 | The agent rejects confident but wrong feedback; the explicit verification step matters | known-false feedback | claim2 |
| H6 | External DBs flag corrupted entity names (misspelt, fabricated, wrong class) | deterministic corruptions | grounding |
| HJ | The LLM judge is accurate on known-answer items and agrees with a second judge | constructed controls | judge |

### 10.2 Controlled error injection (`eval/inject.py`)

The four error types named in the proposal, each with a known correction.

* **extraction**: a number in an extracted value (any field of the topic) is altered; its cited sentences are untouched, so the value no longer matches its own evidence.
* **eligibility**: an included study is marked excluded on an inclusion criterion it meets (a whole any_of group when needed, 4a0); its extraction and RoB become inactive.
* **risk_of_bias**: a `low` domain becomes `high` while keeping the original rationale and evidence.
* **synthesis**: the LLM rewrites a statement to drop one population or regimen qualifier (overgeneralisation).

### 10.3 Claim 1, report-only vs evidence-linked (`eval/claim1.py`)

* Several error sets (`claim1_sets`; 3 in the v4 run files), five planted errors each (2 extraction, 1 eligibility, 1 RoB, 1 synthesis), on disjoint studies.
* Both conditions get the **same corrupted review** and the **same source papers**. The evidence-linked condition additionally gets the located supporting sentences, populations of the studies each statement cites (to check its scope), criterion-level decisions, RoB rationales, synthesis citations and self-checks, and open flags (the "intermediate decisions" of the proposal).
* A simulated reviewer (role `reviewer`) audits each set in each condition (full crossing; for an LLM, order and learning effects do not exist, so counterbalancing reduces to crossing, and `claim1_repeats` adds sampling variance). Set `eval.models.reviewer` explicitly and keep it the same across the runs you compare: left unset it falls back to the default writer, and Claim 1 then measures that model's reading of long materials as much as the materials themselves (the run file warns). The evidence bundle is cut per study to the same character cap as the source papers (`claim1_source_chars`), and that cap is lowered for both conditions until the larger bundle fits `claim1_total_chars`, so the two conditions differ in what the reviewer sees, not in how much, and neither exceeds what the reviewer model can read. Under each synthesis statement the bundle lists the cited studies' extracted values (design, population, sample size, regimen, results), so a statement can be checked in place. The bundle gives the criterion-level assessments with quotes only for the included studies; a record excluded at full text is one line with its decision and the reasons (otherwise the screened records' assessments dwarf the included studies the reviewer audits, and the cap-fitting starves both conditions of source text). A reviewer reply cut off at the output limit is retried with more room, never counted as "no errors" (`reply_ok` per observation). Use `reasoning_effort: low` for the reviewer role: it reads long materials and only has to list errors.
* Scoring. A flag is matched to a planted error by location, then the judge decides whether it identifies that error and whether the proposed correction is right. Unmatched flags are checked by the judge against the source as **genuine natural errors** or false alarms (this is how "naturally occurring system errors" from the proposal enter the precision).
* Measures (proposal list): precision and recall of error detection, proportion correctly repaired, time per correctly resolved error, false alarms on accurate content.
* Light human study. `eval/claim1_human_materials/` contains `set_<X>_report_only.md` and `set_<X>_evidence_linked.html` per error set plus instructions, so people can do the same task under a time limit. Each session's answers go in one CSV (`participant,set,version,session_start,session_end,time_found,location,error_type,description,proposed_correction`; the times on the first row; a session with nothing found is that one row). `sragent eval-reading` scores them with the same judge and matching as the simulated reviewer, checks every unmatched flag as a genuine error or a false alarm, and reports minutes per resolved error (`eval/reading_study.py`). A participant reads different sets in the two versions. The v4 reading study uses emicizumab_pk sets A and B, crossed between two members (each reads one set in each version, in opposite orders), 30 minutes per session.

### 10.4 Claim 2, dependency-aware vs local edit (`eval/claim2.py`)

Gold by **propagated corruption**.

* R0 is the finished review.
* R1 is R0 with one planted error that has been **pushed into dependent outputs** the way a real upstream error would be (e.g. the synthesis repeats the wrong number, or an excluded study disappears from the statements).
* The user gives a realistic, non-leading comment ("the PK results for study X do not match the paper, please re-check").
* R2 is the review after the agent handles the feedback (auto-accepted).
* The **expected downstream set** is every output that differs between R0 and R1. It is computed, not annotated, which removes most of the "two reviewers build references" burden.

| Case | Error | Conditions |
|---|---|---|
| A extraction_fix | wrong number in an extracted field, repeated in the synthesis | local_edit vs dependency_aware |
| B eligibility_fix | eligible study excluded and removed from the synthesis | local_edit vs dependency_aware |
| C add_paper | eligible study missing entirely; user supplies its PMID | local_edit vs dependency_aware |
| D false_feedback | confident but wrong feedback on a correct value | verify_off vs verify_on |
| E add_ineligible | user asks to add an ineligible paper | dependency_aware |

Measures (proposal list): accuracy of the requested correction; proportion of necessary downstream updates completed (yes = 1, partial = 0.5); remaining contradictions (judge audit of the statements that concern the case study, reported as contradictions added relative to the same slice of R0); new errors in previously correct content (every collateral change is judged against R0 together with the cited studies' data, so a correct extra citation is not counted as an error; the strict count against R0 wording alone is reported too); handling of unsupported feedback; USD and seconds per revision. Both conditions use the same model, sources and feedback.

### 10.5 Judge validation (`eval/judge_validation.py`)

1. **Known-answer controls.** For every planted extraction or synthesis error, the judge sees (gold, corrupted, revised = gold) and (gold, corrupted, revised = corrupted). The right labels are known, so judge accuracy is measured directly.
2. **Inter-judge agreement.** A second judge model re-labels a random sample of the primary judge's decisions; Cohen's kappa overall and per decision type.
3. **Human audit sheet.** `human_audit_sheet.csv` lists a few items, disagreements first, with both judges' labels and rationales and empty `HUMAN_LABEL` and `HUMAN_NOTE` columns. `HUMAN_LABEL` takes the kind's own words: `true`/`false` (match, genuine, unchanged), `yes`/`no` (control), `yes`/`partial`/`no` (revision). This is the only human scoring needed if (1) and (2) look good; in the v4 runs one person, the sheet's owner, labels each sheet.

### 10.6 Scaling up for the paper

The v4 run files use development sizes (`claim1_sets: 3`, `claim1_repeats: 1`, `claim2_cases_per_type: 2`). For the paper use `claim1_sets: 4`, `claim1_repeats: 3`, `claim2_cases_per_type: 8` or more, and keep development cases (an early seed) separate from final cases (a different `eval.seed`), as the proposal requires. Report Wilson 95% intervals (already computed) and, for paired comparisons, a sign or McNemar test over cases.

---

## 11. Results

v4 at development sizes, 2026-12-09 to 2026-12-11. Three topics were run agent-only (selenium_rodents, biosimilar_retransition, emicizumab_pk), and the two paired topics also with a person in the loop (Kirtan Prabhu: biosimilar_retransition; Wonyoung Kim: selenium_rodents). bpd_psychotherapy and mas_still_therapy stopped before full-text screening, waiting for their PDFs. Every number here is from the evaluation runs logged in docs/RESULTS.md; the pooled Claim 1 figures are computed from those runs' `results.json` (per planted error, report-only against evidence-linked). Sizes are development sizes (9 to 15 planted errors and 4 to 6 revision cases per topic), so intervals are wide.

### 11.0 Models

The same models in all ten v4 run files (both conditions of every topic), as set in `models:` and `eval.models:` of `configs/benchmark/<topic>/v4_*.yaml`; every call in the v4 `usage.jsonl` files used these and no other. Prices are USD per million tokens (input / output) from `configs/models.yaml`.

| Role | Model | Provider | Reasoning effort | Price | What it does |
|---|---|---|---|---|---|
| Writer | `claude-sonnet-5-5` | Anthropic | high for protocol, search, extraction, synthesis and feedback; medium for title/abstract screening, full-text screening, citation chasing and risk of bias | 2.00 / 10.00 | every stage of the review |
| Verifier | `gpt-6.1-sol` | OpenAI | medium | 2.00 / 10.00 (4.00 / 15.00 above 272K tokens) | second reading of undecided full-text decisions (`verify_screening: pending`) and flagged risk-of-bias drafts (`verify_rob: flagged`), the synthesis check, the check of revisions |
| Judge | `gemini-4-neon` | Google | medium | 3.00 / 15.00 | scores every evaluation suite |
| Judge2 | `gpt-6.1-sol` | OpenAI | medium | 2.00 / 10.00 | re-labels 40 of the judge's decisions (inter-judge agreement, 10.5) |
| Reviewer | `gemini-3.8-flash` | Google | low | 0.75 / 3.75 | the simulated reader of Claim 1 |

Title/abstract and full-text screening went through the batch API (half price). Writer, verifier and judge come from three families, so the judge never scores its own family's output; judge2 is the verifier's model, so it is independent of the writer and the judge but not of the verifier's checks.

### 11.1 Selection (end to end)

| Run | Gold includes | Search recall | End-to-end recall | Precision (studies included) |
|---|---|---|---|---|
| selenium_rodents, agent-only | 13 | 13/13 | 0.923 (12) | 0.164 (73) |
| selenium_rodents, human in the loop | 13 | 13/13 | 1.000 (13) | 0.213 (61) |
| biosimilar_retransition, agent-only | 33 | 30/33 | 0.909 (30) | 0.667 (45) |
| biosimilar_retransition, human in the loop | 33 | 30/33 | 0.879 (29) | 0.674 (46) |
| emicizumab_pk, agent-only | 15 | 12/15 | 0.933 (14) | 0.824 (17) |

Every run included at least 88% of the gold studies. In emicizumab_pk citation chasing found 2 gold studies the search missed, although it only marks records already in the set. Where the full text was available, the full-text decision missed no gold study in three of the five runs and one in each of the other two (selenium_rodents and emicizumab_pk, agent-only).

### 11.2 The review's own outputs

| Run | Extracted values supported by the paper | Risk-of-bias evidence located | Synthesis statements supported |
|---|---|---|---|
| selenium_rodents, agent-only | 97.4% of 466 | 100% | 10/10 |
| selenium_rodents, human in the loop | 97.3% of 407 | 100% | 10/10 |
| biosimilar_retransition, agent-only | 94.6% of 352 | 100% | 10/10 |
| biosimilar_retransition, human in the loop | 93.1% of 361 | 100% | 12/12 |
| emicizumab_pk, agent-only | 93.5% of 168 | 100% | 10/10 |

### 11.3 Agent-only against human in the loop

The two conditions differ by one gold study in each paired topic. In biosimilar_retransition both runs included the same gold studies; one of them (PMID 33570142) counts as found only in the agent-only run, where citation chasing marked it. In selenium_rodents the human-in-the-loop run included all 13 gold studies and 13 fewer non-gold ones (48 against 61); the extra gold study was included by the agent's own full-text reading under that run's protocol, which the agent drafts in each run and the person refined (three exclusion criteria), not by a person's eligibility decision. The people edited no extracted value. Wonyoung confirmed all 61 risk-of-bias assessments, asked for one synthesis fix and rejected five proposed re-assessments with reasons; most of Kirtan's eligibility decisions were made while the full-text screening job had stopped and were later set to the agent's and verifier's readings on his stated agreement (section 11.7).

### 11.4 Claim 1: evidence links and error finding

Simulated reviewer, no time limit, the same planted errors in both versions:

| Topic | Planted errors | Detected, report only | Detected, evidence-linked | Repaired, report only | Repaired, evidence-linked |
|---|---|---|---|---|---|
| selenium_rodents | 9 | 0.44 | 0.44 | 0.22 | 0.33 |
| biosimilar_retransition | 10 | 0.40 | 0.70 | 0.40 | 0.50 |
| emicizumab_pk | 15 | 0.33 | 0.53 | 0.13 | 0.33 |
| Pooled | 34 | 0.38 | 0.56 | 0.24 | 0.38 |

Pooled, detection rose by 0.18 (95% bootstrap CI 0.00 to 0.35; 9 errors found only with evidence links, 3 only without; sign test p = 0.15) and repair by 0.15 (CI 0.00 to 0.29; 6 against 1; p = 0.13). The gain is in eligibility errors (0.29 to 1.00) and risk-of-bias errors (0.17 to 0.50); extraction and synthesis errors did not improve.

People (emicizumab_pk sets A and B, crossed, 30 minutes per session): the two readers found 1 of 20 planted errors (an eligibility error, report-only version). Of their 8 flags, 1 was that planted error, 4 were real errors the agent itself had made in synthesis statements (judged against the papers), and 3 were false alarms. Both read the report-only version first, so the evidence-linked session was always the second reading of the same review; the human sessions are reported descriptively.

### 11.5 Claim 2: dependency-aware revision

| Topic | Cases | Downstream completion, local edit | Downstream completion, dependency-aware | New errors, local / dependency-aware | USD per revision, local / dependency-aware |
|---|---|---|---|---|---|
| selenium_rodents | 6 | 0.22 | 0.99 | 0 / 5 | 0.20 / 0.51 |
| biosimilar_retransition | 5 / 4 | 0.34 | 0.75 | 0 / 4 | 0.27 / 0.49 |
| emicizumab_pk | 5 | 0.16 | 0.99 | 0 / 3 | 0.24 / 0.97 |

Both conditions restored the corrected value in every case, and no unsupported feedback was accepted. Revising what a correction reaches carried it to 75 to 99% of the dependent outputs, at the price of new errors and two to four times the cost per revision.

### 11.6 Judge validation

| Topic | Known-answer controls | Second judge, agreement (kappa), n = 40 | Human audit (15 items, disagreements first) |
|---|---|---|---|
| selenium_rodents | 16/16 | 0.875 (0.825) | Wonyoung: 10/15 with judge 1, 11/15 with judge 2 |
| biosimilar_retransition | 14/14 | 0.900 (0.861) | Kirtan: 10/15 with each judge |
| emicizumab_pk | 22/22 | 0.900 (0.868) | not done (both members read it in the reading study) |

The audit sheets put the items where the two judges disagreed first, so agreement with a person there is lower than over all judgments.

### 11.7 Deviations to report

* Two members instead of five: two paired topics, one labeller per audit sheet, two readers on one topic.
* biosimilar_retransition, human in the loop: the older citation chasing added 231 papers from outside the benchmark set (two included; they have no gold label and are left out of precision); 37 eligibility decisions and 3 synthesis answers were set by the coordinator on the member's stated agreement, each with a note.
* selenium_rodents, human in the loop: the older citation chasing added 918 papers; all were removed before the review went on.
* The reading-study order was not crossed as planned (both readers read report-only first).
* The papers not obtained differ by a few records between the two conditions of selenium_rodents, none of them gold studies.

### 11.8 Cost

About $143 in all: reviews $3 to $11 agent-only and $18 to $28 with a person (the selenium figure includes $8 spent screening the papers the older citation chasing added), agent-only evaluations $18 to $26 (about half of it Claim 2), human-in-the-loop evaluations about $5, and scoring the people's sheets cents.

---

## 12. Cost control

What was done to save budget, and what it bought.

* **Caching.** Every LLM and HTTP call is cached on disk (`.cache/`). Re-running a stage, rendering reports or resuming an evaluation costs nothing.
* **Reasoning effort.** The biggest single saving. `reasoning_effort` mostly changes output (thinking) tokens. Keep `low` for routine stages; give the judge `low` or `medium`.
* **Model per stage and role.** `models.<stage>.writer` and `.verifier` (configs/README.md, or Settings in the web interface) give each stage its own models and efforts, so a stronger model can go where errors cost most (protocol, search, full-text screening, extraction, synthesis) while the high-volume title/abstract screening stays on a cheap one. The cost estimate prices each stage with its own model.
* **Sizing.** `pipeline.max_records` caps screening; `eval.*` sets the number of error sets, repeats and cases; `eval.budget_usd` caps one evaluation run (25 in the v4 run files; `sragent eval --budget X` sets it for one run). A v4 agent-only evaluation (`--suite all`) costs $18–26, about half of it Claim 2.
* **Budget guard.** `budget` (`total_usd` and a limit per stage) is cumulative per run directory and stops the run cleanly; finished work is saved, and the job continues where it stopped once the limit is raised.
* **Cost before every job.** A stage's Run, Verify, Audit and the update engine show their estimate first, priced with each stage's own model and sized from this review's own calls (input and output of three calls of a kind; taking a new study into an existing synthesis is its own row, sized from the extraction table and the statements), with a model's long-context price for a prompt over its threshold. "No model calls are expected" when nothing is left to do.
* **Batches.** `pipeline.batch_stages` sends a stage's per-record calls as batches at half price (anthropic, openai and gemini providers); the budget limits what one batch may hold.
* **Smaller prompts.** Taking a new study into a pooled synthesis sends only the studies with rows in the same outcome groups (`synthesis.related_studies`), not every included study's extraction table.
* **Fair per-task costs.** Change sets report `cost_usd_uncached` (what the calls would cost without the cache), so cached calls do not make a condition look free.
* On OSC everything is free, so set `budget.total_usd` high (stages `unlimited`), `max_records: null` and larger `eval` sizes.

---

## 13. Limitations and next steps

* Full text. Studies can only be included after a full-text review, and many papers are not open-licensed. Supply the requested PDFs (Full texts tab); open-access links that the server could not download are shown there.
* Machine-read figure values (Azure / page images, and the figure reading of rows items) are approximate and labelled so; 24 of 24 checked by eye on the aspirin review matched the plot, but digitising curves precisely needs a dedicated tool. Figure reading does not run by itself after extraction yet (Data extraction → Read figures), and studies without a PDF of their own are skipped.
* Batches on the openai and gemini providers are tested offline only. Their single calls run live in the v4 runs (the verifier and the judges).
* The evidence locator (`pipeline.evidence_locator`) and the feedback agent (`feedback.agent`) stay off: on the benchmark neither improved the result.
* The report for readers is written by hand in `report_plan.yaml` (numbers are computed tokens); a planning stage in which the agent proposes the plan with the team is designed but not built (docs/roadmap.md).
* Citation chasing: OpenAlex's free shared budget is often exhausted; add `openalex_api_key`. The NCBI fallback only covers references and citations deposited in PMC.
* Overgeneralisation detection needs a dedicated scope check.
* RoB domains here are PK-study quality items; use RoB 2 or ROBINS-I for intervention reviews.
* Feedback on the protocol itself is handled by editing `protocol.yaml` and `sragent rescreen`, not by the feedback command. An edited `protocol.yaml` is a person's judgment: it is recorded in `provenance.jsonl` (with the criteria added, removed and changed) and refused in the agent-only condition. `rescreen` re-derives the decisions at once (free); records already screened are then re-assessed on the added or changed criteria only, by the next run or "Update now" (the Needs-you item shows the plan and its cost). The Protocol page does the same without a file edit (Edit criteria, or ask the agent in plain words).
* Claim 1 uses an LLM reviewer; the exported materials allow a small human session to check that the effect transfers to people.
* Sample sizes at development settings are modest (9 to 15 planted errors and 4 to 6 revision cases per topic and condition). Scale up before drawing firm conclusions.
* Research prototype; not for clinical use.

---

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `No API key for provider` | check the `api_env` path in the run file (`llm_defaults.api_env`, relative to the run file), or set `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` |
| `settings that define this review were changed after it started` | set the listed settings back, make a new run file for the new design, or `sragent accept-config --config C --reason "..."` (or Accept in the web interface) |
| `account/key problem, not retrying` (insufficient_quota) | add credit or switch the role to a model of another provider (a name from `configs/models.yaml`) |
| `Budget ... exhausted` or `stage limit reached` | raise `budget.total_usd` or that stage's limit (Settings → Budget, or **Raise and resume** on the stopped job); finished work is saved and the run continues |
| `Waiting for an available endpoint` | check the servers with `sragent local-endpoints --config C --probe`; register the running ones with `--nodes` or `--urls` |
| `Multiple served models` | set `model:` for that endpoint (or `--model` in `local-endpoints`) to the served model ID |
| Invalid JSON from the local model | keep `json_mode: true`; keep thinking off; a repair retry is automatic |
| Europe PMC `500` for some PMCIDs | normal for non-OA articles; the abstract is used instead |
| OpenAlex `Rate limit exceeded` | not needed; the SYNERGY loader uses PubMed and Crossref |
| Want to start a review over | `sragent run --fresh` or a new `--run-dir` (the cache keeps it cheap) |
