# Evaluation results log

One row per **complete** evaluation run (agent-only: `sragent eval --suite all`; human-in-the-loop: `--suite e2e,screening,review`) at a fixed commit, appended with

    sragent eval-summary --config <run file> --run <run id> --note "..." --append docs/RESULTS.md

Rows are comparable only when the same columns mean the same thing, so every row is produced by that command from the
run's `results.json` and manifest, never typed by hand. Development runs (partial suites, code changing between runs)
are not recorded here: their reports stay in `runs/<run>/eval/runs/<id>/EVAL_REPORT.md`. Rows that become paper
results are copied into GUIDE section 11 with their discussion.

Columns: `e2e recall/precision` (end-to-end, the agent's own search and citation chasing), `included` (studies the
agent included), `extraction supported` (values the judge found supported by their cited sentences), `evidence located`
(values whose cited sentences resolve), `synthesis supported` and `overgeneralisation` (judge, stage-wise synthesis),
`claim1 report->evidence` (planted-error detection, report-only -> evidence-linked), `claim2 downstream local->dep`
(downstream completion, local edit -> dependency-aware, new errors in brackets), `judge kappa (controls)` (inter-judge
kappa and known-answer accuracy), `cost USD` (the evaluation run alone).

| date | run | code | run file | models | suites | e2e recall/precision | included | extraction supported | evidence located | synthesis supported | overgeneralisation | claim1 report->evidence | claim2 downstream local->dep (new errors) | judge kappa (controls) | cost USD | status | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-09 | 20261209-210156_all_v4 | 318996b-dirty | configs/benchmark/selenium_rodents/v4_agentonly.yaml | default gpt-6.1-sol medium; protocol.writer/search.writer/extract.writer/synthesis.writer/feedback.writer sonnet-5-5 high; screen.writer/eligibility.writer/snowball.writer/rob.writer sonnet-5-5 medium; judge gem-4-neon medium; reviewer gem-3.8-flash low | claim1, claim2, end_to_end, judge_validation, review_outputs, stagewise_extraction_rob, stagewise_screening, stagewise_synthesis | 0.92 / 0.16 | 73 | 0.46 | 1.00 | 0.89 | 0.00 | 0.44 -> 0.44 | 0.22 -> 0.99 (5) | 0.82 (1.00) | 18.39 | complete | v4 agent-only |
| 2026-12-10 | 20261210-123417_all_v4 | 9c5b5b0-dirty | configs/benchmark/biosimilar_retransition/v4_agentonly.yaml | default gpt-6.1-sol medium; protocol.writer/search.writer/extract.writer/synthesis.writer/feedback.writer sonnet-5-5 high; screen.writer/eligibility.writer/snowball.writer/rob.writer sonnet-5-5 medium; judge gem-4-neon medium; reviewer gem-3.8-flash low | claim1, claim2, end_to_end, judge_validation, review_outputs, stagewise_extraction_rob, stagewise_screening, stagewise_synthesis | 0.91 / 0.67 | 45 | 0.62 | 1.00 | 0.70 | 0.00 | 0.40 -> 0.70 | 0.28 -> 0.67 (4) | 0.86 (1.00) | 25.54 | complete | v4 agent-only; eval resumed after a provider credit stop and a budget stop (cap raised to 30) |
| 2026-12-10 | 20261210-132748_all_v4 | 9c5b5b0-dirty | configs/benchmark/emicizumab_pk/v4_agentonly.yaml | default gpt-6.1-sol medium; protocol.writer/search.writer/extract.writer/synthesis.writer/feedback.writer sonnet-5-5 high; screen.writer/eligibility.writer/snowball.writer/rob.writer sonnet-5-5 medium; judge gem-4-neon medium; reviewer gem-3.8-flash low | claim1, claim2, end_to_end, judge_validation, review_outputs, stagewise_extraction_rob, stagewise_screening, stagewise_synthesis | 0.93 / 0.82 | 17 | 0.53 | 1.00 | 1.00 | 0.00 | 0.33 -> 0.53 | 0.20 -> 0.98 (3) | 0.87 (1.00) | 20.16 | complete | v4 agent-only; eval resumed after provider credit stops |
| 2026-12-10 | 20261210-122158_e2e+screening+review_v4 | 9c5b5b0-dirty | configs/benchmark/biosimilar_retransition/v4_humanloop.yaml | default gpt-6.1-sol medium; protocol.writer/search.writer/extract.writer/synthesis.writer/feedback.writer sonnet-5-5 high; screen.writer/eligibility.writer/snowball.writer/rob.writer sonnet-5-5 medium; judge gem-4-neon medium; reviewer gem-3.8-flash low | end_to_end, review_outputs, stagewise_screening | 0.88 / 0.67 | 45 | – | – | – | – | – | – | – | 4.52 | complete | v4 human in the loop; citation chasing added 231 records (older code; 2 included, unlabelled); 37 eligibility and 3 synthesis answers relayed by the coordinator on the member's stated agreement |
