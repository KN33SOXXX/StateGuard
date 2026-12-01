# StructAgent unified TaskState snapshot

## Scope and provenance

This branch publishes the state-unified version used by the frozen run
`base26_taskstate60_20261116_01`. Its original fusion base was
`cd3ab06a48ebef91d8158200eace15778f9ddec5`, the full 26/60 system, not the later
lean variant. The November 15 typed-verification and navigation-routing changes
are included, followed by the November 16 state-ownership consolidation.

The publication starts from StateGuard commit
`d137e70c7836960a2d4467c6fbc72ac5500dd2ae` and preserves its StructAgent overlay
layout. Use `scripts/setup_structagent_fusion.py` to assemble the pinned upstream
and overlay; the repository root remains the StateGuard project.

The [frozen source manifest](../integrations/structagent/taskstate_source_manifest.json)
contains the original 308 Python-file SHA-256 values. The archived source was
checked against every value before importing 17 changed or added files:
11 runtime modules and 6 test/helper/fixture files. These imported files are
byte-identical to the frozen source. The StateGuard package itself is unchanged
and matches the frozen vendored package.

The assembled Python source differs from the original manifest only in the
following existing publication exclusions or launcher portability changes:

- `scripts/run_fusion_canary.py`, `scripts/run_fusion_local60.py`, and
  `scripts/run_structagent.py` retain the portable versions already published
  on StateGuard main, rather than restoring machine-specific historical paths.
- `scripts/package_main60.py`, `scripts/select_osworld_subset.py`,
  `scripts/smoke_osworld_environment.py`, and `scripts/summarize_pilot.py` remain
  outside the overlay, as on main.
- `tests/test_state5_harness.py` is not imported: it tests the separately archived
  five-task experiment harness, not the Agent runtime. That private deployment
  harness is not distributed by this branch.

All Agent modules, evaluator modules, and the StateGuard runtime match the
frozen snapshot. This is not a claim that all 308 files are distributed unchanged.
No model weights, VM images, secrets, raw trajectories, later stagnation policy,
adapter integration, DAgger code, or experiment restart is part of this release.

## Shared state

`mm_agents/structagent/task_state.py` owns the shared task/verification state:

- `ledger`: required outcomes, execution receipts, whole-task verification and
  unresolved counterexamples; `agent.ledger` is a property alias, not a copy.
- `budget`: per-scope audit attempts and shared progressive model-call limits.
- `debt`: the existing StateGuard verification-debt tracker.
- `attempt`: the evidence contract, static/history/probe stage, evidence,
  fingerprints, results, and event receipts for the current audit.
- `evidence_results` and `boundary_checks`: evidence reuse and same-step
  deduplication.

The planner, boundary verifier, recovery dispatcher and progressive verifier
update the same object. A task reset creates a fresh TaskState. Navigation and
recovery receipts do not directly consume progressive acceptance budget; a
later DONE audit in the same step is still a separate, chargeable operation.
Local success cannot silently clear a whole-task counterexample.

The original three attempts per scope and twelve progressive calls per task
remain. This does not add a global HTTP-attempt cap, change native evaluation,
or add a new coordination model. Low-level action history and actor/recovery
controllers retain their existing ownership.

## Validation

The frozen test suite covers typed results, ledger aliasing, reset, debt,
budget limits, evidence reuse, routing and whole-task counterexamples. Its
18 controlled parity cases compare the state-ownership migration against a
fixture that already includes the November 15 fixes, not against pristine
`cd3ab06`. Mock parity therefore does not prove unchanged GUI behavior or cost.

Materialize the source and run the tests using the commands in the
[integration guide](../integrations/structagent/README.md). These checks do not
require loading model weights, starting a VM, or rerunning benchmark tasks.

Publication validation on December 1, 2026: the actual setup script successfully
cloned the pinned upstream and assembled this overlay; all 98 lightweight
unittest cases passed, including the 18 controlled parity scenarios. No GUI
episode or model inference was run for publication.

## Historical full-60 result

These are archived results, not a new evaluation of this publication:

| Native outcome | Original fusion | Unified TaskState |
|---|---:|---:|
| Full score | 26 | 28 |
| Partial score | 1 | 0 |
| Actual zero score | 7 | 17 |
| Unscored termination | 26 | 15 |

Task-ID pairing found seven new full scores and five regressions from full to
zero, for a net gain of two. Unscored tasks remain unknown, not zero. The new
run's unscored terminations comprise 13 verification-budget exits and two
episode exceptions.

Total episode duration was 58.20 hours. Among the 21 tasks with normal full
scores in both runs, duration increased by 18.57%. The run recorded 10,084 HTTP
attempts and a known token lower bound of 83,925,137; 21 timeouts had no usage,
so total tokens are unknown. The two preflight smoke calls (208 tokens) were
separate. These single historical runs do not prove causality or generalization,
and the snapshot must not be presented as an established cost improvement.

Known limitations remain: target-ID mismatch may skip verification, navigation
may be classified as an outcome, Writer evidence may be misread, and Impress
recovery may repeat without progress. Seven tasks accepted by the whole-task
verifier still received native zero scores. This branch preserves that version
instead of silently incorporating later proposed fixes.
