"""Four-task release gate and frozen twenty-task baseline for stage 7A-v4."""
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
from unittest.mock import patch

import stage7av3_baseline as v3
from stage6b_queue import rate, read, require, sha
from stage7av3_baseline import v2

ROOT = v2.paired.PAPER / "stage7a_v4_protocol_v2_sft"
CODE = ROOT / "code"
SELF = Path(__file__).resolve()
SCRIPT = "scripts/stage7av4_baseline.py"
BASE = "3cb097dbc2075b258aac54caa33ec3eddf8b1d9b"
PRIOR_RUN = "0e148362898df66a13b16c77c93ff6a2c29d8803"


def initialize(worker, head):
    q, gui, base, _ = v2.INITIALIZE(worker, head)
    reg = read(ROOT / "regression.json")
    require(reg["base"] == BASE and all(
        sum(n for key, n in reg["checks"][ver].items() if key.endswith("_passed")) > 982
        for ver in ("3.10.22", "3.11.15")), "Expected both full v4 regression receipts")
    api = importlib.import_module("stateguard.probes.stage7av4_protocol")
    require(Path(api.__file__).resolve() == CODE / "stateguard/probes/stage7av4_protocol.py",
            "Student did not load the v4 protocol")
    return q, gui, base, api


def configuration(q, gui, api, head, group):
    cfg, tasks = v3.v2_configuration(q, gui, api, head, group)
    require(cfg["audit_sha256"] == v3.HISTORICAL_SHA and cfg["capability_sha256"] == v3.TEMPLATE_SHA,
            "Frozen action audit or template receipt changed")
    cfg.update(stage="7A-v4", inherited_code=PRIOR_RUN,
               diagnosis_sha256=sha(ROOT / "rejection_diagnosis.json"))
    for filename in ("stage7av2_baseline.py", "stage7av3_baseline.py"):
        cfg["modules_sha256"][filename] = sha(CODE / "scripts" / filename)
    return cfg, tasks


def escalation_counts(receipts):
    shown = changed = comparable = valid = 0
    previous = None
    for row in receipts:
        repeat = previous["rejected_streak"] if previous else 0
        expected = previous["policy_call"] if repeat >= 2 else None
        require(row["escalation_for_policy_call"] == expected and
                row["escalation_repeats"] == (repeat if repeat >= 2 else 0),
                "Escalation receipt does not match the immediately preceding rejection streak")
        if expected is not None:
            shown += 1
            valid += row["valid_schema"]
            if previous["action_sha256"] and row["action_sha256"]:
                comparable += 1
                changed += previous["action_sha256"] != row["action_sha256"]
        previous = row
    return dict(shown=shown, next_valid=rate(valid, shown), action_changed=rate(changed, comparable))


def gate_report(q, root, cfg, history):
    report = v3.gate_report(q, root, cfg, history)
    for task, item in report["per_task"].items():
        directory = root / history[task][-1]["attempt_dir"]
        item["escalation"] = escalation_counts(q.rows(directory / "stage7av3_feedback.jsonl"))
    return report


@contextmanager
def installation():
    require(os.environ.get("R7AV4_ROOT") == str(ROOT) and SELF == CODE / SCRIPT,
            "Unregistered v4 baseline")
    with patch.dict(os.environ, {"PROBE6C_ROOT": str(ROOT)}), patch.multiple(
            v2, ROOT=ROOT, CODE=CODE, SELF=SELF, configuration=configuration,
            gate_report=gate_report, gate_outcome=v3.gate_outcome), patch.multiple(
            v2.structured, BASE=BASE, ROOT=ROOT, CODE=CODE, SELF=SELF, SCRIPT=SCRIPT, GROUPS=v2.GROUPS,
            MAN=CODE / "manifests/osworld_v1/test_manifest.json", initialize=initialize,
            configuration=configuration, check_wire=v2.check_wire, run_group=v2.run_group,
            counts=v2.metrics.counts):
        yield


def main():
    with installation():
        return v2.structured.main()


if __name__ == "__main__":
    raise SystemExit(main())
