"""Stage 7A-v3 baseline on the frozen 20 tasks with a four-task release gate."""
from collections import Counter
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import re
from unittest.mock import patch

import stage7av2_baseline as v2
from stage6b_queue import rate, read, require, sha

ROOT = v2.paired.PAPER / "stage7a_v3_protocol_v2_sft"
CODE = ROOT / "code"
SCRIPT = "scripts/stage7av3_baseline.py"
SELF = Path(__file__).resolve()
BASE = "578180d680e0a09b2f3512ab331a3a07ed7de47b"
V2_CODE = "d33a5c1844f03add94839072100e7d0e07395560"
HISTORICAL_SHA = "a558d04daa2d86a9ad4e7ea66bde0fe42b4a7cebaed995a83d64d1ec4788eef9"
TEMPLATE_SHA = "a486422b4e82bc24ebf8be37f6e13476e3cdf0627734ef25268495c9927f0dda"

v2_configuration = v2.configuration
v2_gate_report = v2.gate_report


def initialize(worker, head):
    q, gui, base, _ = v2.INITIALIZE(worker, head)
    reg = read(ROOT / "regression.json")
    require(reg["base"] == BASE and all(
        sum(v for k, v in reg["checks"][version].items() if k.endswith("_passed")) > 940
        for version in ("3.10.22", "3.11.15")), "Expected complete 7A-v3 regressions")
    api = importlib.import_module("stateguard.probes.stage7av3_protocol")
    require(Path(api.__file__).resolve() == CODE / "stateguard/probes/stage7av3_protocol.py",
            "Wrong student protocol")
    return q, gui, base, api


def configuration(q, gui, api, head, group):
    cfg, tasks = v2_configuration(q, gui, api, head, group)
    require(cfg["audit_sha256"] == HISTORICAL_SHA and cfg["capability_sha256"] == TEMPLATE_SHA,
            "Previously sealed action audit or template receipt differs")
    cfg.update(stage="7A-v3", inherited_code=V2_CODE,
               diagnosis_sha256=sha(ROOT / "rejection_diagnosis.json"))
    cfg["modules_sha256"]["stage7av2_baseline.py"] = sha(CODE / "scripts/stage7av2_baseline.py")
    return cfg, tasks


def gate_outcome(total, landed, full):
    n, valid, returned, length = (total[k] for k in ("started", "schema_valid", "returned", "length"))
    proposals, rejected = total["tool_proposal_decisions"], total["tool_semantic_rejected"]
    require(0 <= valid <= returned <= n and 0 <= length <= returned and 0 <= rejected <= proposals <= returned
            and 0 <= full <= 4 and total["unclassified_returns"] == 0, "Inconsistent four-task counts")
    checks = dict(schema=bool(n) and 100 * valid >= 80 * n,
                  length=bool(returned) and 100 * length <= 5 * returned,
                  tool_semantics=bool(proposals) and 100 * rejected <= 20 * proposals,
                  cli_or_office_landed=landed["cli_run"] + landed["office_tool"] > 0,
                  native_score=full >= 2)
    return dict(passed=all(checks.values()), checks=checks, full=full)


def first_rejection(started, wire, policies, receipts):
    """Pair the first classified rejection with the immediately following environment decision."""
    decisions = [row["decision_id"] for row in started]
    require(len(set(decisions)) == len(decisions), "Duplicate decision ID")
    returns = [row for row in wire if row["event"] == "returned"]
    require(len(returns) == len(policies) == len(receipts), "Incomplete decision and feedback evidence")
    by_id = {}
    for policy, feedback, response in zip(policies, receipts, returns):
        call = policy["policy_call"]
        require(call == feedback["policy_call"] and policy["valid_schema"] is feedback["valid_schema"]
                and response["snapshot_id"] == policy["snapshot_id"], "Feedback and policy receipts disagree")
        digest = feedback["action_sha256"]
        require(digest is None or re.fullmatch(r"[a-f0-9]{64}", digest) is not None, "Invalid action digest")
        by_id[response["decision_id"]] = feedback
    require([key for key in decisions if key in by_id] == [row["decision_id"] for row in returns],
            "Responses are not in actual decision order")
    for i, key in enumerate(decisions):
        if key not in by_id or by_id[key]["valid_schema"]:
            continue
        first = by_id[key]
        row = dict(status="terminal_rejection", first_decision=i + 1, first_policy_call=first["policy_call"],
                   first_reason=first["reason_code"], next_valid=None, action_changed=None)
        if i + 1 == len(decisions):
            return row
        following = by_id.get(decisions[i + 1])
        if following is None:
            return dict(row, status="next_unobserved")
        require(following["feedback_for_policy_call"] == first["policy_call"], "Next prompt lacks rejection feedback")
        before, after = first["action_sha256"], following["action_sha256"]
        changed = before != after if before is not None and after is not None else None
        return dict(row, status="next_classified", next_valid=following["valid_schema"], action_changed=changed,
                    next_reason=following["reason_code"], next_policy_call=following["policy_call"])
    return dict(status="no_rejection", next_valid=None, action_changed=None)


def correction_summary(rows):
    statuses = Counter(row["status"] for row in rows)
    seen = [row for row in rows if row["status"] == "next_classified"]
    comparable = [row for row in seen if row["action_changed"] is not None]
    valid = sum(row["next_valid"] for row in seen)
    return dict(tasks=len(rows), first_rejections=len(rows) - statuses["no_rejection"],
                no_rejection=statuses["no_rejection"], no_next_decision=statuses["terminal_rejection"],
                next_unobserved=statuses["next_unobserved"], classified_next=len(seen),
                unknown_rewrite=len(seen) - len(comparable), next_valid=rate(valid, len(seen)),
                next_valid_per_started=rate(valid, len(seen) + statuses["next_unobserved"]),
                changed=rate(sum(row["action_changed"] for row in comparable), len(comparable)),
                changed_and_valid=rate(sum(row["action_changed"] and row["next_valid"] for row in comparable), len(comparable)))


def gate_report(q, root, cfg, history):
    result = v2_gate_report(q, root, cfg, history)
    result["thresholds"].update(schema_min=.80, tool_rejection_max=.20)
    for task, item in result["per_task"].items():
        attempt = history[task][-1]
        episode = root / attempt["episode_dir"]
        directory = root / attempt["attempt_dir"]
        item["first_rejection"] = first_rejection(q.rows(episode / "decisions_started.jsonl"),
            q.rows(directory / "student_http.jsonl"), q.rows(directory / "probe_policy.jsonl"),
            q.rows(directory / "stage7av3_feedback.jsonl"))
    result["correction"] = correction_summary([v["first_rejection"] for v in result["per_task"].values()])
    return result


@contextmanager
def installation():
    require(os.environ.get("R7AV3_ROOT") == str(ROOT) and SELF == CODE / SCRIPT,
            "Unregistered 7A-v3 deployment")
    with patch.dict(os.environ, {"PROBE6C_ROOT": str(ROOT)}), patch.multiple(
            v2, ROOT=ROOT, CODE=CODE, SELF=SELF, configuration=configuration, gate_report=gate_report,
            gate_outcome=gate_outcome), patch.multiple(
            v2.structured, BASE=BASE, ROOT=ROOT, CODE=CODE, SELF=SELF, SCRIPT=SCRIPT, GROUPS=v2.GROUPS,
            MAN=CODE / "manifests/osworld_v1/test_manifest.json", initialize=initialize,
            configuration=configuration, check_wire=v2.check_wire, run_group=v2.run_group, counts=v2.metrics.counts):
        yield


def main():
    with installation():
        return v2.structured.main()


if __name__ == "__main__":
    raise SystemExit(main())
