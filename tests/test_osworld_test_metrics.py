"""Offline regression tests for native receipt interpretation and the 3A queue."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import official_ab_queue as queue
import osworld_test_metrics as m
from stateguard.dagger import stagnation

CHECKOUT = Path(stagnation.__file__).resolve().parents[2]
HEAD = "a" * 40
CLICK = {"op": "click", "x": 20, "y": 10}
SCROLL = {"op": "scroll", "clicks": -1}
WAIT = {"op": "wait", "seconds": 1}


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def probe(one, two, branch):
    return dict(
        run_commit=HEAD,
        status="decided",
        limit_ms=1500,
        config1={"steady": {"count": 10, "mean_ms": one}},
        config2={"steady": {"count": 18, "mean_ms": two}},
        branch=branch,
        run_queues_allowed=(branch != 3),
        concurrency={1: 2, 2: 1, 3: None}[branch],
        threads={1: 16, 2: "default", 3: None}[branch],
    )


def make_attempt(root, row, group, number, batch, digest, score):
    """Emit the smallest native journals that exercise controller delivery, cost and stratification."""
    tid = row["id"]
    ident = tid + "-" + str(number)
    directory = root / "attempts" / tid / ident
    ep = directory / "episode"
    obs = directory / "observations"
    obs.mkdir(parents=True)
    container = hashlib.sha256(ident.encode()).hexdigest()
    for evt, stamp in (("create_requested", 0), ("created", 1), ("start", 2), ("removed", 62)):
        append(
            directory / "vm_lifecycle.jsonl",
            {
                "container_id": container if evt != "create_requested" else None,
                "event": evt,
                "unix": stamp,
                "attempt_id": ident,
            },
        )
    state = "scored" if score is not None else "env_unrecoverable" if number == 3 else "unscored"
    a = dict(
        task_id=tid,
        domain=row["domain"],
        attempt_id=ident,
        attempt_number=number,
        logical_batch=batch,
        run_commit=HEAD,
        test_manifest_sha256=digest,
        started_unix=0,
        ended_unix=62,
        status=state,
        native_score=score,
        native_status="finished",
        teacher_enabled=False,
        teacher_http_calls=0,
        http_8112=0,
        http_8110=2,
        attempt_dir=str(directory.relative_to(root)),
        episode_dir=str(ep.relative_to(root)),
        observations_dir=str(obs.relative_to(root)),
        replay_events=str((directory / "replay_events.jsonl").relative_to(root)),
    )
    for call in (1, 2):
        ident_http = dict(endpoint=8110, call=call, request_id=f"r{call}")
        append(directory / "student_http.jsonl", dict(ident_http, event="dispatch"))
        append(
            directory / "student_http.jsonl",
            dict(ident_http, event="returned", prompt_tokens=17, completion_tokens=4),
        )
    hashes = []
    for i in range(6):
        raw = bytes([i])
        h = hashlib.sha256(raw).hexdigest()
        hashes.append(h)
        frame = obs / f"observation_{i}.json"
        frame.with_suffix(".png").write_bytes(raw)
        m.save(
            frame,
            {"sequence": i, "image_sha256": h, "valid": True, "controls": f"paragraph\tLine {i}\tshowing"},
        )
    signal_alert = dict(
        trigger_source="model", source_window_id="w2", recent_attempts=[{"step": 1}, {"step": 2}]
    )
    alert = signal_alert if group == "B" else None
    for ix, ops in enumerate(((CLICK, CLICK), (SCROLL, SCROLL, WAIT))):
        key = "ep:" + str(ix)
        student_input = {"progress_alert": alert if ix else None}
        response = {"valid_schema": True, "decision": {"mode": "ACT", "actions": list(ops)}}
        append(ep / "decisions_started.jsonl", dict(decision_id=key, student_input=student_input))
        append(ep / "student_calls.jsonl", dict(decision_id=key, response=response))
        if student_input["progress_alert"]:
            append(
                ep / "interventions.jsonl",
                dict(decision_id=key, event="consumed_by_normal_call", alert=alert),
            )
        transitions = []
        signals = []
        for j, op in enumerate(ops, 1):
            event = ix * 2 + j
            tr = dict(
                event=event,
                executed_by="student",
                executed_action={"actions": [op]},
                receipt={"executed": True},
                before_ref=hashes[event - 1],
                after_ref=hashes[event],
                observation_sequence=event,
            )
            sig = dict(
                kind="update",
                decision_id=key,
                scope={"node_id": "task_root"},
                action=op,
                event=event,
                window_id=f"w{event}",
                elapsed_seconds=1.5,
                model_score_seconds=1.4 if group == "B" else 0,
                status="scored" if group == "B" else "disabled",
                p_stagnant=0.8 if group == "B" else None,
                next_alert=alert if event == 2 else None,
                trigger_source="model" if event == 2 and alert else None,
                progress=dict(
                    evidence_refs=[hashes[event]],
                    target="task_root",
                    reasonable_wait=op == WAIT,
                    status="progress_observed" if op == SCROLL else "progress_unknown",
                ),
            )
            append(ep / "transitions.jsonl", tr)
            append(directory / "replay_events.jsonl", dict(sig, record_index=event - 1))
            signals.append(sig)
            transitions.append(tr)
        append(
            ep / "decisions.jsonl",
            dict(
                decision_id=key,
                student_input=student_input,
                student_proposal=response,
                execution=transitions,
                post_action_signal=signals,
                teacher_query={"queried": False},
                teacher_target=None,
            ),
        )
    m.save(directory / "attempt.json", a)
    return a


class MeasurementTests(unittest.TestCase):
    def test_reused_branch_one_binds_raw_receipt_and_frozen_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(checkout), "-c", "user.name=Test", "-c",
                     "user.email=test@example.test", *args],
                    text=True,
                ).strip()

            git("init", "-q")
            detector = checkout / "stateguard/dagger/frozen_detector.py"
            detector.parent.mkdir(parents=True)
            detector.write_text("original")
            git("add", ".")
            git("commit", "-qm", "original probe code")
            source = git("rev-parse", "HEAD")
            git("commit", "--allow-empty", "-qm", "repair")
            repaired = git("rev-parse", "HEAD")
            path = checkout / "receipt.json"
            decision = dict(probe(760, 1120, 1), run_commit=source)
            m.save(path, decision)
            digest = m.sha(path)
            with patch.object(queue, "BRANCH1_PROBE_COMMIT", source), patch.object(queue, "BRANCH1_PROBE_SHA256", digest):
                self.assertEqual(queue.probe_receipt(path, checkout, repaired), (decision, digest))
                detector.write_text("changed")
                git("commit", "-qam", "changed detector")
                with self.assertRaises(subprocess.CalledProcessError):
                    queue.probe_receipt(path, checkout, git("rev-parse", "HEAD"))
                path.write_bytes(path.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "frozen Branch 1"):
                    queue.probe_receipt(path, checkout, repaired)

    def test_frame_failure_requires_an_unscored_terminal_cause(self):
        message = "ValueError: Native image contract changed: initial_reset"
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp)
            attempt = dict(native_score=None, error=message)
            self.assertTrue(m.terminal_frame_failure(attempt, episode))
            self.assertFalse(m.terminal_frame_failure(dict(attempt, native_score=0), episode))
            m.save(episode / "episode.json", dict(status="observation_failure"))
            append(episode / "observation_failures.jsonl", dict(error=message))
            self.assertTrue(m.terminal_frame_failure(attempt, episode))
            append(episode / "observation_failures.jsonl", dict(error="other terminal failure"))
            self.assertFalse(m.terminal_frame_failure(attempt, episode))
            m.save(episode / "episode.json", dict(status="student_abstain"))
            self.assertFalse(m.terminal_frame_failure(dict(native_score=None, error_key=message), episode))

    def test_cpu_decision_uses_exact_means_in_priority_order(self):
        self.assertEqual(queue.measured_profile(probe(900, 1500, 1), HEAD), (2, "16"))
        self.assertEqual(queue.measured_profile(probe(1500, 1500.0001, 2), HEAD), (1, "default"))
        for evidence in (
            probe(1500.0001, 1500.0001, 3),
            probe(1400, 1400, 2),
            dict(probe(500, 500, 1), status="incomplete_evidence"),
            probe(-1, 1, 1),
        ):
            with self.assertRaises(ValueError):
                queue.measured_profile(evidence, HEAD)

    def test_k3_window_allows_separate_switch_and_progress(self):
        pattern = {"w": dict(source="model", decision=0, event=1, recent_steps=[1])}

        def run(after):
            first = dict(decision=0, event=1, op=CLICK, progress=False)
            future = [
                dict(decision=1, event=i, op=op, progress=progress)
                for i, (op, progress) in enumerate(after, 2)
            ]
            return m.count_recovery([first, *future], pattern, {"w": 1}, stagnation.equivalent)[0]

        equivalent_click = dict(CLICK, x=22)
        self.assertEqual(run([(SCROLL, False), (equivalent_click, True)])["controller_recovered"], 1)
        self.assertEqual(run([(equivalent_click, True)])["controller_recovered"], 0)
        self.assertEqual(run([(SCROLL, False)] * 3 + [(CLICK, True)])["controller_recovered"], 0)
        self.assertEqual(run([])["controller_no_followup"], 1)
        burst = {"b": dict(source="burst_guard", decision=0, event=1, recent_steps=[1])}
        actions = [dict(decision=0, event=1, op=CLICK, progress=False)]
        c, _ = m.count_recovery(actions, {**burst, **pattern}, {"b": 1}, stagnation.equivalent)
        self.assertEqual((c["burst_guard_delivered"], c["controller_delivered"]), (1, 0))

    def test_native_control_evidence_excludes_clock_and_focus(self):
        _, native, _ = m.native_functions(CHECKOUT)
        before = {
            "valid": True,
            "image_sha256": "1",
            "controls": "text\t12:00\tenabled\nparagraph\tAlpha\tfocused",
        }
        after = dict(before, image_sha256="2", controls="text\t12:01\tenabled\nparagraph\tAlpha\t")
        sig = dict(
            progress=dict(
                target="root", evidence_refs=["2"], status="progress_unknown", reasonable_wait=False
            ),
            scope={"node_id": "root"},
        )
        self.assertEqual(m.state_evidence(SCROLL, before, after, sig, native), (False, False, False))
        after["controls"] = "paragraph\tBravo\t"
        self.assertEqual(m.state_evidence(SCROLL, before, after, sig, native), (True, False, True))
        earlier = {frozenset(m.semantic_rows(after, native))}
        self.assertFalse(m.state_evidence(SCROLL, before, after, sig, native, earlier)[0])
        sig["progress"].update(reasonable_wait=True)
        self.assertEqual(m.state_evidence(WAIT, before, after, sig, native), (False, True, False))

    def test_protected_steps_require_sustained_scroll_and_actual_controller_alert(self):
        previous = None
        total = Counter()
        up = dict(SCROLL, clicks=1)
        for event, (op, wait, valid, alert) in enumerate(
            [
                (SCROLL, False, True, True),
                (SCROLL, False, True, True),
                (up, False, True, True),
                (up, False, False, True),
                (up, False, True, True),
                (WAIT, True, False, True),
                (WAIT, True, False, False),
            ],
            1,
        ):
            previous, counts = m.protected_step(event, op, wait, valid, previous, alert)
            total.update(counts)
        self.assertEqual(m.metrics(total)["scroll_false_interrupt_rate"], m.rate(1, 1))
        self.assertEqual(m.metrics(total)["wait_false_interrupt_rate"], m.rate(1, 2))

    def test_cost_records_transport_uncertainty_and_real_vm_interval(self):
        d = {"endpoint": 8110, "call": 1, "event": "dispatch", "request_id": "x"}
        data = m.metrics(m.transport([d]))
        self.assertEqual((data["http_8110"]["missing_terminal"], data["http_8110"]["interrupted"]), (1, 0))
        self.assertEqual(data["http_8110"]["tokens_unknown_requests"], 1)
        h = "a" * 64
        vm = [
            dict(event=e, unix=t, container_id=h) for e, t in (("created", 1), ("start", 3), ("removed", 153))
        ]
        self.assertEqual(m.vm_seconds(vm), 150)
        with self.assertRaises(ValueError):
            m.vm_seconds(vm[:-1])

    def test_exact_canary_boundaries_and_blank_denominators(self):
        zero = dict(native_score=0, status="scored")
        outcomes = m.performance([zero] * 10)
        c = Counter(
            student_decisions=10,
            schema_valid=9,
            detector_action_windows=100,
            detector_scored_steps=95,
            model_steady_seconds=18,
            model_steady_steps=10,
            emit_rule=34,
            post_alert_calls=10,
            post_alert_schema_valid=9,
        )
        self.assertTrue(m.check_canary("A", c, outcomes, 10)["passed"])
        self.assertTrue(m.check_canary("B", c, outcomes, 10)["passed"])
        missing = dict(outcomes, unscored_including_unrecoverable=2)
        self.assertFalse(m.check_canary("B", c, missing, 10)["checks"]["unscored_at_most_one"])
        c["terminal_native_image_contract_failures"] = 1
        self.assertTrue(m.check_canary("A", c, outcomes, 10)["passed"])
        c["terminal_native_image_contract_failures"] = 2
        self.assertFalse(m.check_canary("A", c, outcomes, 10)["checks"]["no_systematic_native_image_contract_failures"])
        for change in (
            {"emit_rule": 35},
            {"model_steady_seconds": 18.00001},
            {"model_steady_steps": 0},
            {"emit_rule": 0},
            {"detector_scored_steps": 94},
            {"post_alert_calls": 0},
            {"8112_calls": 1},
        ):
            altered = c.copy()
            altered.update({k: v - altered[k] for k, v in change.items()})
            self.assertFalse(m.check_canary("B", altered, outcomes, 10)["passed"])
        c.update(burst_decisions=10, burst_truncated=10, budget_exhausted=10)
        self.assertFalse(m.check_canary("A", c, outcomes, 10)["passed"])

    def test_native_attempt_outcomes_and_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_attempt(root, {"id": "t", "domain": "gimp"}, "B", 1, 1, "f", 0.5)
            counts = m.attempt_counts(root, a, m.native_functions(CHECKOUT))
            report = m.metrics(counts)
            self.assertEqual(m.category(a), "partial")
            self.assertEqual(report["k3_recovery"], m.rate(1, 1))
            self.assertEqual(report["wait_false_interrupt_rate"], m.rate(0, 1))
            self.assertEqual(report["scroll_false_interrupt_rate"], m.rate(0, 1))
            self.assertEqual(report["model_ms_steady"]["denominator"], 4)
            self.assertEqual(report["repeat_rate"], m.rate(2, 5))
            self.assertEqual(report["vm_minutes"], 1)
            self.assertEqual(report["http_8110"]["prompt_tokens"], 34)
            ep = root / a["episode_dir"]
            # FINISH with native partial credit is a false DONE, even with nonzero score.
            response = {"valid_schema": True, "decision": {"mode": "FINISH", "actions": []}}
            info = {"progress_alert": None}
            append(ep / "decisions_started.jsonl", dict(decision_id="ep:2", student_input=info))
            append(ep / "student_calls.jsonl", dict(decision_id="ep:2", response=response))
            append(
                ep / "decisions.jsonl",
                dict(
                    decision_id="ep:2",
                    student_input=info,
                    student_proposal=response,
                    teacher_query={"queried": False},
                    teacher_target=None,
                    execution=[],
                    post_action_signal=[],
                ),
            )
            self.assertEqual(m.attempt_counts(root, a, m.native_functions(CHECKOUT))["false_done"], 1)


class QueueTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.paper = Path(scratch.name)
        self.base = self.paper / "official_test"
        self.manifest = CHECKOUT / "manifests/osworld_v1/test_manifest.json"
        self.digest = m.sha(self.manifest)
        self.tasks = m.read(self.manifest)["tasks"]
        self.ids = [task["id"] for task in self.tasks]
        self.by_id = {task["id"]: task for task in self.tasks}
        self.invocations = []
        m.save(self.paper / "stage3a_vm_latency_probe/vm_probe_report.json", probe(1280, 1460, 1))

    def simulate(self, cmd, *, check):
        self.assertTrue(check)
        op = cmd[3]
        self.assertEqual(cmd[4:6], ["--published-commit", HEAD])
        if op == "check":
            for group in ("A", "B"):
                d = self.base / ("group_" + group.lower())
                cfg = dict(
                    group=group,
                    run_commit=HEAD,
                    test_manifest_sha256=self.digest,
                    concurrency=2,
                    thread_profile="16",
                    calibration_sha256="c" * 64,
                    detector_mode=m.GROUPS[group],
                    threshold=0.65 if group == "B" else None,
                    detector_controller_version="post-action-policy-v3-active",
                    episode_limits={"decisions": 25},
                    service_sampling={"8110": {"seed": 0}, "8112": {"enabled": False}},
                    evaluation={"teacher_enabled": False},
                )
                m.save(d / "run_config.json", cfg)
                if not (d / "canonical_attempts.json").exists():
                    m.save(
                        d / "canonical_attempts.json",
                        dict(run_commit=HEAD, test_manifest_sha256=self.digest, attempts=[]),
                    )
            return
        self.assertEqual(op, "test-wave")
        group = cmd[cmd.index("--group") + 1]
        batch = int(cmd[cmd.index("--batch") + 1])
        ids = cmd[cmd.index("--task-id") + 1 :: 2]
        self.assertIn(len(ids), (1, 2))
        root = self.base / ("group_" + group.lower())
        if batch > 1:
            self.assertTrue(m.read(root / "canary.json")["passed"])
        if group == "B":
            self.assertEqual(m.read(self.base / "group_a/report.json")["task_count"], 80)
        self.invocations.append((group, batch, ids))
        index = m.read(root / "canonical_attempts.json")
        for tid in ids:
            past = [a for a in index["attempts"] if a["task_id"] == tid]
            number = len(past) + 1
            for old in past:
                old["canonical"] = False
            val = (1, 0.5, 0)[self.ids.index(tid) % 3]
            if group == "A" and ((tid == self.ids[0] and number == 1) or tid == self.ids[12]):
                val = None
            new = make_attempt(root, self.by_id[tid], group, number, batch, self.digest, val)
            if val is None:
                new.update(error_fingerprint=f"distinct-error-{number}")
                m.save(root / new["attempt_dir"] / "attempt.json", new)
            index["attempts"].append(dict(new, canonical=True))
        m.save(root / "canonical_attempts.json", index)
        append(
            root / "waves.jsonl",
            dict(
                group=group,
                batch=batch,
                task_ids=ids,
                run_commit=HEAD,
                concurrency=2,
                thread_profile="16",
                after={"host": {"additional_containers": 0}, "resources": {"root_available_bytes": 1e10}},
            ),
        )

    def test_two_complete_groups_retry_exhaustion_report_and_pairing(self):
        with patch.object(queue.subprocess, "run", side_effect=self.simulate):
            queue.run_queues(self.paper, CHECKOUT, HEAD)
            waves = len(self.invocations)
            queue.run_queues(self.paper, CHECKOUT, HEAD)
        self.assertEqual(waves, len(self.invocations), "Resume must generate no extra attempts")
        self.assertEqual([g for g, b, ids in self.invocations], sorted(g for g, b, ids in self.invocations))
        a, b = [m.read(self.base / f"group_{g}/report.json") for g in ("a", "b")]
        self.assertEqual((a["attempt_count"], b["attempt_count"]), (83, 80))
        self.assertEqual(a["outcomes"]["env_unrecoverable"], 1)
        self.assertEqual(a["outcomes"]["scored"], 79)
        self.assertEqual(a["all_attempt_metrics"]["vm_minutes"], 83)
        self.assertEqual(a["canonical_behavior"]["vm_minutes"], 80)
        self.assertEqual(a["breakdown"]["seen"]["Seen"]["tasks"], 72)
        self.assertEqual(len(a["breakdown"]["domain"]), 10)
        self.assertEqual(len(a["breakdown"]["macro_category"]), 5)
        self.assertEqual(b["canonical_behavior"]["k3_recovery"], m.rate(80, 80))
        self.assertEqual(len(list((self.base / "group_b/checkpoints").glob("*.json"))), 8)
        self.assertTrue((self.base / "b_vs_a_80tasks_summary.md").is_file())
        with self.assertRaises(ValueError):
            m.comparison(a, dict(b, thread_profile="default"))

    def test_first_ten_failure_stops_before_retry_or_eleventh_task(self):
        actual = m.check_canary

        def reject(*args):
            result = actual(*args)
            result["passed"] = False
            return result

        with (
            patch.object(queue.subprocess, "run", side_effect=self.simulate),
            patch.object(m, "check_canary", side_effect=reject),
        ):
            with self.assertRaisesRegex(ValueError, "first-ten canary"):
                queue.run_queues(self.paper, CHECKOUT, HEAD)
        self.assertEqual([tid for g, b, ids in self.invocations for tid in ids], self.ids[:10])
        self.assertFalse((self.base / "group_b/report.json").exists())

    def test_stop_branch_runs_no_native_preflight_or_test(self):
        m.save(self.paper / "stage3a_vm_latency_probe/vm_probe_report.json", probe(2010, 1990, 3))
        with patch.object(queue.subprocess, "run") as native:
            with self.assertRaisesRegex(ValueError, "latency gate stopped"):
                queue.run_queues(self.paper, CHECKOUT, HEAD)
            native.assert_not_called()


if __name__ == "__main__":
    unittest.main()
