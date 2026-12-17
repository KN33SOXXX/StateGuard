"""CPU-only physical quota, context and usage tests for the route probe."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.stage9a_meter import (ACTIVE, ADDED, HEADROOM, LIMIT, Meter, MeterError,
                                   audit_ledger, audit_tickets, fit_context, reserve)

ROUTE, PERIODIC = ADDED


def offline_sdk_probe():
    """Optional deployment check using the installed OpenAI SDK and zero sockets."""
    import full_mas_sampling as sampling
    from openai import OpenAI

    class Client:
        def _call_llm_vllm(self, payload):
            return payload

    with OpenAI(api_key="EMPTY", base_url="http://127.0.0.1:8110/v1") as probe:
        module, = {c.__module__.split(".")[0] for c in type(probe._client).__mro__ if c.__name__ == "Client"}
    http = import_module(module)
    seen = []

    def respond(request):
        seen.append(request.url.port)
        return http.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": "fixture",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})

    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder) / "fixture"
        directory.mkdir()
        instance = Meter(folder, directory, ROUTE, "added", "test")
        for n, port in enumerate((8110, 8112, 8112), 1):
            instance.step = n
            messages = [{"role": "system", "content": "Task"}, {"role": "user", "content": "word " * (40000 if n == 3 else 5)}]
            with instance.native(Client), patch.dict(globals(), __name__="mm_agents.stage9a_mock"):
                with OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0,
                            http_client=http.Client(transport=http.MockTransport(respond))) as client:
                    client.chat.completions.create(model=sampling.MODELS[port], messages=messages, max_tokens=5000)
        out = instance.summary()
        assert seen == [8110, 8112, 8112] and out["truncated"] == 1 and out["native_calls"] == 3
        assert out["8110"]["prompt_tokens"] == 5 and out["8112"]["prompt_tokens"] == 10
        assert audit_ledger(folder)["total"] == 2
        return dict(offline=True, mock_sends=seen, module=module, truncated=out["truncated"], model_calls=0)


def text_cost(messages):
    cells = [part for x in messages for part in (x["content"] if isinstance(x["content"], list) else
             [{"type": "text", "text": x["content"]}])]
    return sum(2040 if cell["type"] == "image_url" else len(cell["text"]) for cell in cells) + 20


def ticket(n, arm=ROUTE, cohort="added"):
    return dict(ticket=n, call_id=f"call-{n}", arm=arm, cohort=cohort, attempt_id=f"attempt-{n % 2}")


def write(path, entries):
    path.write_text("".join(json.dumps(v) + "\n" for v in entries))


class TestContext(unittest.TestCase):
    def test_no_change_when_short(self):
        messages = [{"role": "user", "content": "Verify progress."}]
        kept, stats = fit_context(messages, 5000, text_cost)
        self.assertEqual(messages, kept)
        self.assertEqual(stats["prompt_bound"], stats["original_bound"])

    def test_trim_history_and_old_frames_only(self):
        def frame(n):
            return {"type": "image_url", "image_url": {"url": f"sample-{n}"}}
        messages = [{"role": "system", "content": "fixed tool signatures"},
                    {"role": "user", "content": [{"type": "text", "text": "Task " + "x"*33000 + " goal"}, frame(1)]},
                    {"role": "user", "content": [frame(2), {"type": "text", "text": "current"}]}]
        kept, stats = fit_context(messages, 6144, text_cost)
        self.assertGreater(stats["original_bound"], LIMIT)
        self.assertEqual(text_cost(kept), stats["prompt_bound"])
        self.assertLessEqual(stats["prompt_bound"] + 6144 + HEADROOM, LIMIT)
        self.assertEqual((stats["removed_frames"], stats["trimmed_texts"]), (1, 1))
        self.assertEqual(kept[-1], messages[-1])
        self.assertEqual(kept[0], messages[0])
        self.assertTrue(kept[1]["content"][0]["text"].startswith("Task "))
        self.assertTrue(kept[1]["content"][0]["text"].endswith(" goal"))
        self.assertEqual(len(messages[1]["content"]), 2)

    def test_prompt_alone_fits_but_reserved_output_overflows(self):
        messages = [{"role": "user", "content": "z" * 27769}]
        kept, stats = fit_context(messages, 5000, text_cost)
        self.assertLess(stats["original_bound"], LIMIT)
        self.assertLessEqual(text_cost(kept) + 5000 + HEADROOM, LIMIT)
        self.assertEqual(stats["trimmed_texts"], 1)

    def test_essential_content_is_not_discarded(self):
        with self.assertRaises(MeterError):
            fit_context([{"role": "system", "content": "x" * LIMIT}], 1500, text_cost)
        with self.assertRaises(MeterError):
            fit_context([{"role": "user", "content": "a"}], LIMIT, text_cost)


class TestPhysicalBudget(unittest.TestCase):
    def test_cumulative_scope_and_individual_caps(self):
        entries = [ticket(i + 1, ROUTE if i < 450 else PERIODIC) for i in range(1000)]
        for arm in (ROUTE, PERIODIC, ACTIVE):
            with self.assertRaises(MeterError):
                audit_tickets(entries + [ticket(1001, arm)])
        entries.extend(ticket(i + 1, ROUTE, "original") for i in range(1000, 1800))
        self.assertEqual(audit_tickets(entries), dict(total=1800, added=1000, original=800,
                                                     added_by_arm={ROUTE: 450, PERIODIC: 550}))
        with self.assertRaises(MeterError):
            audit_tickets(entries + [ticket(1801, PERIODIC, "original")])

    def test_attempts_and_concurrent_retries_share_last_slot(self):
        with tempfile.TemporaryDirectory() as root:
            write(Path(root) / "teacher_reservations.jsonl", [ticket(i+1) for i in range(449)])

            def try_one(number):
                try:
                    return reserve(root, ticket(number))
                except MeterError:
                    return None

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(try_one, range(450, 454)))
            self.assertEqual(results.count(450), 1)
            self.assertEqual(audit_ledger(root)["total"], 450)

    def test_replay_and_invalid_cohort_rejected(self):
        with self.assertRaises(MeterError):
            audit_tickets([ticket(1), dict(ticket(2), call_id="call-1")])
        with self.assertRaises(MeterError):
            audit_tickets([ticket(1, cohort="other")])
        with self.assertRaises(MeterError):
            audit_tickets([ticket(1, arm=ACTIVE)])


class TestReconciliation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.d = self.root / "attempt-1"
        self.d.mkdir()
        self.manifest = Meter(self.root, self.d, ROUTE, "added", "task")

    @staticmethod
    def student_calls(n):
        records = []
        for i in range(n):
            meta = dict(endpoint=8110, decision_id=1, snapshot_id="obs", request_id=f"id-{i}", unix=100+i)
            records.extend([dict(meta, event="dispatch"),
                            dict(meta, event="returned", http_status=200, prompt_tokens=1000,
                                 completion_tokens=48, elapsed_seconds=0.2)])
        return records

    def native_calls(self):
        intent = dict(ticket(1), task_id="task", step=6, port=8112, unix=1,
                      prompt_bound=24000, max_tokens=5000, trimmed_texts=1)
        reserve(self.root, intent)
        write(self.d / "route_wire_one.jsonl", [intent])
        events = [dict(event="start", task_id="task", call_id="call-1", port=8112, streaming=False),
                  dict(event="end", call_id="call-1", result="returned", http_status=200,
                       elapsed_seconds=5, usage_issue=None, usage=dict(prompt_tokens=23999, completion_tokens=102))]
        write(self.d / "route_http_one.jsonl", events)
        return events

    def test_costs_both_ports(self):
        write(self.d / "student_http.jsonl", self.student_calls(1))
        self.native_calls()
        result = self.manifest.summary()
        self.assertEqual(result["native_calls"], 1)
        self.assertEqual(result["student_calls"], 1)
        self.assertEqual(result["8112"]["prompt_tokens"], 23999)
        self.assertEqual(result["8110"]["completion_tokens"], 48)
        self.assertEqual(result["truncated"], 1)
        self.assertEqual(len(result["requests"]), 2)

    def test_active_resampling_is_fully_charged(self):
        m = Meter(self.root, self.d, ACTIVE, "added", "task")
        p = self.d / "student_http.jsonl"
        write(p, self.student_calls(3))
        result = m.summary()
        self.assertEqual((result["8110"]["calls"], result["8110"]["prompt_tokens"],
                          result["8110"]["completion_tokens"], result["8112"]["calls"]), (3, 3000, 144, 0))
        with self.assertRaises(MeterError):
            self.manifest.summary()
        write(p, self.student_calls(4))
        with self.assertRaises(MeterError):
            m.summary()
        records = self.student_calls(2)
        records[2]["snapshot_id"] = records[3]["snapshot_id"] = "other"
        write(p, records)
        with self.assertRaises(MeterError):
            m.summary()

    def test_missing_usage_fails_closed(self):
        events = self.native_calls()
        events[-1]["usage"]["prompt_tokens"] = None
        write(self.d / "route_http_one.jsonl", events)
        with self.assertRaises(MeterError):
            self.manifest.summary()
        write(self.d / "route_http_one.jsonl", events[:1])
        with self.assertRaises(MeterError):
            self.manifest.summary()

    def test_unmatched_teacher_ticket_prevents_release(self):
        reserve(self.root, ticket(1))
        with self.assertRaises(MeterError):
            self.manifest.summary()

    def test_student_missing_receipt_or_usage_prevents_release(self):
        events = self.student_calls(1)
        events[-1]["completion_tokens"] = None
        for bad in (events[:1], events, [*events, *events]):
            write(self.d / "student_http.jsonl", bad)
            with self.assertRaises(MeterError):
                self.manifest.summary()
