"""Offline context guard and cross-worker physical HTTP accounting for 9A.

One worker owns a single VM attempt. Full MAS keeps its native sampler and
synchronous SDK meter. Every physical 8112 send consumes a durable ticket,
including SDK retries. The 9B student uses the frozen urllib dispatch journal.
"""
from base64 import b64decode
from collections import Counter
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from copy import deepcopy
import fcntl
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch
from uuid import uuid4

LIMIT = 32768
HEADROOM = 256
ADDED = {"StateGuard-Route": 450, "Periodic-Route": 550}
ACTIVE = "Active-0T"
NATIVE_SHA = "93d53567fa1c3e36f1377f1b520b0f6c28dc91ef08975a5f63d9bf9b33b69fd5"


class MeterError(RuntimeError):
    """Unprovable or unauthorized dispatch. Never replace missing usage by zero."""


def require(ok, message):
    if not ok:
        raise MeterError(message)


def rows(path):
    if not path.exists():
        return []
    with path.open() as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        return [json.loads(line) for line in stream]


class LocalCounter:
    """Qwen3.5 text tokens plus an upper bound on expanded image grids.

    Only local tokenizer resources are opened. The pinned 27B processor
    merges 2x2 patches of 16x16 pixels, with a 65536-pixel minimum.
    Upward rounding bounds normal nearest-grid rounding and downscaling.
    """
    def __init__(self):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        directory = Path(os.environ["SG_27B_TOKENIZER"])
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                           extensions=["jinja2.ext.loopcontrols"])
        def invalid(message):
            raise MeterError("Unsupported native chat layout")
        env.globals["raise_exception"] = invalid
        self.template = env.from_string((directory / "chat_template.jinja").read_text())

    @staticmethod
    @lru_cache(maxsize=32)
    def image_tokens(url):
        from PIL import Image

        header, sep, data = url.partition(",")
        require(sep and header.startswith("data:image/") and header.endswith(";base64"), "Non-inline VM frame")
        with Image.open(io.BytesIO(b64decode(data, validate=True))) as image:
            w, h = image.size
        scale = max(1, math.sqrt(65536 / (w * h)))
        return math.ceil(w * scale / 32) * math.ceil(h * scale / 32)

    def __call__(self, messages):
        normalized, images = [], 0
        for msg in messages:
            parts = msg["content"]
            if isinstance(parts, list):
                clean = []
                for item in parts:
                    if item["type"] == "image_url":
                        images += self.image_tokens(item["image_url"]["url"])
                        clean.append({"type": "image"})
                    else:
                        require(item["type"] == "text", "Unknown content part")
                        clean.append(item)
                parts = clean
            else:
                require(isinstance(parts, str), "Unknown native message")
            normalized.append(dict(msg, content=parts))
        text = self.template.render(messages=normalized, enable_thinking=False, add_generation_prompt=True)
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids) + images


def fit_context(messages, max_tokens, count):
    """Keep system/tool menus, newest desktop and both ends of task text.

    Drop stale frames first. Contract long non-system text from its middle,
    oldest first. If essential content cannot fit, stop before the socket.
    """
    require(type(max_tokens) is int and 0 < max_tokens < LIMIT - HEADROOM, "Invalid response cap")
    room = LIMIT - max_tokens - HEADROOM
    data = deepcopy(messages)
    before = after = count(data)
    frames, texts = [], []
    for message in data:
        if message["role"] == "system":
            continue
        content = message["content"]
        if isinstance(content, str):
            texts.append((message, "content"))
        else:
            for item in content:
                if item["type"] == "image_url":
                    frames.append((content, item))
                elif item["type"] == "text":
                    texts.append((item, "text"))
    removed = shortened = 0
    for parts, old in frames[:-1]:
        if after <= room:
            break
        parts.remove(old)
        removed += 1
        after = count(data)
    for obj, key in texts:
        if after <= room:
            break
        text = obj[key]
        if len(text) <= 768:
            continue
        def trim(size):
            head = size // 2
            obj[key] = text[:head] + "\n[older detail omitted]\n" + text[-(size-head):]
            return count(data)
        shortened += 1
        low, high = 768, len(text)
        after = trim(low)
        if after <= room:
            while high - low > 128:
                mid = (high + low) // 2
                if trim(mid) <= room:
                    low = mid
                else:
                    high = mid
            after = trim(low)
    require(after <= room, "Essential native content exceeds context")
    return data, dict(prompt_bound=after, original_bound=before, removed_frames=removed, trimmed_texts=shortened)


def audit_tickets(entries):
    by_arm, ids = Counter(), set()
    original = 0
    for number, row in enumerate(entries, 1):
        require(row["ticket"] == number and row["call_id"] not in ids and row["arm"] in ADDED
                and row["cohort"] in {"added", "original"}, "Corrupt physical teacher ledger")
        ids.add(row["call_id"])
        if row["cohort"] == "added":
            by_arm[row["arm"]] += 1
        else:
            original += 1
    added = sum(by_arm.values())
    require(all(by_arm[k] <= cap for k, cap in ADDED.items()) and added <= 1000
            and original <= 800 and len(entries) <= 1800, "Physical teacher allowance exhausted")
    return dict(total=len(entries), added=added, original=original,
                added_by_arm={k: by_arm[k] for k in ADDED})


def audit_ledger(root):
    return audit_tickets(rows(Path(root) / "teacher_reservations.jsonl"))


def reserve(root, entry):
    """A single ledger across both cohorts, arms, VMs and rebuilt attempts."""
    with (Path(root) / "teacher_reservations.jsonl").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        previous = [json.loads(line) for line in stream]
        row = dict(entry, ticket=len(previous) + 1)
        audit_tickets([*previous, row])
        stream.seek(0, os.SEEK_END)
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        return row["ticket"]


def checked_usage(end, usage):
    duration = end["elapsed_seconds"]
    require(end["event"] in {"returned", "end"} and end.get("http_status") == 200
            and type(duration) in (int, float) and math.isfinite(duration) and duration >= 0
            and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens")),
            "Unmeasured or failed model response")
    return dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                elapsed_seconds=duration, http_status=end["http_status"])


def keyed(records, key):
    result = {x[key]: x for x in records}
    require(len(result) == len(records), "Duplicate HTTP event")
    return result


def student_usage(directory, arm):
    records = rows(directory / "student_http.jsonl")
    started = keyed([x for x in records if x["event"] == "dispatch"], "request_id")
    ended = keyed([x for x in records if x["event"] != "dispatch"], "request_id")
    require(started.keys() == ended.keys(), "Unpaired student HTTP")
    snapshots, calls = {}, Counter()
    for key, x in started.items():
        y = ended[key]
        require(x["endpoint"] == 8110 and y["event"] == "returned" and
                all(x[k] == y[k] for k in ("endpoint", "decision_id", "snapshot_id")), "Changed student identity")
        d = x["decision_id"]
        calls[d] += 1
        require(snapshots.setdefault(d, x["snapshot_id"]) == x["snapshot_id"] and
                calls[d] <= (3 if arm == ACTIVE else 1), "Invalid student resampling")
        yield dict(port=8110, role="student", call_id=key, unix=x["unix"], **checked_usage(y, y))


def native_usage(wire, receipts, task, arm, cohort, attempt):
    intents = keyed(rows(wire), "call_id")
    events = rows(receipts)
    starts = keyed([x for x in events if x["event"] == "start"], "call_id")
    ends = keyed([x for x in events if x["event"] != "start"], "call_id")
    require(intents.keys() == starts.keys() == ends.keys(), "Unpaired native HTTP")
    for key, x in starts.items():
        intent, y = intents[key], ends[key]
        port = intent["port"]
        require(arm in ADDED and port in (8110, 8112) and port == x["port"] and x["task_id"] == task and
                (intent["arm"], intent["cohort"], intent["attempt_id"]) == (arm, cohort, attempt) and
                not x["streaming"] and not y["usage_issue"] and y["result"] == "returned", "Invalid native HTTP")
        cost = checked_usage(y, y["usage"])
        if port == 8112:
            require(cost["prompt_tokens"] <= intent["prompt_bound"] + HEADROOM and
                    intent["prompt_bound"] + HEADROOM + intent["max_tokens"] <= LIMIT, "Context proof failed")
        yield dict(intent, **cost)


class Meter:
    def __init__(self, root, directory, arm, cohort, task_id, *, tokenizer=None, deadline=None):
        require(arm in {*ADDED, ACTIVE} and cohort in {"added", "original"}, "Unexpected probe arm")
        self.root, self.directory = Path(root), Path(directory)
        self.arm, self.cohort, self.task = arm, cohort, task_id
        self.deadline, self.count = deadline, tokenizer
        self.step = None

    @contextmanager
    def native(self, LLMClient):
        """One scope for all native SDK threads in this decision. Never nested."""
        import full_mas_sampling as sampling
        import native_http_meter as meter

        require(self.arm in ADDED and type(self.step) is int and 1 <= self.step <= 25, "Unregistered native step")
        require(hashlib.sha256(Path(meter.__file__).read_bytes()).hexdigest() == NATIVE_SHA, "Changed SDK meter")
        if self.count is None:
            self.count = LocalCounter()
        token = ContextVar("physical_native_call", default=None)
        settings, verify = sampling.request_settings, sampling.verify_body
        suffix = uuid4().hex + ".jsonl"
        wire = self.directory / ("route_wire_" + suffix)
        receipts = self.directory / ("route_http_" + suffix)

        def guarded(port, role, kwargs):
            intent = settings(port, role, kwargs)
            if port == 8112:
                if kwargs.get("tools") or kwargs.get("functions"):
                    raise sampling.Boundary("Unsupported native template extension")
                try:
                    kwargs["messages"], bound = fit_context(kwargs["messages"], intent["max_tokens"], self.count)
                except Exception as exc:
                    raise sampling.Boundary("Could not bound teacher context") from exc
                intent.update(bound)
            return intent

        def verified(intent, method, url, body):
            row = verify(intent, method, url, body)
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise sampling.Boundary("Rescue deadline expired")
            call = uuid4()
            row.update(call_id=call.hex, arm=self.arm, cohort=self.cohort, task_id=self.task,
                       attempt_id=self.directory.name, step=self.step)
            if row["port"] == 8112:
                try:
                    row["ticket"] = reserve(self.root, row)
                except Exception as exc:
                    raise sampling.Boundary("No physical teacher ticket") from exc
            token.set(call)
            return row

        def take_id():
            call = token.get()
            if call is None or sampling.WIRE.get() is None:
                raise sampling.Boundary("Unverified native HTTP")
            token.set(None)
            return call

        with ExitStack() as stack:
            stack.enter_context(patch.object(sampling, "request_settings", guarded))
            stack.enter_context(patch.object(sampling, "verify_body", verified))
            stack.enter_context(patch.object(meter, "uuid4", take_id))
            stack.enter_context(meter.meter_native_http(receipts, self.task))
            stack.enter_context(sampling.lock_sampling(wire, LLMClient))
            yield
        list(native_usage(wire, receipts, self.task, self.arm, self.cohort, self.directory.name))

    def summary(self):
        student = list(student_usage(self.directory, self.arm))
        wires = {x.name.removeprefix("route_wire_") for x in self.directory.glob("route_wire_*.jsonl")}
        raw = {x.name.removeprefix("route_http_") for x in self.directory.glob("route_http_*.jsonl")}
        require(wires == raw, "Native journal missing")
        calls = student[:]
        for suffix in sorted(wires):
            calls.extend(native_usage(self.directory / ("route_wire_" + suffix),
                                      self.directory / ("route_http_" + suffix),
                                      self.task, self.arm, self.cohort, self.directory.name))
        keyed(calls, "call_id")
        ledger = rows(self.root / "teacher_reservations.jsonl")
        audit_tickets(ledger)
        reserved = {r["call_id"]: r for r in ledger if r["attempt_id"] == self.directory.name}
        actual = {x["call_id"]: x for x in calls if x["port"] == 8112}
        require(reserved.keys() == actual.keys() and all(all(actual[k][f] == v for f, v in row.items())
                for k, row in reserved.items()), "Physical teacher ledger mismatch")
        result = dict(student_calls=len(student), native_calls=len(calls)-len(student),
                      truncated=sum(bool(c.get("trimmed_texts") or c.get("removed_frames")) for c in calls),
                      requests=sorted(calls, key=lambda c: c["unix"]))
        for port in (8110, 8112):
            events = [c for c in calls if c["port"] == port]
            result[str(port)] = dict(calls=len(events), **{key: sum(e[key] for e in events)
                for key in ("prompt_tokens", "completion_tokens", "elapsed_seconds")})
        return result
