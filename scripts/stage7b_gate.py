"""Collection-only safeguards. No calls to model services or evaluator."""
from collections import Counter
import hashlib
import json
import math


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_batches(batches, training, heldout):
    ids = [t for batch in batches for t in batch]
    require(list(map(len, batches)) == [4, 10, 10, 10, 10, 10], "Unexpected batch sizes")
    require(len(set(ids)) == len(ids) and set(ids) == set(training) and not set(ids).intersection(heldout),
            "Manifest mismatch or split contamination")
    return ids


def wire_projection(body, number):
    """Hash exactly the public prompt; raw image bytes are checked separately."""
    system, turn = body["messages"]
    image, text = turn["content"]
    require(system["role"] == "system" and turn["role"] == "user" and image["type"] == "image_url"
            and text["type"] == "text" and isinstance(text["text"], str), "Unexpected student messages")
    normalized = [system, dict(role="user", content=[dict(type="image"), text])]
    data = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return dict(policy_call=number, prompt_sha256=hashlib.sha256(data).hexdigest())


def budgets(batches, logical, physical, dispatched):
    """Reservations survive retries. Never refund a request after worker failure."""
    ids = {t for batch in batches for t in batch}
    for rows, maximum, task_max in ((logical, 324, 6), (physical, 2400, 55)):
        counts = Counter(x["task_id"] for x in rows)
        require(counts.keys() <= ids and len(rows) <= maximum and max(counts.values(), default=0) <= task_max
                and len({x["call_id"] for x in rows}) == len(rows), "Teacher reservation mismatch")
    early = Counter(x["task_id"] for x in logical if x["step"] < 5)
    require(max(early.values(), default=0) <= 3, "Early query quota")
    reserved = {row["call_id"]: (row["task_id"], row["attempt_id"]) for row in physical}
    require(len({row["call_id"] for row in dispatched}) == len(dispatched) and
            all(reserved.get(row["call_id"]) == (row["task_id"], row["attempt_id"]) for row in dispatched),
            "Missing, duplicate or misattributed teacher dispatch")
    pilot = sum(row["task_id"] in batches[0] for row in physical)
    require(pilot <= 220, "Pilot limit")
    return dict(logical_queries=len(logical), teacher_http_reserved=len(reserved),
                teacher_http_calls=len(dispatched), pilot_reserved=pilot)


def live_gate(audit, scores, steady_ms, http):
    require(len(scores) == 4 and all(x is None or type(x) in (float, int) and 0 <= x <= 1 for x in scores),
            "Expected four registered scores")
    checks = dict(bound=audit["binding_rate"] == 1,
                  compiled=(audit["action_compilation_rate"] or 0) >= .75,
                  qualified=audit["D1"]["count"] >= 2,
                  no_visual_noise=audit["zero_score_visual_only_written"] == 0,
                  template_and_causal_audit=audit["passed"] is True,
                  detector=steady_ms is not None and math.isfinite(steady_ms) and 0 <= steady_ms <= 1800,
                  unscored=scores.count(None) <= 1, budget=0 <= http <= 220)
    return dict(passed=all(checks.values()), checks=checks, steady_ms=steady_ms,
                teacher_http_calls=http, scores=scores, unscored=scores.count(None),
                binding_rate=audit["binding_rate"], action_compilation_rate=audit["action_compilation_rate"],
                D1=audit["D1"]["count"], zero_score_visual_only_written=audit["zero_score_visual_only_written"])
