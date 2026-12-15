"""Fixed 7B ablation budgets and training-only, value-scoped supervision.

This module never changes rollout prompts, actions, or token IDs. The source
digest is checked before masking, so an opt-in flag cannot hide changed labels.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math

N_ANCHOR = 119
N_TIER1 = 49
N = N_ANCHOR + N_TIER1
EFFECTIVE_BATCH = 8
END = "<|im_end|>\n"


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def recipe(arm):
    if arm == "ab1":
        return dict(max_steps=22, learning_rate=1.5e-5, lora_dropout=0.0, weight_decay=0.0)
    if arm == "ab2":
        return dict(max_steps=28, learning_rate=1e-5, lora_dropout=0.05, weight_decay=0.01)
    raise ValueError("Unknown ablation arm")


def training_config(factory, arm, n, model):
    """The pinned updater uses updates_per_round for step_budget_mode=fixed."""
    require(n == N, "Both arms need all 168 examples")
    plan = recipe(arm)
    steps = plan["max_steps"]
    epochs = steps * EFFECTIVE_BATCH / n
    cfg = factory(n, model, epochs=epochs, gradient_accumulation_steps=EFFECTIVE_BATCH,
                  learning_rate=plan["learning_rate"], lr_scheduler_type="cosine", warmup_ratio=0.15,
                  lora_r=16, lora_alpha=32, lora_dropout=plan["lora_dropout"], max_grad_norm=1.0)
    cfg.update(**plan, step_budget_mode="fixed", updates_per_round=steps, max_updates_per_round=steps,
               warmup_steps=math.ceil(0.15 * steps), max_completion_length=8192, protocol="B-Struct-v2",
               shuffle=True, seed=0)
    expected = dict(examples=N, effective_batch_size=EFFECTIVE_BATCH, world_size=1, gpu=3,
                    gradient_accumulation_steps=EFFECTIVE_BATCH, per_device_train_batch_size=1,
                    target_epochs=epochs, max_prompt_length=8192, bf16=True, vision_frozen=True,
                    low_cpu_mem_usage=True, dataloader_num_workers=0, resume_from_previous_adapter=False,
                    lora_r=16, lora_alpha=32, lr_scheduler_type="cosine", warmup_ratio=0.15, max_grad_norm=1.0)
    require(all(cfg.get(k) == v for k, v in expected.items()), "Invalid Fresh LoRA configuration")
    return cfg


def check_budget(arm, receipts):
    """Audit actual optimizer learning rates, including the zero-LR first step."""
    plan = recipe(arm)
    steps = plan["max_steps"]
    warm = math.ceil(0.15 * steps)
    require(len(receipts) == steps, "Incorrect number of updates")
    rates = []
    for i, row in enumerate(receipts):
        require(row["step"] == i + 1 and row["examples_in_update"] == EFFECTIVE_BATCH,
                "Incomplete effective batch or missing step")
        scale = i / warm if i < warm else (1 + math.cos(math.pi * (i - warm) / (steps - warm))) / 2
        rate = row["learning_rate_used"]
        require(math.isclose(rate, plan["learning_rate"] * scale, abs_tol=1e-12, rel_tol=1e-6),
                "Observed optimizer schedule differs from the arm")
        rates.append(rate)
    return math.fsum(rates)


def check_marker(row, arm, mode, index):
    """Require one-based row order from the audited, deduplicated dataset."""
    require(arm in ("ab1", "ab2") and mode in ("A", "B") and 1 <= index <= N, "Invalid arm or source")
    expected = arm == "ab2" and mode == "B" and index > N_ANCHOR
    require(row.get("mask_thought_loss", False) is expected, "Unexpected thought mask")
    return expected


def label_digest(labels):
    return hashlib.sha256(json.dumps(labels, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def supervised_labels(row, suffix_ids, offsets):
    """Return the effective labels and a compact audit receipt, never modified input IDs.

    Offsets refer to the exact UTF-8-decoded assistant JSON plus its end marker.
    A BPE token shared with JSON delimiters stays supervised in full.
    """
    target = row["target"]
    prefix = row["prompt_tokens"]
    require(len(suffix_ids) == len(offsets) == row["target_tokens"] and
            0 < prefix < row["total_tokens"] == prefix + len(suffix_ids) <= 8192,
            "Invalid target length or token offsets")
    labels = [-100] * prefix + list(suffix_ids)
    require(label_digest(labels) == row["labels_sha256"], "Unmasked training labels differ from export")
    active = row.get("mask_thought_loss", False)
    require(type(active) is bool, "Expected a boolean mask flag")
    masked = []
    crossing = []
    if active:
        obj = json.loads(target)
        require(list(obj) == ["thought", "mode", "actions"] and type(obj["thought"]) is str and
                obj["thought"].strip() and obj["mode"] in ("ACT", "FINISH") and
                json.dumps(obj, ensure_ascii=False, separators=(",", ":")) == target,
                "Need canonical V2 assistant JSON")
        begin = len('{"thought":"')
        end = begin + len(json.dumps(obj["thought"], ensure_ascii=False)) - 2
        require(target[end:].startswith('","mode":'), "Unexpected mode boundary")
        previous = 0
        for j, (a, b) in enumerate(offsets):
            require(0 <= a <= previous < b <= len(target + END) or
                    0 <= a < b == previous <= len(target + END), "Incomplete value offsets")
            previous = b
            if begin <= a and b <= end:
                masked.append(j)
                labels[prefix + j] = -100
            elif a < end and b > begin:
                crossing.append(j)
        require(previous == len(target + END) and masked, "Missing end marker or empty thought mask")
        require(all(labels[prefix + j] == t for j, t in enumerate(suffix_ids) if j not in masked),
                "Modified structural or action supervision")
    receipt = dict(masked_tokens=len(masked), kept_boundary_tokens=len(crossing),
                   supervised_target_tokens=len(suffix_ids) - len(masked),
                   effective_labels_sha256=label_digest(labels))
    return labels, receipt


def check_order(arm, indices):
    """Verify observed one-based row identities at the trainer's microbatch boundary."""
    count = recipe(arm)["max_steps"] * EFFECTIVE_BATCH
    first, tail = indices[:N], indices[N:]
    require(len(indices) == count and sorted(first) == list(range(1, N + 1)) and
            first != sorted(first) and len(set(tail)) == len(tail) and
            set(tail) <= set(first), "Missing, duplicate or unshuffled training rows")
    by_source = Counter("D0" if i <= N_ANCHOR else "D1" for i in indices)
    return dict(consumed_rows_1based=list(indices), source_counts=dict(by_source),
                full_epoch_rows=len(first), second_epoch_rows=len(tail))
