import json
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from stateguard.dagger.training import (
    compute_training_steps, fresh_training_config, training_step_metrics, verify_optimizer_change,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage4_supervision as supervision


@pytest.mark.parametrize("n,accum", [(1, 4), (51, 4), (99, 4), (100, 8), (101, 8)])
def test_fresh_single_gpu_recipe(n, accum):
    cfg = fresh_training_config(n, "/s0")
    assert cfg["gradient_accumulation_steps"] == cfg["effective_batch_size"] == accum
    assert cfg["per_device_train_batch_size"] == cfg["world_size"] == 1
    assert cfg["gpu"] == 3 and cfg["bf16"] and cfg["vision_frozen"] and cfg["low_cpu_mem_usage"]
    assert cfg["dataloader_num_workers"] == 0 and not cfg["resume_from_previous_adapter"]
    assert cfg["max_prompt_length"] == 8192
    assert cfg["learning_rate"] == 5e-6 and cfg["lr_scheduler_type"] == "cosine"
    assert cfg["warmup_ratio"] == 0.15
    if n == 51:
        assert cfg["max_updates_per_round"] == 19 and cfg["warmup_steps"] == 3
    if n == 1:
        assert cfg["max_updates_per_round"] == 1 and cfg["warmup_steps"] == 0


def test_explicit_optimizer_settings_and_legacy_step_budget():
    cfg = fresh_training_config(100, "/s0", epochs=1.25, gradient_accumulation_steps=2,
                                learning_rate=7e-6, lr_scheduler_type="linear", warmup_steps=3,
                                lora_r=8, lora_alpha=16, lora_dropout=0.1, max_grad_norm=0.5)
    assert [cfg[k] for k in ("effective_batch_size", "learning_rate", "warmup_steps", "warmup_ratio",
                              "lora_r", "lora_alpha", "lora_dropout", "max_grad_norm")] == [
        2, 7e-6, 3, None, 8, 16, 0.1, 0.5]
    assert cfg["max_updates_per_round"] == 63
    assert compute_training_steps(20, {"gradient_accumulation_steps": 4, "target_epochs": 1.5}) == 8
    for kwargs in ({"gradient_accumulation_steps": 0}, {"learning_rate": 1e-4},
                   {"epochs": 2}, {"warmup_steps": -1}, {"max_grad_norm": float("nan")}):
        with pytest.raises(ValueError):
            fresh_training_config(51, "/s0", **kwargs)


def test_gradients_use_preclip_return_and_flush_short_epoch_tail():
    cfg = fresh_training_config(51, "/s0")
    counts = [4] * 12 + [3] + [4] * 6
    norms = [1.0] * 9 + [0.5] * 9 + [50.97]
    logs = [dict(step=i, loss=0.3, grad_norm=norm) for i, norm in enumerate(norms, 1)]
    receipts = [dict(step=i, grad_norm=min(norms[i-1], 1.), examples_in_update=n,
                     learning_rate_used=0.0 if i == 1 else 5e-6, trainer_epoch=sum(counts[:i])/51)
                for i, n in enumerate(counts, 1)]
    metrics = training_step_metrics(logs, receipts, cfg)
    assert metrics["pre_clip_grad_norm_p50"] == 1.0 and metrics["pre_clip_grad_norm_max"] == 50.97
    assert max(metrics["post_clip_grad_norms"]) == 1.0
    assert metrics["grad_clip_ratio"] == 1/19 and metrics["examples_consumed"] == 75
    assert metrics["realized_epochs"] == 75/51 and metrics["optimizer_steps_at_zero_lr"] == 1
    cfg["max_grad_norm"] = 0.
    assert training_step_metrics(logs, receipts, cfg)["grad_clip_ratio"] == 0.
    with pytest.raises(ValueError, match="one loss"):
        training_step_metrics(logs[:-1], receipts, cfg)
    with pytest.raises(ValueError, match="gradient"):
        training_step_metrics([dict(logs[0], grad_norm=math.inf), *logs[1:]], receipts, cfg)
    with pytest.raises(ValueError, match="epoch"):
        training_step_metrics(logs, [*receipts[:-1], dict(receipts[-1], trainer_epoch=0)], cfg)


def test_scheduled_zero_lr_step_can_retain_weights():
    verify_optimizer_change({"lora_B": 0.}, 0.)
    verify_optimizer_change({"lora_B": 1e-6}, 5e-6)
    for changes, lr in (({"lora_B": 0.}, 5e-6), ({}, 0.), ({"lora_B": math.nan}, 0.)):
        with pytest.raises(RuntimeError):
            verify_optimizer_change(changes, lr)


def test_training_entry_writes_resolved_config_and_audited_metrics(tmp_path, monkeypatch):
    monkeypatch.delenv('PYTORCH_CUDA_ALLOC_CONF',raising=False)
    examples, manifest, audit = [tmp_path / name for name in ("rows.jsonl", "split.json", "audit.json")]
    examples.write_text('{"example_id":"x"}\n')
    manifest.write_text("{}")
    base = tmp_path / "model"
    base.mkdir()
    (base/"model.safetensors.index.json").write_text("{}")
    audit.write_text(json.dumps(dict(passed=True, passed_rows=1, model_path=str(base),
                                    examples_sha256=supervision.sha(examples), manifest_sha256=supervision.sha(manifest))))
    monkeypatch.setattr(supervision, "host_sample", lambda: {})
    monkeypatch.setattr(supervision, "check_resources", lambda _: None)
    monkeypatch.setattr(supervision, "clean_inventory", lambda: {})
    monkeypatch.setattr(supervision, "ResourceMonitor", lambda *_: nullcontext(SimpleNamespace(summary=lambda: {})))
    class StubUpdater:
        def __init__(self, config, budget):
            self.config = config

        def update(self, rows, previous, out):
            assert previous is None and len(rows) == 1
            assert self.config == json.loads((out.parent/"train_config.json").read_text())
            final = out/"final"
            final.mkdir(parents=True)
            (final/"adapter_config.json").write_text("{}")
            weights = final/"adapter_model.safetensors"
            weights.write_bytes(b"fixture")
            (out/"optimizer_1.json").write_text(json.dumps(dict(
                step=1, grad_norm=1., examples_in_update=1, trainer_epoch=1., learning_rate_used=5e-6)))
            return dict(status="exported", updates=1, rejected_examples=0, adapter=str(final), gpu_peak_mem_mb=0,
                        train_logs=[dict(step=1, loss=0.3, grad_norm=2.5)],
                        adapter_files={"adapter_model.safetensors": supervision.sha(weights)})
    monkeypatch.setattr(supervision, "HFUpdater", StubUpdater)
    out = tmp_path/"output"
    metrics = supervision.train(examples, manifest, base, audit, out)
    assert metrics["pre_clip_grad_norm_max"] == 2.5 and metrics["grad_clip_ratio"] == 1.
    assert metrics["realized_epochs"] == 1. and metrics["train_config_sha256"] == supervision.sha(out/"train_config.json")
    assert json.loads((out/"train_metrics.json").read_text()) == metrics
    assert json.loads((out/"train_config.json").read_text())['pytorch_cuda_alloc_conf']=='expandable_segments:True'
