"""OEC-v1 training-only budget, including Trainer's short last accumulation group."""
import math


def training_config(factory, n, model):
    if type(n) is not int or n <= 70:
        raise ValueError("Insufficient rows for the non-Office gate")
    cfg = factory(n, model, epochs=1.25, gradient_accumulation_steps=8, learning_rate=1.2e-5,
                  lr_scheduler_type="cosine", warmup_ratio=0.15, max_grad_norm=1.0,
                  lora_r=16, lora_alpha=32, lora_dropout=0.05)
    if any(cfg.get(k) != v for k, v in dict(examples=n, effective_batch_size=8, world_size=1, gpu=3,
            gradient_accumulation_steps=8, per_device_train_batch_size=1, target_epochs=1.25,
            respect_epoch_boundaries=True, step_budget_mode="epoch", max_prompt_length=8192,
            bf16=True, vision_frozen=True, dataloader_num_workers=0, resume_from_previous_adapter=False,
            max_updates_per_round=math.ceil(n/8) + math.ceil(n/32)).items()):
        raise ValueError("Unexpected fresh LoRA defaults")
    steps = min(45, cfg["max_updates_per_round"])
    cfg.update(weight_decay=0.01, max_updates_per_round=steps, warmup_steps=math.ceil(.15 * steps),
               max_completion_length=8192, protocol="B-Struct-v2", shuffle=True, seed=0)
    return cfg


def check_budget(n, receipts, consumed):
    steps = min(45, math.ceil(n/8) + math.ceil(n/32))
    if len(receipts) != steps:
        raise ValueError("Update count changed")
    warm = math.ceil(.15*steps)
    rates = []
    for i, row in enumerate(receipts):
        width = min(8, n - (i % math.ceil(n/8)) * 8)
        if row["step"] != i+1 or row["examples_in_update"] != width:
            raise ValueError("Wrong accumulation boundary")
        scale = i/warm if i < warm else (1 + math.cos(math.pi*(i - warm)/(steps - warm)))/2
        rate = row["learning_rate_used"]
        if not math.isclose(rate, 1.2e-5 * scale, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError("Unexpected cosine schedule")
        rates.append(rate)
    if len(consumed) != sum(r["examples_in_update"] for r in receipts):
        raise ValueError("Example count changed")
    for i in range(0, len(consumed), n):
        epoch = consumed[i:i+n]
        if len(set(epoch)) != len(epoch) or min(epoch) < 1 or max(epoch) > n:
            raise ValueError("Invalid or repeated row within an epoch")
    return math.fsum(rates)
