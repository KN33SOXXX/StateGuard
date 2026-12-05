"""Round-based masked teacher CE, reusing the established LoRA/processor recipe."""
from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import shutil
import traceback

from .actions import parse_action
from .contracts import Snapshot, canonical
from .policy import ExceedsMaxSeqLenError, encode_snapshot


def host_resource_snapshot():
    root_usage = shutil.disk_usage('/')
    root_avail_gb = root_usage.free / (1024 ** 3)
    host_avail_mem_gb = None
    meminfo = Path('/proc/meminfo')
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith('MemAvailable:'):
                host_avail_mem_gb = int(line.split()[1]) / (1024 ** 2)
                break
    return dict(root_avail_gb=round(root_avail_gb, 3),
                host_avail_mem_gb=round(host_avail_mem_gb, 3) if host_avail_mem_gb is not None else None)


def assert_host_resources(*, min_root_gb=4.0, min_mem_gb=15.0):
    snap = host_resource_snapshot()
    if snap['root_avail_gb'] < min_root_gb:
        raise RuntimeError(f'Root partition / low space: {snap["root_avail_gb"]} GiB < {min_root_gb} GiB')
    if snap['host_avail_mem_gb'] is not None and snap['host_avail_mem_gb'] < min_mem_gb:
        raise RuntimeError(f'Host available RAM too low: {snap["host_avail_mem_gb"]} GiB < {min_mem_gb} GiB')
    return snap


def target_labels(prompt_ids, target_ids):
    if not target_ids:
        raise ValueError('Empty teacher target cannot train')
    return [-100] * len(prompt_ids) + list(target_ids)


def encode_supervision(processor, example, max_prompt_length=8192, max_completion_length=512):
    import torch
    snapshot = Snapshot(canonical(example['student_input']))
    if snapshot.id != example['snapshot_id']:
        raise ValueError('Training snapshot digest mismatch')
    if example['loss_mask'] != dict(prompt=0, image=0, history=0, student_candidate=0, teacher_action=1):
        raise ValueError('Unsupported supervision mask')
    parse_action(json.dumps(example['target']))
    inputs = encode_snapshot(processor, snapshot, max_prompt_length)
    text = json.dumps(example['target'], separators=(',', ':'))
    ids = processor.tokenizer.encode(text, add_special_tokens=False) + [processor.tokenizer.eos_token_id]
    if len(ids) > max_completion_length:
        raise ValueError('Never truncate a teacher action target')
    prompt = inputs['input_ids'][0].tolist()
    labels = target_labels(prompt, ids)
    if any(x != -100 for x in labels[:len(prompt)]) or labels[len(prompt):] != ids:
        raise ValueError('Strict masked teacher CE invariant violated')
    inputs['input_ids'] = torch.tensor([prompt + ids])
    inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    for name in ('mm_token_type_ids', 'token_type_ids'):
        if name in inputs:
            inputs[name] = torch.cat([inputs[name], torch.zeros((1, len(ids)), dtype=inputs[name].dtype)], dim=1)
    inputs['labels'] = torch.tensor([labels])
    return inputs


def compute_training_steps(num_examples, cfg):
    """Compute bounded training step budget (defaults to 1.0-1.5 epoch mode, target_epochs=1.25)."""
    if num_examples <= 0:
        return 0
    mode = cfg.get('step_budget_mode', 'epoch')
    if mode == 'fixed':
        return max(1, int(cfg['updates_per_round']))
    if mode != 'epoch':
        raise ValueError(f'Unsupported step_budget_mode: {mode}')
    grad_accum = max(1, int(cfg.get('gradient_accumulation_steps', 1)))
    target_epochs = float(cfg.get('target_epochs', 1.25))
    if not (0.0 < target_epochs <= 10.0):
        raise ValueError(f'Invalid target_epochs: {target_epochs}')
    steps = max(1, math.ceil(num_examples * target_epochs / grad_accum))
    cap = cfg.get('max_updates_per_round')
    if cap is not None:
        steps = min(steps, max(1, int(cap)))
    return steps


def should_resume_adapter(previous_adapter, cfg):
    """Default to Fresh LoRA from S0; resume only when explicitly opted in via config."""
    return bool(previous_adapter) and bool(cfg.get('resume_from_previous_adapter', False))


class HFUpdater:
    def __init__(self, config, budget):
        self.config, self.budget = config, budget

    def update(self, examples, previous_adapter, output):
        if not examples:
            return dict(status='skipped', reason='no_usable_new_teacher_targets', adapter=previous_adapter)
        cfg = self.config
        self.budget.check_time()
        assert_host_resources()
        devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
        if len(devices) != 1 or int(devices[0]) not in self.budget.allowance['gpu_ids']:
            raise ValueError('First bounded DAgger trainer uses one authorized GPU3-6')
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments
        out = Path(output)
        out.mkdir(parents=True, exist_ok=False)
        processor = AutoProcessor.from_pretrained(cfg['model_path'], local_files_only=True, padding_side='left')
        max_prompt = int(cfg.get('max_prompt_length', 8192))
        max_completion = int(cfg.get('max_completion_length', 512))
        usable_examples = []
        rejected = []
        seq_lengths = []
        for ex in examples:
            try:
                encoded = encode_supervision(processor, ex, max_prompt, max_completion)
                seq_lengths.append(int(encoded['input_ids'].shape[-1]))
                usable_examples.append(ex)
            except ExceedsMaxSeqLenError as exc:
                row = dict(example_id=ex.get('example_id'), rejection_reason='exceeds_max_seq_len', detail=str(exc))
                rejected.append(row)
                with (out/'rejected_examples.jsonl').open('a') as handle:
                    handle.write(canonical(row) + '\n')
        if not usable_examples:
            res = dict(status='skipped', reason='no_usable_new_teacher_targets',
                       rejected_count=len(rejected), adapter=previous_adapter)
            (out/'result.json').write_text(canonical(res))
            return res
        model = None
        try:
            base = AutoModelForImageTextToText.from_pretrained(cfg['model_path'], local_files_only=True,
                dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True)
            resume_adapter = should_resume_adapter(previous_adapter, cfg)
            grad_accum = max(1, int(cfg.get('gradient_accumulation_steps', 1)))
            resolved_max_steps = compute_training_steps(len(usable_examples), cfg)
            if resume_adapter:
                model = PeftModel.from_pretrained(base, previous_adapter, is_trainable=True)
            else:
                model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
                    bias='none', target_modules=r'.*language_model\.layers\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$'))
            model.config.use_cache = False
            names = [n for n, p in model.named_parameters() if p.requires_grad]
            if not names or any('lora_' not in n or 'visual' in n for n in names):
                raise ValueError('Unexpected trainable parameters')
            (out/'trainable_parameters.json').write_text(canonical(names))
            manifest = dict(objective='masked_teacher_cross_entropy',
                examples=[x['example_id'] for x in usable_examples],
                rejected_examples=rejected,
                seq_lengths=seq_lengths,
                max_prompt_length=max_prompt,
                max_completion_length=max_completion,
                previous_adapter=previous_adapter,
                fresh_lora_from_s0=not resume_adapter,
                resume_from_previous_adapter=resume_adapter,
                step_budget_mode=cfg.get('step_budget_mode', 'epoch'),
                target_epochs=float(cfg.get('target_epochs', 1.25)),
                resolved_max_steps=resolved_max_steps,
                optimizer_state_resumed=False, offline_warmup=False, config=cfg,
                detector_trained=False, allowance_sha256=self.budget.signature,
                host_resources_start=host_resource_snapshot())
            (out/'manifest.json').write_text(canonical(manifest))
            (out/'round_manifest.json').write_text(canonical(manifest))
            updater = self
            parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad and 'lora_B' in n]
            step_logs = []

            class Audit(TrainerCallback):
                def on_step_begin(self, args, state, control, **kwargs):
                    updater.budget.consume('updates')

                def on_pre_optimizer_step(self, args, state, control, **kwargs):
                    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                    if not grads or not all(torch.isfinite(g).all() for g in grads):
                        raise RuntimeError('Missing/nonfinite LoRA gradients')
                    self.grad_norm = float(math.sqrt(sum(float(g.detach().float().pow(2).sum()) for g in grads)))
                    if not math.isfinite(self.grad_norm):
                        raise RuntimeError('Nonfinite gradient norm')
                    self.checked = [(n, p) for n, p in parameters
                                    if p.grad is not None and torch.count_nonzero(p.grad)][:2]
                    self.before = {n:p.detach().float().cpu().clone() for n,p in self.checked}

                def on_step_end(self, args, state, control, **kwargs):
                    changes = {n:float((p.detach().float().cpu()-self.before[n]).abs().max()) for n,p in self.checked}
                    if not any(changes.values()) or not all(torch.isfinite(p).all() for _,p in self.checked):
                        raise RuntimeError('No finite LoRA parameter update')
                    gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
                    row = dict(step=state.global_step, grad_norm=self.grad_norm, changes=changes,
                               gpu_peak_mem_mb=gpu_peak_mb, host_resources=host_resource_snapshot())
                    (out/f'optimizer_{state.global_step}.json').write_text(canonical(row))

                def on_log(self, args, state, control, logs=None, **kwargs):
                    if logs and 'loss' in logs and not math.isfinite(logs['loss']):
                        raise RuntimeError('Nonfinite CE loss')
                    if logs:
                        entry = dict(step=state.global_step, **logs)
                        step_logs.append(entry)
                        with (out/'train_metrics.jsonl').open('a') as handle:
                            handle.write(canonical(entry) + '\n')

            dataset = list(usable_examples)

            def collate(rows):
                if len(rows) != 1:
                    raise ValueError('First bounded trainer uses one example per microbatch')
                return encode_supervision(processor, rows[0], max_prompt, max_completion)

            args = TrainingArguments(output_dir=str(out/'checkpoints'), max_steps=resolved_max_steps,
                per_device_train_batch_size=1, gradient_accumulation_steps=grad_accum,
                learning_rate=cfg['learning_rate'], bf16=True,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
                optim='adamw_torch', report_to='none', logging_steps=1, logging_nan_inf_filter=False,
                save_strategy=cfg.get('save_strategy', 'steps'), save_steps=1, save_total_limit=None,
                remove_unused_columns=False, dataloader_num_workers=0,
                dataloader_pin_memory=False, seed=cfg['seed'])
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            class FiniteLossTrainer(Trainer):
                def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                    value = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
                    loss = value[0] if return_outputs else value
                    if not torch.isfinite(loss).all():
                        raise RuntimeError('Nonfinite masked teacher loss before backward')
                    return value

            trainer = FiniteLossTrainer(model=model, args=args, train_dataset=dataset, data_collator=collate,
                              processing_class=processor, callbacks=[Audit()])
            trainer.train()
            adapter = out/'final'
            trainer.save_model(str(adapter))
            gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
            result = dict(status='exported', adapter=str(adapter), updates=trainer.state.global_step,
                          fresh_lora_from_s0=not resume_adapter,
                          resolved_max_steps=resolved_max_steps,
                          objective='masked_teacher_cross_entropy', effectiveness_claim=False,
                          usable_examples=len(usable_examples), rejected_examples=len(rejected),
                          max_seq_len_observed=max(seq_lengths) if seq_lengths else 0,
                          gpu_peak_mem_mb=gpu_peak_mb,
                          host_resources_end=host_resource_snapshot(),
                          train_logs=step_logs,
                          adapter_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in adapter.iterdir() if p.is_file()})
            (out/'result.json').write_text(canonical(result))
            del trainer
            return result
        except BaseException:
            (out/'first_failure.txt').write_text(traceback.format_exc())
            raise
        finally:
            if 'trainer' in locals():
                del trainer
            if model is not None:
                del model
            if 'base' in locals():
                del base
            import gc
            gc.collect()
            torch.cuda.empty_cache()
