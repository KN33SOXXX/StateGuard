"""One input builder for rollout and teacher-CE replay; no teacher context."""
from __future__ import annotations

import base64
from copy import deepcopy
import json
from pathlib import Path
from urllib.parse import urlparse
import urllib.request

from .actions import action_prompt, action_schema, classify_action
from .contracts import Observation, Snapshot


class ExceedsMaxSeqLenError(ValueError):
    """Raised when a multimodal prompt exceeds max_prompt_length without silent truncation."""


class TeacherEndpointForbiddenError(RuntimeError, ValueError):
    """Raised if independent student inference attempts to contact teacher port 8112."""


def verify_adapter_tensors(model, adapter):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    saved = load_file(Path(adapter)/'adapter_model.safetensors')
    loaded = get_peft_model_state_dict(model)
    if set(saved) != set(loaded) or not all(torch.equal(saved[k], loaded[k].detach().cpu().to(saved[k].dtype)) for k in saved):
        raise ValueError('Reloaded adapter tensors differ from export')


def student_messages(snapshot: Snapshot, *, history_limit: int = 8, display_history=None):
    data = snapshot.data()
    allowed = {'task_id', 'instruction', 'domain', 'scope', 'observation', 'actual_history',
               'student_memory', 'progress_alert', 'round_id', 'student_version', 'split'}
    if set(data) != allowed:
        raise ValueError('Non-public or unknown snapshot fields')
    observation = Observation(**data['observation'])
    observation.verify()
    for event in data['actual_history']:
        if set(event) - {'event', 'decision', 'executed_by', 'status', 'after_ref', 'observation_sequence'}:
            raise ValueError('History contains label or audit fields')
        if event['observation_sequence'] > observation.sequence:
            raise ValueError('Future observation in actual history')
    messages = action_prompt(data['instruction'], [], data['domain'])
    messages[0]['content'] += (' Use hotkey with separate key names for combinations, never press("ctrl+a"). '
        'Use current screenshot evidence to locate controls. A recovery alert is not proof of failure. '
        'PROBE obtains a fresh public observation. FINISH is a claim, not a reward.')
    events = data['actual_history'] if display_history is None else display_history
    hist = events[-history_limit:] if history_limit > 0 else []
    messages[1]['content'] += ('\nPublic controls:\n' + observation.controls[:6000] +
        '\nActual history:\n' + json.dumps(hist) +
        '\nOwn memory:\n' + json.dumps(data['student_memory']) +
        '\nExisting recovery feedback:\n' + json.dumps(data['progress_alert']))
    return messages


def encode_snapshot(processor, snapshot, max_prompt_length=8192):
    from PIL import Image
    row = snapshot.data()
    with Image.open(row['observation']['image']) as source:
        if source.size != (1920, 1080):
            raise ValueError('Native 1920x1080 image required; no coordinate conversion')
        image = source.convert('RGB')
    last_len = None
    for history_limit in (8, 4, 2, 0):
        messages = deepcopy(student_messages(snapshot, history_limit=history_limit))
        text = messages[-1]['content']
        messages[-1]['content'] = [dict(type='image', image=image), dict(type='text', text=text)]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors='pt')
        if 'pixel_values' not in inputs:
            raise ValueError('Processor dropped the observation')
        last_len = int(inputs['input_ids'].shape[-1])
        if last_len <= max_prompt_length:
            return inputs
        if not row['actual_history']:
            break
    raise ExceedsMaxSeqLenError(
        f'exceeds_max_seq_len: prompt_tokens={last_len} > max_prompt_length={max_prompt_length}; no silent truncation')


class HFStudent:
    """Local inference only; contains no MAS imports, endpoints or evaluator."""
    def __init__(self, model_path, adapter=None, *, max_prompt_length=8192, max_new_tokens=512):
        import os
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in {'3', '4', '5', '6'}:
            raise ValueError('Independent inference must use one authorized GPU3-6')
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, padding_side='left')
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True, device_map={'': 0})
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=False)
            verify_adapter_tensors(self.model, adapter)
        self.model.eval().requires_grad_(False)
        self.max_prompt_length, self.max_new_tokens = max_prompt_length, max_new_tokens
        import xgrammar as xgr
        tokenizer = self.processor.tokenizer
        self.special = dict(eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        info = xgr.TokenizerInfo.from_huggingface(tokenizer,
            vocab_size=self.model.config.get_text_config().vocab_size)
        if info.stop_token_ids != [self.special['eos_token_id']]:
            raise ValueError('EOS/grammar mismatch')
        self.grammar = xgr.GrammarCompiler(info).compile_json_schema(
            json.dumps(action_schema()), any_whitespace=False, separators=(',', ':'))

    def generate(self, snapshot):
        import torch
        from xgrammar.contrib.hf import LogitsProcessor
        inputs = encode_snapshot(self.processor, snapshot, self.max_prompt_length).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                use_cache=True, logits_processor=[LogitsProcessor(self.grammar)], **self.special)
        ids = output[0, inputs['input_ids'].shape[1]:].tolist()
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        terminated = bool(ids and ids[-1] == self.special['eos_token_id'])
        return dict(**classify_action(text, terminated), text=text, token_ids=ids,
            usage=dict(prompt_tokens=inputs['input_ids'].shape[1], completion_tokens=len(ids)),
            terminated=terminated)

    def close(self):
        import torch
        del self.model
        torch.cuda.empty_cache()


class VLLMStudent:
    """Independent vLLM student client (S0 @ 8110 or isolated S_k @ GPU4:8114). Never calls 8112."""
    def __init__(self, base_url, model_name, *, max_prompt_length=8192, max_new_tokens=512, timeout=120):
        parsed = urlparse(base_url)
        if parsed.hostname not in {'127.0.0.1', 'localhost'}:
            raise TeacherEndpointForbiddenError(f'Only local student vLLM endpoints allowed: {base_url}')
        if parsed.port == 8112:
            raise TeacherEndpointForbiddenError('Teacher endpoint 8112 is strictly forbidden for independent student')
        self.base_url = base_url.rstrip('/')
        self.model_name = model_name
        self.max_prompt_length = max_prompt_length
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout

    def generate(self, snapshot):
        from PIL import Image
        row = snapshot.data()
        img_path = Path(row['observation']['image'])
        with Image.open(img_path) as source:
            if source.size != (1920, 1080):
                raise ValueError('Native 1920x1080 image required; no coordinate conversion')
        b64 = base64.b64encode(img_path.read_bytes()).decode('ascii')
        messages = deepcopy(student_messages(snapshot, history_limit=8))
        text_prompt = messages[-1]['content']
        messages[-1]['content'] = [
            dict(type='image_url', image_url=dict(url='data:image/png;base64,' + b64)),
            dict(type='text', text=text_prompt),
        ]
        payload = dict(
            model=self.model_name,
            messages=messages,
            temperature=0.0,
            max_tokens=self.max_new_tokens,
            chat_template_kwargs=dict(enable_thinking=False),
            response_format=dict(
                type='json_schema',
                json_schema=dict(name='dagger_action', strict=True, schema=action_schema()),
            ),
        )
        req = urllib.request.Request(
            self.base_url + '/chat/completions',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = json.loads(resp.read().decode('utf-8'))
        choice = raw['choices'][0]
        text = choice['message']['content'] or ''
        terminated = choice.get('finish_reason') == 'stop'
        usage_raw = raw.get('usage') or {}
        usage = (dict(prompt_tokens=int(usage_raw['prompt_tokens']),
                      completion_tokens=int(usage_raw['completion_tokens']))
                 if 'prompt_tokens' in usage_raw and 'completion_tokens' in usage_raw else None)
        if usage and usage['prompt_tokens'] > self.max_prompt_length:
            raise ExceedsMaxSeqLenError(
                f'exceeds_max_seq_len: prompt_tokens={usage["prompt_tokens"]} > max_prompt_length={self.max_prompt_length}')
        return dict(**classify_action(text, terminated), text=text, usage=usage, terminated=terminated)

    def close(self):
        return None
