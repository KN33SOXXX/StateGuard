"""CPU unit diagnostics only. Tiny random model is not the GUI student or an efficacy test."""
import json

import pytest


def test_masked_ce_lora_update_export_reload_cpu(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from stateguard.dagger.training import target_labels
    from stateguard.dagger.policy import verify_adapter_tensors

    torch.set_num_threads(1)
    torch.manual_seed(3)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(16, 8)
            self.proj = torch.nn.Linear(8, 16)

        def forward(self, input_ids):
            return self.proj(self.embedding(input_ids))

    base = Tiny()
    base_weights = {k:v.detach().clone() for k,v in base.state_dict().items()}
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['proj'], bias='none'))
    before = {k:v.detach().clone() for k,v in get_peft_model_state_dict(model).items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    ids = torch.tensor([[1, 2, 3, 8, 9, 10]])
    labels = torch.tensor([target_labels([1, 2, 3], [8, 9, 10])])
    logits = model(ids)
    logits.retain_grad()
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 16), labels[:, 1:].reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, :2]) == 0
    assert torch.count_nonzero(logits.grad[:, 2:5]) > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    after = get_peft_model_state_dict(model)
    assert any(not torch.equal(before[k], after[k]) for k in before)
    assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    model.eval()
    with torch.inference_mode():
        expected = model(ids)
    path = tmp_path/'tiny_cpu_adapter'
    model.save_pretrained(path)
    next_base = Tiny()
    next_base.load_state_dict(base_weights)
    reloaded = PeftModel.from_pretrained(next_base, path, is_trainable=False).eval()
    verify_adapter_tensors(reloaded, path)
    with torch.inference_mode():
        actual = reloaded(ids)
    assert torch.equal(expected, actual)
    assert (path/'adapter_model.safetensors').is_file()
    (tmp_path/'diagnostic.json').write_text(json.dumps(dict(kind='tiny_random_cpu_unit_test',
        loss=loss.item(), finite_gradient=True, changed_lora=True, exact_reload=True,
        qwen_training_executed=False, gui_action_quality_measured=False)))
