import pytest
from scripts.stage8b_train import training_config, check_budget, recovery_weight, weighted_loss
from stateguard.dagger.training import fresh_training_config, compute_training_steps


@pytest.mark.parametrize("n,steps", [(50, 9), (168, 27), (212, 34), (260, 36), (300, 36)])
def test_v2_training_cap(n, steps):
    cfg = training_config(fresh_training_config, n, "base", v2=True)
    assert compute_training_steps(n, cfg) == steps
    with pytest.raises(ValueError):
        check_budget(n, [{}]*(steps+1), [], v2=True)


def test_weight_at_switch_only_and_before_backward():
    import torch
    m = dict(source='oec', alert=True, controller='teacher', decision_idx=3, model_switch_idx=3, loss_weight=2)
    w = recovery_weight(m, 'ACT')
    x = torch.tensor(3., requires_grad=True)
    fn = weighted_loss(lambda outputs=False: (x**2, 'aux') if outputs else x**2, w)
    fn().backward()
    assert x.grad.item() == 12 and fn(True) == (18, 'aux')
    for key, value in [('source', 'native'), ('alert', False), ('controller', 'student'),
                       ('decision_idx', 4), ('loss_weight', True)]:
        with pytest.raises(ValueError):
            recovery_weight(dict(m, **{key:value}), 'ACT')
    assert recovery_weight(dict(m, loss_weight=1), 'FINISH') == 1
    assert weighted_loss(lambda: 3, 1)() == 3
