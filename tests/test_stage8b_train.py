import math

import pytest
from stage8b_train import check_budget, training_config
from stateguard.dagger.training import fresh_training_config, compute_training_steps


@pytest.mark.parametrize("n,steps", [(71, 12), (168, 27), (212, 34), (260, 42), (288, 45), (420, 45)])
def test_clipped_recipe(n, steps):
    cfg = training_config(fresh_training_config, n, "base")
    assert compute_training_steps(n, cfg) == steps
    assert cfg["learning_rate"] == 1.2e-5 and cfg["weight_decay"] == .01
    assert cfg["lora_dropout"] == .05 and not cfg["resume_from_previous_adapter"]
    warm = cfg["warmup_steps"]
    assert warm == math.ceil(.15 * steps)
    rows = [dict(step=i+1, examples_in_update=min(8,n-8*(i % math.ceil(n/8))),
                 learning_rate_used=1.2e-5*(i/warm if i<warm else
                 .5*(1 + math.cos(math.pi*(i-warm)/(steps-warm))))) for i in range(steps)]
    ids = (list(range(1,n+1))*2)[:sum(r["examples_in_update"] for r in rows)]
    assert check_budget(n, rows, ids) == pytest.approx(steps*6e-6)
    with pytest.raises(ValueError):
        check_budget(n, rows, [1]*len(ids))
    rows[0]["learning_rate_used"] = 1e-5
    with pytest.raises(ValueError):
        check_budget(n, rows, ids)
