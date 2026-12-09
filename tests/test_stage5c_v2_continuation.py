import pytest

from stage4_collect_guard import GuidedQuota, Stop, remaining_reservations
from stage5b1_collect import PILOT_IDS


def test_reserved_pilot_cost_is_carried_into_both_quotas(tmp_path):
    tasks = [*PILOT_IDS,'remaining']
    c = dict(ledger=str(tmp_path/'wire.jsonl'), task_ids=tasks, teacher_http_total=2400,
             teacher_http_per_task=55, teacher_queries_total=324, teacher_http_fair_floor=44,
             early_step_query_cap=3,limits=dict(decisions=20,teacher_queries=6),
             inherited_pilot=dict(task_ids=list(PILOT_IDS),logical_queries_reserved=36,teacher_http_reserved=138))
    quota = GuidedQuota(c,tmp_path/'attempts/remaining/attempt')
    assert quota.physical()['total_limit']==2262
    assert quota.logical(6)['total_limit']==288
    assert quota.physical()['completed']==set(PILOT_IDS)
    assert remaining_reservations([], 'remaining', **quota.physical())==55
    with pytest.raises(Stop):
        GuidedQuota(c,tmp_path/'attempts'/PILOT_IDS[0]/'attempt')
