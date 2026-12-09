from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from scripts.stage4_collect_guard import reserve
from scripts.stage5c_gate import click_counts, pilot_checks
from stateguard.dagger.geometry import boxes_path


def test_pilot_thresholds_charge_missing_decisions_and_all_raw_keyboard_intents():
    good = Counter(landed_decisions=10,positive_decisions=4,raw_keys=20,failed_keys=1,op_press=1,
                   steady_calls=4,steady_ms=7200,logical_queries=36,physical_calls=288,unscored=1)
    assert all(pilot_checks(good,3999).values())
    for change,gate in [
            ({'unknown_decisions':1},'takeover_progress'),({'positive_decisions':3},'takeover_progress'),
            ({'raw_keys':19},'keyboard_compilation'),({'op_press':0},'keyboard_compilation'),
            ({'missing_actor_evidence':1},'keyboard_compilation'),({'steady_ms':7201},'efficiency'),
            ({'logical_queries':35},'efficiency'),({'slow_tasks':1},'efficiency')]:
        assert not pilot_checks(Counter(dict(good,**change)),3999)[gate]
    assert not pilot_checks(good,4000)['efficiency']


def test_retry_and_two_workers_share_last_pilot_transport_slot(tmp_path):
    path = tmp_path/'ledger.jsonl'
    pilot = list('abcdef')
    args = dict(task_ids=pilot+['g'],task_limit=55,total_limit=2400,pilot_ids=pilot,pilot_limit=300)
    path.write_text(''.join(json.dumps(dict(task_id=t))+'\n' for t in pilot for _ in range(49 if t=='a' else 50)))
    def worker(t):
        try:
            reserve(path,t,'retry',**args)
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(worker,['a','b']))==1
    assert not worker('c') and worker('g')


def test_click_measured_against_same_sequence_and_native_half_open_rectangle(tmp_path):
    image = tmp_path/'observation_00003.png'
    obs = dict(sequence=3,image=str(image),image_sha256='test')
    side = boxes_path(image)
    side.parent.mkdir()
    side.write_text(json.dumps(dict(sequence=3,image_sha256='test',status='observed',
                                    boxes=[dict(role='button',bbox=[3,6,9,12])])))
    ops = [dict(op='click',x=3,y=6),dict(op='double_click',x=9,y=7)]
    assert click_counts(ops,obs)==Counter(clicks=2,click_hits=1)
