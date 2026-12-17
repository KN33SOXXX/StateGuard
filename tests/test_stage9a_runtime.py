"""Network-free tests of the integration with the actual S0 runtime."""
from pathlib import Path
import json
import tempfile
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
with patch.object(sys,"path",[str(SCRIPTS),*sys.path]):
    from stage9a_runtime import resample_body, routed_run, Session
    from stage9a_probe import gate
    from stateguard.dagger import collector

def results(full,tokens):
    return {str(i):dict(true_full=int(i<full),tokens_8112=tokens) for i in range(10)}


class Runtime(unittest.TestCase):
    def test_floor_overrides_cost(self):
        self.assertFalse(gate(results(6,0),results(4,1),results(1,10))['passed'])

    def test_no_advantage(self):
        self.assertFalse(gate(results(3,0),results(5,8),results(5,8))['passed'])

    def test_equal_score_fewer_tokens(self):
        v=gate(results(3,0),results(5,7),results(5,8))
        self.assertTrue(v['passed'])
        self.assertFalse(v['run_active'])

    def test_strict_either(self):
        self.assertTrue(gate(results(4,0),results(6,100),results(5,1))['run_active'])

    def test_immutable_base(self):
        req=dict(messages=[dict(role="system",content="base"),dict(role="user",content=[dict(type="image_url")])],
                 temperature=0,top_p=1,seed=0)
        self.assertIs(resample_body(req,None),req)
        tuned=resample_body(req,("\n[ACTIVE_ESCAPE] test",.4,.95,13))
        self.assertEqual(tuned["messages"][0]["content"],"base")
        self.assertEqual(tuned["messages"][1]["content"][-1]["type"],"text")
        self.assertEqual((tuned["temperature"],tuned["top_p"],tuned["seed"]),(.4,.95,13))

    def test_late_hybrid_binding(self):
        run=routed_run(collector.Collector.run,None)
        with patch.object(collector,"parse_action",return_value={"mode":"ACT"}) as fn,patch.object(
                collector,"action_code",return_value="office_tool"):
            self.assertEqual(run.__globals__["parse_action"]("input")["mode"],"ACT")
            fn.assert_called_once_with("input")
            self.assertEqual(run.__globals__["action_code"]({}),"office_tool")

    def test_periodic_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            from stateguard.dagger.contracts import Observation
            import hashlib
            root=Path(directory)
            shot=root/"view"
            shot.write_bytes(b"frame")
            seq=iter(range(100))
            obs=lambda:Observation(next(seq),str(shot),hashlib.sha256(b"frame").hexdigest(),"")
            audit=[]
            session=Session(SimpleNamespace(append=lambda f,o:audit.append(o)),root,root,
                            dict(arm='Periodic-Route',cohort='added'),dict(task_id='x',spent_bursts=0))
            seen=[]
            def generate(s):
                seen.append(s.data())
                return dict(valid_schema=True, decision=dict(mode="FINISH" if len(seen)==5 else "PROBE", actions=[]))
            def rescue(method,**kw):
                self.assertEqual(method,'route_native')
                return dict(attempts=1,done=False,failed=False,exhausted=False,ops=['click'])
            ctrl=Mock()
            ctrl.record_probe.return_value=None
            env=SimpleNamespace(observe=obs,budget=Mock(),worker=SimpleNamespace(request=rescue),
                                close=Mock(), finish=lambda:dict(status='native_scored',native_score=1))
            col=collector.Collector(SimpleNamespace(generate=generate),env,ctrl,
                 collector.Limits(decisions=25,environment_attempts=30,teacher_queries=0,seconds=1200),
                 root/"episode",mode="eval")
            run=routed_run(collector.Collector.run,session)
            with patch.object(collector,"parse_action",json.loads), patch(
                    'stateguard.dagger.public_progress.masked_visual_progress',return_value={"visual_progress":True}):
                _,result=run(col,dict(id='x',instruction='task',domain='os',split='test'),episode_id="example")
            self.assertEqual([x["system"] for x in audit],[1,1,1,1,2,2,2,1])
            self.assertEqual(result['native_score'],1)
            self.assertEqual(result['cost']['environment_attempts'],3)
            self.assertIn('[RECOVERY_HANDOFF]',seen[-1]['actual_history'][-1]['status'])
            self.assertIsNone(seen[-1]['progress_alert'])
