"""Offline coverage of the Full MAS worker. The actual SDK test uses only MockTransport."""
from contextlib import contextmanager
from importlib import import_module
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import full_mas_sampling as sampling
import full_mas_task as worker


class MemoryJournal:
    def __init__(self):
        self.text = ""

    @contextmanager
    def open(self,*args,**kwargs):
        stream = io.StringIO()
        try:
            yield stream
        finally:
            self.text = stream.getvalue()


class WorkerContract(unittest.TestCase):
    def test_registered_identity_and_exclusive_peers(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid = "a"*32
            d = Path(tmp)/aid
            d.mkdir()
            task = {"id":"task","domain":"os"}
            args = SimpleNamespace(attempt_id=aid, attempt_number=1, batch=1,
                                   controller_commit="b"*40,published_commit=worker.PUBLISHED)
            meta=worker.registration(args,task,d)
            worker.write(d/"attempt.json", dict(meta,peer_attempt_ids=[aid,"c"*32]))
            self.assertEqual(worker.registration(args,task,d)["peer_attempt_ids"], [aid,"c"*32])
            for invalid in [dict(meta,status="running"),dict(meta,domain="gimp"),dict(meta,peer_attempt_ids=[aid,aid])]:
                worker.write(d/"attempt.json",invalid)
                with self.assertRaises(sampling.Boundary):
                    worker.registration(args,task,d)

    def test_racing_peer_removal_preserves_original_inventory_checks(self):
        client, guard = Mock(), Mock()
        guard.baseline.return_value = ({'original'}, {'original'})
        client.containers.list.return_value = [SimpleNamespace(id='original',status='running')]
        worker.inventory(client,guard,["worker","peer"])
        client.containers.list.assert_called_once_with(all=True,ignore_removed=True)
        guard.split_inventory.assert_called_once_with(client.containers.list.return_value,
                                                     guard.baseline.return_value,{"worker","peer"})
        guard.split_inventory.side_effect = sampling.Boundary("missing protected original")
        with self.assertRaises(sampling.Boundary):
            worker.inventory(client,guard,["worker","peer"])

    def test_wire_preserves_native_cap_and_rejects_drift(self):
        url = SimpleNamespace(scheme="http",host="127.0.0.1",port=8112,path="/v1/chat/completions")
        intent=sampling.request_settings(8112,"feasibility",dict(model=sampling.MODELS[8112],max_tokens=6144))
        body={k:intent[k] for k in ("model","temperature","top_p","max_tokens","seed")}
        body.update(chat_template_kwargs={"enable_thinking":False})
        encode=lambda x:json.dumps(x).encode()
        self.assertEqual(sampling.verify_body(intent,"POST",url,encode(body))["max_tokens"],6144)
        for delta in [dict(seed=True),dict(max_tokens=15000),dict(chat_template_kwargs={"enable_thinking":True})]:
            with self.assertRaises(sampling.Boundary):
                sampling.verify_body(intent,"POST",url,encode(dict(body,**delta)))

    def test_prevents_unmetered_and_external_sockets(self):
        with self.assertRaises(sampling.Boundary):
            worker.enforce_network("socket.getaddrinfo",("127.0.0.1",8112))
        with self.assertRaises(sampling.Boundary):
            worker.enforce_network("socket.getaddrinfo",("external.invalid",443))
        worker.enforce_network("socket.getaddrinfo",("localhost",5000))

    def test_native_score_distinguishes_missing_zero_partial_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"result.txt"
            self.assertIsNone(worker.native_score(target))
            for value in (0, 0.25, 1):
                target.write_text(str(value))
                self.assertEqual(worker.native_score(target),value)
            for value in ("nan","2","invalid"):
                target.write_text(value)
                with self.assertRaises(sampling.Boundary):
                    worker.native_score(target)

    def test_recorded_profile_uses_native_roles(self):
        info=worker.locked_profile()
        for port,model in sampling.MODELS.items():
            s=info["service_sampling"][str(port)]
            self.assertEqual((s["model"],s["seed"],s["enable_thinking"]),(model,0,False))
            caps={r["role"]:r["parameters"]["max_tokens"] for r in s["role_variants"]}
            self.assertEqual(caps["mm_agents.structagent.core.planner.planner._planner_call_once"],2000)
            self.assertEqual(caps["mm_agents.structagent.core.verifier.low_level_verify.verify_actor_turn"],700)


def sdk_fixture():
    """Use installed native role code and SDK with two in-memory transports and journals."""
    from openai import OpenAI
    import openai
    from mm_agents.structagent.attribution.feasibility_verdict import feasibility_verdict
    from mm_agents.structagent.core.actor.decomposer_actor import _call_decomposer
    from mm_agents.structagent.utils.llm_client import LLMClient
    import native_http_meter as meter

    usage,sample=MemoryJournal(),MemoryJournal()
    def forbid_socket(event,args):
        if event in {"socket.connect","socket.sendto","socket.getaddrinfo"}:
            raise AssertionError("Offline SDK test attempted a network operation")
    # This integration check runs in its own test process.
    sys.addaudithook(forbid_socket)
    with OpenAI(api_key="EMPTY",base_url="http://127.0.0.1:8110/v1") as probe:
        transport,={cl.__module__.split(".")[0] for cl in type(probe._client).__mro__ if cl.__name__=="Client"}
    http=import_module(transport)
    def response(request):
        payload=json.loads(request.content)
        assert payload["seed"]==0 and payload["chat_template_kwargs"]["enable_thinking"] is False
        return http.Response(200,json={"id":"fixture","object":"chat.completion","created":0,
                   "model":payload["model"],"choices":[{"index":0,"message":{"role":"assistant",
                   "content":"VERDICT: CONTINUE\nREASON: fixture"},"finish_reason":"stop"}],
                   "usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}})
    def mock_client(*args,**kwargs):
        return OpenAI(*args,**dict(kwargs,max_retries=0,http_client=http.Client(transport=http.MockTransport(response))))
    original_open=Path.open
    def open_journal(self,*args,**kwargs):
        if self.name=="in-memory-native-usage":
            return usage.open(*args,**kwargs)
        return original_open(self,*args,**kwargs)
    env=dict(FUSION_LOCAL_ONLY="1",FUSION_REMOTE_ONLY="0",QWEN35_THINKING="0",
             VLLM_QWEN35_VL_URL="http://127.0.0.1:8110/v1",VLLM_QWEN35_27B_URL="http://127.0.0.1:8112/v1")
    with patch.dict(os.environ,env),patch.object(Path,"open",open_journal), \
            patch.object(openai,"OpenAI",mock_client), meter.meter_native_http(Path("in-memory-native-usage"),"fixture"), \
            sampling.lock_sampling(sample,LLMClient):
        with mock_client(base_url=env["VLLM_QWEN35_VL_URL"],api_key="EMPTY") as client:
            _call_decomposer(client=client,model=sampling.MODELS[8110],system_prompt="offline",
                             subgoal="fixture",screenshot_b64="",user_instruction="fixture",actor_history=[])
        llm=LLMClient()
        llm.temperature,llm.top_p,llm.max_tokens=0,0.9,1500
        verdict,_=feasibility_verdict(llm.call_llm,"vllm_qwen35-27b","offline","fixture")
        assert verdict=="CONTINUE"
    rows=[json.loads(s) for s in sample.text.splitlines()]
    events=[json.loads(s) for s in usage.text.splitlines()]
    assert [(r["port"],r["max_tokens"],r["role"].split(".")[-1]) for r in rows] == [
        (8110,1024,"_call_decomposer"),(8112,6144,"feasibility_verdict")]
    assert [e["event"] for e in events]==["start","end"]*2
    assert all(e["usage"]==dict(prompt_tokens=3,completion_tokens=1) for e in events if e["event"]=="end")
    return dict(sdk=openai.__version__,transport=transport,model_wires=rows,usage_events=len(events),live_requests=0)


if __name__ == "__main__":
    if sys.argv[1:]==["--native-sdk-only"]:
        print(json.dumps(sdk_fixture(),allow_nan=False))
    else:
        unittest.main()
