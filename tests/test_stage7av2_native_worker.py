"""Training registration and physical accounting use no running services."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest

from scripts import stage7av2_native_worker as worker


def test_roster_covers_new_train_without_test_tasks():
    train=worker.manifest("train")
    groups=worker.batches(train)
    assert [len(g) for g in groups]==[2,10,10,10,10,10,2]
    assert train[groups[0][0]]["domain"]=="os"
    assert train[groups[0][1]]["domain"] in ("libreoffice_calc","libreoffice_impress")
    assert {t for g in groups for t in g}==set(train)
    assert not set(train)&worker.manifest("test").keys()


def test_atomic_reservations_survive_reopen_and_concurrent_last_ticket(tmp_path):
    ledger=tmp_path/"reservations"
    def reserve(i):
        try:
            return worker.reserve(ledger,"a",str(i),uuid4().hex,cap=2)
        except worker.sampling.Boundary:
            return None
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(reserve,range(5)))
    assert sorted(r for r in results if r)==[1,2]
    assert results.count(None)==3
    assert reserve(7) is None
    records=[json.loads(line) for line in ledger.read_text().splitlines()]
    assert [r["ticket"] for r in records]==[1,2] and len({r["call_id"] for r in records})==2


def test_quota_is_after_validation_and_before_metered_physical_send(tmp_path):
    meter=SimpleNamespace(uuid4=uuid4)
    url=SimpleNamespace(port=8112,host="127.0.0.1",scheme="http",path="/v1/chat/completions")
    intent=dict(port=8112,role="test",model="Qwen/Qwen3.5-27B",temperature=0.0,top_p=.9,max_tokens=256,seed=0,enable_thinking=False)
    payload={k:intent[k] for k in ("model","temperature","top_p","max_tokens","seed")}
    raw=json.dumps(dict(payload,chat_template_kwargs={"enable_thinking":False})).encode()
    with worker.teacher_allowance(tmp_path,"a",meter):
        with pytest.raises(worker.sampling.Boundary):
            worker.sampling.verify_body(intent,"GET",url,raw)
        assert not (tmp_path/"teacher_reservations.jsonl").exists()
        row=worker.sampling.verify_body(intent,"POST",url,raw)
        token=worker.sampling.WIRE.set(SimpleNamespace(url=url))
        try:
            assert meter.uuid4().hex==row["teacher_call_id"]
            with pytest.raises(worker.sampling.Boundary):
                meter.uuid4()
        finally:
            worker.sampling.WIRE.reset(token)
        assert json.loads((tmp_path/"teacher_reservations.jsonl").read_text())["call_id"]==row["teacher_call_id"]
    assert meter.uuid4 is uuid4


def test_retry_requires_unscored_first_and_known_attempt_ownership(tmp_path):
    task={"id":"x","domain":"os"}
    head="9"*40
    def create(n):
        aid=str(n)*32
        path=tmp_path/aid
        path.mkdir()
        data=dict(task_id="x",domain="os",attempt_id=aid,attempt_number=n,logical_batch=0,
                  run_commit=head,train_manifest_sha256=worker.DIGESTS["train"],
                  status="queued",started_unix=None,peer_attempt_ids=[aid])
        (path/"attempt.json").write_text(json.dumps(data))
        args=SimpleNamespace(attempt_id=aid,attempt_number=n,batch=0,controller_commit=head)
        return args,path,data
    a,first,data=create(1)
    assert worker.registration(a,task,first)==data
    a,path,expected=create(2)
    with pytest.raises(worker.sampling.Boundary):
        worker.registration(a,task,path)
    data.update(status="unscored",native_score=None,baseline_preserved=True)
    (first/"attempt.json").write_text(json.dumps(data))
    assert worker.registration(a,task,path)==expected
    data.update(status="scored",native_score=0)
    (first/"attempt.json").write_text(json.dumps(data))
    with pytest.raises(worker.sampling.Boundary):
        worker.registration(a,task,path)
