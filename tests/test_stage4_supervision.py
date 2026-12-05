import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import stage4_supervision as s
import stage4_vllm as serving
from stage4_runtime import check_resources

def verify(ids, labels, grid=(1,2,4), limit=8192):
    return s.verify_sequence(ids,labels,[18,19],image_id=12,start_id=11,end_id=13,
                             grid=grid,merge_size=2,max_length=limit)

def test_exact_vision_prompt_action_eos_boundaries():
    ids=[1,11,12,12,13,9,18,19]
    labels=[-100]*6+[18,19]
    assert verify(ids,labels)["image_tokens"]==2
    for index in range(6):
        leak=labels.copy();leak[index]=ids[index]
        with pytest.raises(ValueError):
            verify(ids,leak)
    with pytest.raises(ValueError,match="length"):
        verify(ids,labels,limit=7)
    with pytest.raises(ValueError,match="placeholder"):
        verify(ids[:3]+ids[4:],labels[1:])
    with pytest.raises(ValueError,match="screenshot span"):
        verify([1,11,12,9,12,13,18,19],labels)
    with pytest.raises(ValueError,match="only supervised"):
        verify(ids,labels[:-1]+[88])

def test_private_label_and_future_fields_cannot_be_nested_in_history():
    s.reject_private_fields({"actual_history":[{"decision":{"actions":[]}}]})
    for name in ("teacher_action","teacher_target","teacher_query","post_action_signal"):
        with pytest.raises(ValueError,match="Private field"):
            s.reject_private_fields({"student_memory":{"nested":[{name:True}]}})

def test_official_control_key_remains_clock_stripped_when_control_tree_is_empty():
    def row(image):
        return {"student_input":{"task_id":"t","observation":{"controls":"","image_sha256":image}},
                "target":{"mode":"PROBE","actions":[]}}
    assert s.official_cluster_key(row("one"))==s.official_cluster_key(row("two"))

def test_named_manifest_requires_train_and_unique_ids(tmp_path):
    path=tmp_path/"manifest.json"
    for split,ids,valid in [("train",["a"],True),("test",["a"],False),("train",["a","a"],False)]:
        path.write_text(json.dumps(dict(split=split,task_ids=ids,tasks=[dict(split=split,id=i) for i in ids])))
        if valid: assert s.train_ids(path)==ids
        else:
            with pytest.raises(ValueError):s.train_ids(path)

def test_native_and_merged_8114_registry_match_exact_weights(tmp_path):
    native=serving.launch_argv(tmp_path/"base",tmp_path/"adapter")
    assert native[native.index("--host")+1]=="127.0.0.1" and native[native.index("--port")+1]=="8114"
    assert native[native.index("--lora-modules")+1]=="stage4-student="+str(tmp_path/"adapter")
    assert "--enable-lora" not in serving.launch_argv(tmp_path/"merged")
    for mode in (True,False):
        card={"id":serving.NAME,"root":str(tmp_path),"parent":"stage4-base" if mode else None}
        assert serving.assert_model_card({"data":[card]},tmp_path,mode)["root"]==str(tmp_path)
        with pytest.raises(ValueError):
            serving.assert_model_card({"data":[card]},tmp_path/"stale",mode)

def test_gpu_boundaries_are_phase_specific():
    gpu={i:0 for i in range(3,8)}
    row=dict(root_free_bytes=7*2**30,ram_available_bytes=30*2**30,gpu_memory_mib=gpu)
    check_resources(row)
    gpu[3]=16000
    check_resources(row,[3])
    with pytest.raises(RuntimeError):check_resources(row,[4])
    gpu[7]=1
    with pytest.raises(RuntimeError):check_resources(row,[3])

@pytest.mark.parametrize("mode", ["native", "merged"])
def test_vllm_service_uses_short_literal_rpc_address_in_its_private_directory(monkeypatch,tmp_path,mode):
    from types import SimpleNamespace
    import uuid

    ipc=tmp_path/("data_disk_job_"*8)/"rpc"
    ipc.mkdir(parents=True)
    receipt_dir=tmp_path/"launch"
    receipt_dir.mkdir()
    original={"VLLM_RPC_BASE_PATH":str(ipc.parent),"TMPDIR":str(ipc.parent)}
    calls=[]
    proc=SimpleNamespace(pid=9501,poll=lambda:17,returncode=17)
    def spawn(argv,**kwargs):
        calls.append(kwargs)
        return proc
    monkeypatch.setattr(serving.subprocess,"Popen",spawn)
    stopped=[]
    monkeypatch.setattr(serving,"stop_group",stopped.append)
    with pytest.raises(RuntimeError,match="startup exited 17"):
        serving.start_and_identify(tmp_path/"model",tmp_path/"lora" if mode=="native" else None,receipt_dir,original,ipc)
    call,=calls
    suffix=str(uuid.uuid4())
    assert len(bytes(ipc/suffix))>107
    wire=call["env"]["VLLM_RPC_BASE_PATH"]+"/"+suffix
    assert len(wire.encode())==38 and (call["cwd"]/wire).resolve()==ipc/suffix
    assert call["env"]["TMPDIR"]==original["TMPDIR"] and original["VLLM_RPC_BASE_PATH"]==str(ipc.parent)
    assert stopped==[proc]
    receipt=json.loads((receipt_dir/(mode+"_pid.json")).read_text())
    assert receipt["cwd"]==str(ipc) and receipt["rpc_base_path"]=="."


@pytest.mark.parametrize("evaluation_status", [0,7])
def test_reload_cleanup_and_frozen_evaluator_identity(monkeypatch,tmp_path,evaluation_status):
    from contextlib import nullcontext
    from types import SimpleNamespace

    base=tmp_path/"base"
    adapter=tmp_path/"adapter"
    reserved=tmp_path/"tmp";reserved.mkdir()
    frozen=tmp_path/"stage4_pipeline/code"
    script=frozen/"scripts/stage4_collect.py"
    script.parent.mkdir(parents=True)
    script.write_text("# frozen evaluator\n")
    output=tmp_path/"receipt"
    monkeypatch.setattr(serving,"PAPER",tmp_path)
    monkeypatch.setattr(serving,"output_path",lambda p:p)
    monkeypatch.setattr(serving,"host_sample",lambda:{})
    monkeypatch.setattr(serving,"check_resources",lambda *_:None)
    monkeypatch.setattr(serving,"port_free",lambda:None)
    monkeypatch.setattr(serving,"clean_inventory",lambda:{"exact_ids":True})
    monkeypatch.setattr(serving,"model_path",lambda _:base)
    monkeypatch.setattr(serving,"adapter_proof",lambda *_:(adapter,dict(adapter_sha256="A",adapter_config_sha256="C",base_weight_index_sha256="B")))
    monkeypatch.setattr(serving,"native_support",lambda:dict(inherits_qwen3vl_lora=True,packed_linear_attention_lora=True))
    monkeypatch.setattr(serving,"data_env",lambda:{"VLLM_RPC_BASE_PATH":str(reserved)})
    monkeypatch.setattr(serving,"ResourceMonitor",lambda *_:nullcontext(SimpleNamespace(summary=lambda:{})))
    server=SimpleNamespace(pid=9126)
    ipc_dirs=[]
    def start(model,a,out,env,ipc):
        assert ipc.parent==reserved and ipc.stat().st_mode & 0o077 == 0 and out==output
        ipc_dirs.append(ipc)
        (ipc/"socket_from_this_service").touch()
        return server,{"id":"stage4-student"}
    monkeypatch.setattr(serving,"start_and_identify",start)
    stopped=[]
    monkeypatch.setattr(serving,"stop_group",stopped.append)
    def idle():
        assert stopped==[server] and ipc_dirs[0].is_dir()
        return {"idle":True}
    monkeypatch.setattr(serving,"wait_idle",idle)
    eval_args=["eval","--published-commit","f"*40]
    def spawn(argv,**kwargs):
        assert kwargs["cwd"]==output and kwargs["env"]["PYTHONPATH"]==str(frozen)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"]=="" and kwargs["env"]["VLLM_RPC_BASE_PATH"]==str(reserved)
        assert argv[3:]==[str(script),*eval_args]
        return SimpleNamespace(wait=lambda:evaluation_status)
    monkeypatch.setattr(serving.subprocess,"Popen",spawn)
    other=reserved/"unrelated";other.touch()
    if evaluation_status:
        with pytest.raises(RuntimeError,match="GUI evaluator exited"):
            serving.run(tmp_path/"manifest",output,"auto",eval_args)
    else:
        serving.run(tmp_path/"manifest",output,"auto",eval_args)
    result=json.loads((output/"eval_launch.json").read_text())
    assert result["removed_rpc_directory"] is True and result["port_released"] is True
    assert result["evaluation_script_sha256"]==serving.sha(script)
    assert result["controller_sha256"]==serving.sha(Path(serving.__file__))
    assert result.get("evaluation_exit_status")== (None if evaluation_status else 0)
    assert not ipc_dirs[0].exists() and other.exists()
