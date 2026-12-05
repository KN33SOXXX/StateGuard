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
