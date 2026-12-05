"""Serve the audited student on GPU 4 for one bounded evaluation command."""
import argparse
import errno
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from stage4_runtime import GUI, PAPER, TRAIN, ResourceMonitor, check_resources, clean_inventory, host_sample, isolate, output_path, save, sha
from stage4_supervision import model_path, read
from stateguard.dagger.contracts import digest

HOST, PORT = "127.0.0.1", 8114
NAME = "stage4-student"

def native_support():
    distribution=metadata.distribution("vllm")
    base=Path(distribution.locate_file("vllm"))
    model=(base/"model_executor/models/qwen3_5.py").read_text()
    parent=(base/"model_executor/models/qwen3_vl.py").read_text()
    pairs={"in_proj_qkvz": ["in_proj_qkv","in_proj_z"],"in_proj_ba":["in_proj_b","in_proj_a"]}
    mappings=all(re.search(r'["\']'+k+r'["\']\s*:\s*\[\s*["\']'+v[0]+r'["\']\s*,\s*["\']'+v[1]+r'["\']',model)
                 for k,v in pairs.items())
    has_lora=bool(re.search(r"class Qwen3VLForConditionalGeneration\([^)]*SupportsLoRA",parent))
    return dict(version=distribution.version, multimodal_class="Qwen3_5ForConditionalGeneration",
                inherits_qwen3vl_lora=has_lora and "Qwen3_5ForConditionalGeneration(Qwen3VLForConditionalGeneration" in model,
                packed_linear_attention_lora=mappings,source_sha256=sha(base/"model_executor/models/qwen3_5.py"))

def launch_argv(model,adapter=None):
    args=[sys.executable,"-B","-m","vllm.entrypoints.cli.main","serve",str(model),
          "--host",HOST,"--port",str(PORT),"--served-model-name",NAME if adapter is None else "stage4-base",
          "--max-model-len","16384","--max-num-seqs","2","--dtype","bfloat16","--gpu-memory-utilization","0.85"]
    if adapter:
        args.extend(["--enable-lora","--max-loras","1","--max-lora-rank","16","--lora-modules",NAME+"="+str(adapter)])
    return args

def assert_model_card(cards, weight_path, native):
    rows=[r for r in cards.get("data",[]) if r.get("id")==NAME]
    if (len(rows)!=1 or Path(rows[0].get("root","")).resolve()!=weight_path.resolve()
            or (native and rows[0].get("parent")!="stage4-base")):
        raise ValueError("Isolated model registry did not identify the exact requested weights")
    return {key:rows[0].get(key) for key in ("id","root","parent")}

def port_free():
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        probe.bind((HOST,PORT))

def stop_group(proc):
    if proc is None:
        return
    for sig,seconds in ((signal.SIGTERM,25),(signal.SIGKILL,10)):
        try:
            os.killpg(proc.pid,sig)
        except ProcessLookupError:
            break
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            proc.poll()
            try: os.killpg(proc.pid,0)
            except ProcessLookupError: break
            time.sleep(.3)
        else:
            continue
        break
    proc.wait(timeout=10)

def wait_idle():
    end=time.monotonic()+90
    while True:
        s=host_sample()
        if all(v==0 for v in s["gpu_memory_mib"].values()):
            check_resources(s)
            try:
                port_free()
                return s
            except OSError as exc:
                if exc.errno!=errno.EADDRINUSE:
                    raise
        if time.monotonic()>end:
            raise RuntimeError("GPU 3–7 or port 8114 did not return to idle")
        time.sleep(2)

def data_env():
    env=dict(os.environ)
    dist=metadata.distribution("vllm")
    site=Path(dist.locate_file("vllm")).parent
    cuda=site/"nvidia/cu13"
    prefix=site.parents[2]
    env.update(CUDA_HOME=str(cuda),LD_LIBRARY_PATH=":".join([str(prefix/"lib"),str(cuda/"lib"),env.get("LD_LIBRARY_PATH","")]),
               PATH=":".join([str(TRAIN/"bin"),str(prefix/"bin"),str(cuda/"bin"),env["PATH"]]),
               FLASHINFER_WORKSPACE_BASE=str(PAPER/"cache/flashinfer"), VLLM_PLUGINS="",
               VLLM_USE_DEEP_GEMM="0",VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_HOST_IP=HOST)
    return env

def weight_files(path):
    files=sorted(p for p in path.glob("*.safetensors") if p.is_file())
    if not files:
        raise ValueError("No model weights found")
    return {p.name:sha(p) for p in files}

def merge_child(model,adapter,where):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from stateguard.dagger.policy import verify_adapter_tensors
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Offline merge must be CPU-only")
    base=AutoModelForImageTextToText.from_pretrained(model,local_files_only=True,dtype=torch.bfloat16,
                                                      low_cpu_mem_usage=True,device_map={"":"cpu"})
    tuned=PeftModel.from_pretrained(base,adapter,is_trainable=False)
    verify_adapter_tensors(tuned,adapter)
    merged=tuned.merge_and_unload(safe_merge=True)
    merged.save_pretrained(where,safe_serialization=True,max_shard_size="3GB")
    AutoProcessor.from_pretrained(model,local_files_only=True).save_pretrained(where)

def start_and_identify(model,adapter,out,env,rpc_dir):
    active=adapter or model
    mode="native" if adapter else "merged"
    log=out/(mode+"_service.log")
    args=launch_argv(model,adapter)
    proc=None
    ready=False
    try:
        with log.open("x") as handle:
            # vLLM 0.25.1 appends a UUID to this literal string. An absolute
            # data-disk path plus the UUID exceeds Linux sockaddr_un.sun_path.
            proc=subprocess.Popen(args,env=dict(env,VLLM_RPC_BASE_PATH="."),cwd=rpc_dir,
                                  stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        save(out/(mode+"_pid.json"),dict(pid=proc.pid,pgid=proc.pid,args=args,gpu=4,
                                        cwd=str(rpc_dir),rpc_base_path="."))
        opener=build_opener(ProxyHandler({}))
        end=time.monotonic()+900
        while time.monotonic()<end:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM {mode} startup exited {proc.returncode}")
            try:
                with opener.open(f"http://{HOST}:{PORT}/v1/models",timeout=3) as resp:
                    card=assert_model_card(json.load(resp),active,bool(adapter))
            except (URLError,TimeoutError,ConnectionError):
                time.sleep(2)
                continue
            ready=True
            return proc,card
        raise TimeoutError("Timed out waiting for isolated model registry")
    finally:
        if not ready:
            stop_group(proc)

def adapter_proof(manifest,base):
    info=read(manifest)
    adapter=output_path(info["adapter"])
    if (info.get("fresh_lora") is not True or info.get("resumed") is not False
        or Path(info["model_path"]).resolve()!=base or info["gpu"]!=3
        or sha(adapter/"adapter_model.safetensors")!=info["adapter_sha256"]
        or sha(adapter/"adapter_config.json")!=info["adapter_config_sha256"]
        or sha(base/"model.safetensors.index.json")!=info["base_weight_index_sha256"]):
        raise ValueError("Adapter or base identity changed")
    return adapter,info

def run(manifest,out,mode,evaluation):
    if not evaluation or evaluation[0]!="eval":
        raise ValueError("Provide stage4_collect.py eval arguments after --")
    gpu=host_sample()
    check_resources(gpu)
    port_free()
    original=clean_inventory()
    base=model_path(None)
    adapter,info=adapter_proof(manifest,base)
    support=native_support()
    use_native=support["inherits_qwen3vl_lora"] and support["packed_linear_attention_lora"]
    if mode=="native" and not use_native:
        raise ValueError("Installed vLLM lacks native support for this adapter")
    out.mkdir(parents=True,exist_ok=False)
    proc=child=None
    merged=None
    rpc_dir=None
    eval_checkout=PAPER/"stage4_pipeline/code"
    eval_script=eval_checkout/"scripts/stage4_collect.py"
    launch=dict(support=support,adapter_sha256=info["adapter_sha256"],adapter_config_sha256=info["adapter_config_sha256"],
                base=str(base),port=PORT,gpu=4,teacher_enabled=False,original_inventory=original,
                controller_sha256=sha(Path(__file__)),evaluation_checkout=str(eval_checkout),
                evaluation_script_sha256=sha(eval_script))
    save(out/"eval_launch.json",launch)
    env=data_env()
    try:
        with ResourceMonitor(out,[4]) as mon:
            rpc_dir=Path(tempfile.mkdtemp(prefix="vllm_rpc_",dir=output_path(PAPER/"tmp")))
            launch.update(rpc_directory=str(rpc_dir),rpc_base_path=".",removed_rpc_directory=False)
            save(out/"eval_launch.json",launch)
            if mode!="merged" and use_native:
                try:
                    proc,card=start_and_identify(base,adapter,out,env,rpc_dir)
                except RuntimeError as exc:
                    log=(out/"native_service.log").read_text(errors="replace")[-100000:]
                    # Only native adapter incompatibility permits the merge fallback.
                    if mode!="auto" or not re.search(r"(?:not currently supported|not support|unsupported|error loading|failed to load|unexpected target|size mismatch|is not supported|assertionerror|valueerror)",log,re.I) or "lora" not in log.lower():
                        raise
                    launch["native_start_failure"]=str(exc)
                    wait_idle()
            if proc is None:
                parent=output_path(PAPER/"tmp")
                # The job creates and removes only its own temporary directory.
                merged=Path(tempfile.mkdtemp(prefix="merged_eval_model_",dir=parent))
                child=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"_merge","--manifest",str(manifest),
                                        "--output",str(merged)],env=dict(env,CUDA_VISIBLE_DEVICES=""),cwd=out,start_new_session=True)
                if child.wait()!=0:
                    raise RuntimeError("CPU adapter merge failed")
                child=None
                files=weight_files(merged)
                launch.update(mode="merged",loaded_files_sha256=files,loaded_weights_sha256=digest(files))
                proc,card=start_and_identify(merged,None,out,env,rpc_dir)
            else:
                launch.update(mode="native",loaded_weights_sha256=info["adapter_sha256"],
                              base_weight_index_sha256=info["base_weight_index_sha256"])
            launch.update(model_card=card,server_pid=proc.pid)
            save(out/"eval_launch.json",launch)
            gpu_env=dict(env,CUDA_VISIBLE_DEVICES="",DAGGER_TEACHER_ENABLED="0")
            # The GUI evaluator imports its own native site packages from the GUI interpreter.
            gpu_env["PYTHONPATH"]=str(eval_checkout)
            cmd=[str(GUI/"bin/python"),"-B","-u",str(eval_script),*evaluation]
            child=subprocess.Popen(cmd,cwd=out,env=gpu_env,start_new_session=True)
            status=child.wait()
            child=None
            if status:
                raise RuntimeError(f"Isolated GUI evaluator exited {status}")
            adapter_proof(manifest,base)
            launch["evaluation_exit_status"]=status
        launch["resource_monitor"]=mon.summary()
    finally:
        try:
            if child is not None and child.poll() is None:
                stop_group(child)
            stop_group(proc)
        finally:
            if merged is not None:
                shutil.rmtree(merged)
            idle=wait_idle()
            if rpc_dir is not None:
                shutil.rmtree(rpc_dir)
            launch.update(final_resources=idle,final_inventory=clean_inventory(),removed_rpc_directory=rpc_dir is not None,
                          removed_temporary_merge=bool(merged),port_released=True)
            save(out/"eval_launch.json",launch)
    return launch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("inspect","run","_merge"));p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path);p.add_argument("--mode",choices=("auto","native","merged"),default="auto")
    # Options following -- are passed as argv to the pinned GUI evaluator.
    argv=sys.argv[1:]
    index=argv.index("--") if "--" in argv else len(argv)
    a=p.parse_args(argv[:index]);ev=argv[index+1:]
    isolate(TRAIN,"4" if a.command=="run" else "")
    if a.command=="inspect":
        print(json.dumps(native_support()));return
    if not a.manifest or not a.output:
        p.error("--manifest and --output are required")
    if a.command=="_merge":
        base=model_path(None)
        adapter,_=adapter_proof(a.manifest,base)
        dest=output_path(a.output)
        if dest.parent!=PAPER/"tmp" or not dest.name.startswith("merged_eval_model_") or any(dest.iterdir()):
            raise ValueError("Invalid temporary merge destination")
        merge_child(base,adapter,dest)
    else:
        def stop(*_):raise SystemExit(143)
        signal.signal(signal.SIGTERM,stop)
        run(a.manifest,output_path(a.output),a.mode,ev)

if __name__=="__main__":
    main()
