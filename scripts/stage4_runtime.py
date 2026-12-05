"""Disk isolation, host identity checks and phase-specific GPU accounting on server A."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

PAPER = Path("/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1")
TRAIN = Path("/data/qin/projects/StructAgent-opd-pilot-20261125/env")
GUI = Path("/data/qin/projects/StructAgent-base26-stagnation60-20261123/env")
CACHES = {
    "TMPDIR":"tmp", "TEMP":"tmp", "TMP":"tmp", "HF_HOME":"cache/hf",
    "TORCH_HOME":"cache/torch", "TRITON_CACHE_DIR":"cache/triton",
    "XDG_CACHE_HOME":"cache/xdg", "VLLM_CACHE_ROOT":"cache/vllm",
    "XDG_CONFIG_HOME":"cache/xdg-config", "XDG_DATA_HOME":"cache/xdg-data",
    "MPLCONFIGDIR":"cache/matplotlib", "NUMBA_CACHE_DIR":"cache/numba",
    "VLLM_CONFIG_ROOT":"cache/vllm-config", "CUDA_CACHE_PATH":"cache/cuda",
    "TORCH_EXTENSIONS_DIR":"cache/torch-extensions", "TORCHINDUCTOR_CACHE_DIR":"cache/inductor",
    "VLLM_RPC_BASE_PATH":"tmp", "RAY_TMPDIR":"tmp/ray",
}

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda:file.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def save(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)

def output_path(path):
    result = Path(path).resolve()
    if not result.is_relative_to(PAPER) or result == PAPER:
        raise ValueError(f"Output outside the experiment data disk: {result}")
    if result.exists() and result.stat().st_dev != PAPER.stat().st_dev:
        raise ValueError(f"Output outside the experiment data disk: {result}")
    return result

def isolate(python, gpu):
    version = (3,11,15) if python == TRAIN else (3,10,22)
    if (Path(sys.prefix) != python or sys.version_info[:3] != version or
            socket.gethostname().split(".")[0] != "micl-jotyssvr3" or
            os.environ.get("SG_PAPER_ROOT") != str(PAPER) or not sys.dont_write_bytecode or
            os.environ.get("CUDA_VISIBLE_DEVICES") != gpu or gpu not in ("","3","4")):
        raise RuntimeError("Unexpected server, Python, data root or CUDA visibility")
    if PAPER.stat().st_dev == Path("/").stat().st_dev:
        raise RuntimeError("Experiment root must live on /data")
    for key, relative in CACHES.items():
        p = output_path(PAPER / relative)
        p.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(p)
    for key in list(os.environ):
        if key.lower().endswith("_proxy"):
            os.environ.pop(key)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1", WANDB_DISABLED="true")

def host_sample():
    mem = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    out = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used","--format=csv,noheader,nounits"],text=True)
    gpus = {int(i):int(v) for i,v in (line.split(",") for line in out.splitlines())}
    return dict(unix=time.time(), root_free_bytes=shutil.disk_usage("/").free, ram_available_bytes=mem,
                gpu_memory_mib={i:gpus[i] for i in range(3,8)})

def check_resources(sample, allowed=()):
    s = sample
    if s["root_free_bytes"] < 4*2**30 or s["ram_available_bytes"] < 15*2**30:
        raise RuntimeError("Root disk or available RAM below the experiment limit")
    if any(used != 0 for gpu,used in s["gpu_memory_mib"].items() if gpu not in allowed):
        raise RuntimeError("Unexpected GPU allocation: "+str(s["gpu_memory_mib"]))

def clean_inventory():
    initial = PAPER/"alignment"
    all_ids, live_ids = [set((initial/name).read_text().split()) for name in
                         ("initial_container_ids.txt","initial_running_ids.txt")]
    raw = subprocess.check_output(["docker","ps","-a","--no-trunc","--format","{{.ID}} {{.State}}"],text=True)
    states = dict(line.split() for line in raw.splitlines())
    live = {i for i,v in states.items() if v=="running"}
    if len(all_ids)!=40 or len(live_ids)!=37 or set(states)!=all_ids or live!=live_ids:
        raise RuntimeError("Host container identities or states changed")
    return dict(running=len(live),total=len(states),exact_ids=True,
                original_ids_sha256=hashlib.sha256("".join(i+"\n" for i in sorted(states)).encode()).hexdigest())

class ResourceMonitor:
    """Track host minima and enforce idle non-participating GPUs during a bounded process."""
    def __init__(self, directory, allowed_gpus):
        self.directory, self.allowed = Path(directory), tuple(allowed_gpus)
        self.stop = threading.Event()
        self.samples = []
        self.error = None

    def record(self):
        s = host_sample()
        self.samples.append(s)
        with (self.directory/"resources.jsonl").open("a") as log:
            log.write(json.dumps(s)+"\n")
        check_resources(s,self.allowed)

    def __enter__(self):
        self.record()
        def observe():
            while not self.stop.wait(3):
                try:
                    self.record()
                except BaseException as exc:
                    self.error = str(exc)
                    os.kill(os.getpid(),signal.SIGTERM)
                    return
        self.thread = threading.Thread(target=observe,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*_):
        self.stop.set()
        self.thread.join()
        self.record()

    def summary(self):
        return dict(samples=len(self.samples), minimum_ram_bytes=min(s["ram_available_bytes"] for s in self.samples),
                    minimum_root_free_bytes=min(s["root_free_bytes"] for s in self.samples),
                    gpu_peak_mib={g:max(s["gpu_memory_mib"][g] for s in self.samples) for g in range(3,8)},
                    error=self.error)
