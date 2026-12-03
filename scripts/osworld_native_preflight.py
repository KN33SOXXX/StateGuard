"""Resolve every selected native setup/metric/getter without creating a DesktopEnv, VM, or model."""
import argparse
import ast
import hashlib
import importlib
import inspect
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

from osworld_assets import checked_hash, digest, load_index, read, require, stage_task, write

# setup uploads and cloud-file cache misses are the two static HTTP code paths.
# The freeze procedure checks every named object before permitting a run.
# The remaining explicitly reviewed calls address the private guest controller.
GUEST_CALLS = {
    "get_cloud_file": "cache hit; source bytes are verified and preseeded for this episode",
    "get_vlc_playing_info": "local guest VLC HTTP interface",
    "get_vm_command_line": "local guest controller",
    "get_vm_command_error": "local guest controller",
    "get_open_tabs_info": "local guest Chromium CDP and guest controller",
}
EFFECTS = re.compile(r"(?:requests\.(?:get|put|post|request)|urllib\.request\.|httpx\.|socket\.connect|"
                     r"connect_over_cdp|\.goto$|tldextract\.extract|easyocr\.Reader|from_pretrained|"
                     r"subprocess\.(?:run|Popen|call|check_output)|\.exec_module$|os\.system|(?:^|\.)urlopen$)")


def closure(functions):
    pending = list(functions)
    entries = {}
    effects = []
    while pending:
        f = pending.pop()
        tag = f.__module__ + "." + f.__qualname__
        if tag in entries:
            continue
        require(f.__module__.startswith("desktop_env."), f"Unexpected callable: {tag}")
        source = textwrap.dedent(inspect.getsource(f))
        tree = ast.parse(source)
        entries[tag] = hashlib.sha256(source.encode()).hexdigest()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                obj = f.__globals__.get(node.id)
                if inspect.isfunction(obj) and obj.__module__.startswith("desktop_env."):
                    pending.append(obj)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    importlib.import_module(alias.name)
            if isinstance(node, ast.ImportFrom) and node.module:
                module_name = ("." * node.level) + node.module
                mod = importlib.import_module(module_name, f.__module__.rpartition(".")[0])
                for alias in node.names:
                    require(hasattr(mod, alias.name), f"Missing lazy import {node.module}.{alias.name}")
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                if EFFECTS.search(name):
                    note = GUEST_CALLS.get(f.__name__)
                    require(note is not None, f"Unreviewed side effect in selected scorer/getter: {tag} -> {name}")
                    effects.append({"function": tag, "call": name, "basis": note})
    return entries, effects


def verify_native_cache(rows, root, args, getters, setup_cls):
    index = load_index(args.index)
    hashes = {}
    for row in rows:
        for a in row["offline_assets"]:
            name = a["asset_path"]
            if name not in hashes:
                hashes[name] = checked_hash(args.asset_root / name, index[name])
            a["sha256"] = hashes[name]
    uploads = gold_reads = 0
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="cache_contract_") as temp:
        work = Path(temp)
        manifest = work / "stage.json"
        write(manifest, {"tasks": rows})
        for row in rows:
            uid = row["id"]
            stage_task(manifest, uid, args.asset_root, work / "desktop/cache")
            directory = work / "desktop/cache" / uid
            expected = {a["cache_name"] for a in row["offline_assets"]}
            require({f.name for f in directory.iterdir()} == expected, "Private cache has unexpected files")
            spec = read(root / row["task_path"])
            ev = spec["evaluator"]
            env = SimpleNamespace(cache_dir=str(directory), http_server="http://127.0.0.1:0")
            def guest_upload(url, data, **kwargs):
                nonlocal uploads
                require(url == env.http_server + "/setup/upload", "Unexpected native network target")
                src = Path(data.fields["file_data"][1].name)
                require(src.parent == directory and any(a["role"] == "setup" and a["cache_name"] == src.name for a in row["offline_assets"]), "Native setup found the wrong input")
                uploads += 1
                data.fields["file_data"][1].close()
                return SimpleNamespace(status_code=200, text="")
            with patch("requests.post", side_effect=guest_upload):
                for step in spec["config"] + ev.get("postconfig", []):
                    if step["type"] == "download":
                        setup_cls._download_setup(env, step["parameters"]["files"])
            for key in ("result", "expected"):
                entries = ev.get(key, [])
                for obj in entries if isinstance(entries, list) else [entries]:
                    if obj and obj["type"] == "cloud_file":
                        result = getters.get_cloud_file(env, obj)
                        for f in result if isinstance(result, list) else [result]:
                            source = Path(f)
                            require(source.parent == directory and any(a["role"] == "evaluator_reference" and a["cache_name"] == source.name for a in row["offline_assets"]), "Wrong host-side score reference")
                        gold_reads += 1
    return {"tasks": len(rows), "verified_static_objects": len(hashes),
            "native_setup_uploads_intercepted": uploads, "native_cloud_getter_calls_satisfied_from_cache": gold_reads,
            "guest_started": False, "external_network_allowed": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--candidate-plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for key in ("asset-root", "index", "temp-root"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--alignment", type=Path, required=True)
    args = p.parse_args()
    root = args.benchmark_root.resolve()
    sys.path.insert(0, str(root))
    # Fail closed on any attempted host network connection, including from imports.
    attempts = []
    def offline(event, arguments):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            attempts.append(event)
            raise RuntimeError("Network disabled during native evaluator preflight")
    sys.addaudithook(offline)
    from desktop_env.controllers.setup import SetupController
    from desktop_env.desktop_env import DesktopEnv
    from desktop_env.evaluators import getters, metrics
    plan = read(args.candidate_plan)
    rows = [r for part in plan["selected"].values() for r in part]
    funcs, get, setup = set(), set(), set()
    for row in rows:
        path = root / row["task_path"]
        require(digest(path) == row["task_sha256"], "Candidate task changed")
        j = read(path)
        ev = j["evaluator"]
        # Actual native registry code only, on a bare object without an environment constructor.
        DesktopEnv._set_evaluator_info(SimpleNamespace(), j)
        for name in ev["func"] if isinstance(ev["func"], list) else [ev["func"]]:
            funcs.add(getattr(metrics, name))
        for key in ("result", "expected"):
            vals = ev.get(key, [])
            for obj in vals if isinstance(vals, list) else [vals]:
                if obj:
                    get.add(getattr(getters, "get_" + obj["type"]))
        for step in j["config"] + ev.get("postconfig", []):
            method = getattr(SetupController, "_" + step["type"] + "_setup")
            inspect.signature(method).bind(None, **step["parameters"])
            setup.add(method.__name__)
    implementations, effects = closure(funcs | get)
    cache_verification = verify_native_cache(rows, root, args, getters, SetupController)
    require(not attempts, "A dependency attempted to use the network")
    alignment = read(args.alignment)
    vm = alignment["vm"]
    disk = Path(vm["path"])
    require(disk.is_file() and disk.stat().st_size == vm["bytes"], "Frozen VM disk unavailable")
    require(Path(vm["hash_file"]).read_text().split()[0] == vm["sha256"], "VM alignment digest changed")
    keys = sorted(r["id"] for r in rows)
    write(args.output, {"schema_version": 1, "task_count": len(rows),
          "sorted_task_ids_sha256": hashlib.sha256(("\n".join(keys)+"\n").encode()).hexdigest(),
          "python": platform.python_version(), "platform": platform.system(),
          "native_evaluator_binding": "DesktopEnv._set_evaluator_info", "setup_keyword_bindings_checked": True,
          "registered_metrics": sorted(f.__name__ for f in funcs), "registered_getters": sorted(f.__name__ for f in get),
          "registered_setup": sorted(setup), "native_function_source_sha256": implementations,
          "reviewed_static_or_guest_io": sorted(effects, key=lambda item: (item["function"], item["call"])), "network_attempts_during_import_and_binding": attempts,
          "single_episode_cache_contract": cache_verification,
          "vm_bytes_verified": vm["bytes"], "aligned_vm_sha256": vm["sha256"],
          "scope": "Readiness of installed host callables, local inputs, and existing aligned OSWorld VM. No guest episode or model inference was performed."})
    print("Bound", len(rows), "native tasks;", len(funcs), "metrics;", len(get), "getters;", len(implementations), "reviewed functions")


if __name__ == "__main__":
    main()
