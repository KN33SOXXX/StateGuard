"""Prepare, freeze, and independently recheck the ACL OSWorld manifests; see --help."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import uuid

from osworld_assets import REVISION, asset_path, checked_hash, digest, load_index, prefetch, read, require, safe_path, stage_task, write

SEED = "osworld_v1_20261203"
EXCLUSION_HASH = "4110dbdcd212878888408682f137dcd8c79b6dc7b979dd263943d5ddd9431daa"
MACRO = {
    "os": "OS", "libreoffice_writer": "Office", "libreoffice_calc": "Office",
    "libreoffice_impress": "Office", "vlc": "Daily", "thunderbird": "Daily", "chrome": "Daily",
    "gimp": "Prof.", "vs_code": "Prof.", "multi_apps": "Multi-Apps",
}
SIZES = {"test": 80, "train": 54, "cal": 15}
SOURCE_POOL = "evaluation_examples/test_nogdrive.json"
# Reviewed local-file/local-UI objectives. Other multi-app instructions can imply
# web searches without a URL in their config or grader.
MULTI_LOCAL = set("""
2b9493d7 2fe4b718 3680a5ee 510f64c8 51f5801c 937087b6 c867c42d d9b7c649 ee9a3c83
f7dfbef3 f918266a 00fa164e eb303e01 8e116af7 337d318b 82e3c869 185f29bd 869de13e
3a93cae4 1f18aa87 26150609 9219480b 5bc63fb9 81c425f5 bb83cab4 227d2f97 20236825
02ce9a50 4c26e3f3 a503b07f f5c13cdd 415ef462 778efd0a 47f7c0ce c2751594 e8172110
d68204bf 91190194 7f35355e 98e8e339 5df7b33a aceb0368
""".split())
SETUPS = {"activate_window", "close_window", "command", "download", "execute", "launch", "open", "sleep"}
GETTERS = set("""
accessibility_tree active_url_from_accessTree audio_in_slide background_image_in_slide bookmarks
cache_file chrome_font_size cloud_file data_delete_automacally default_search_engine default_video_player
enable_do_not_track gimp_config_file list_directory open_tabs_info profile_name rule vlc_config
vlc_playing_info vm_command_line vm_file vm_screen_size vm_terminal_output vm_wallpaper vm_window_size vscode_config
""".split())
NETWORK = re.compile(r"https?://(?!127\.0\.0\.1|localhost)|\b(curl|wget|ssh|scp|imap|smtp)\b|apt(?:-get)? (?:update|install)|pip install", re.I)
MANUAL = re.compile(r"\b(download|install|installing|sign in|log in|send (?:a|an|the|this) email|online marketplace|live weather)\b|https?://", re.I)


class Ineligible(Exception):
    pass


def listify(value):
    return value if isinstance(value, list) else [value]


def norm(app):
    key = re.sub(r"[\s_-]+", "", app.lower())
    return {"libreofficecalc": "libreoffice_calc", "calc": "libreoffice_calc",
            "libreofficewriter": "libreoffice_writer", "libreofficeimpress": "libreoffice_impress",
            "vscode": "vs_code", "multiapps": "multi_apps"}.get(key, key)


def exported(path):
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names)
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
    return names


def task_info(j, domain, index, getters, metrics):
    uid = j["id"]
    ev = j.get("evaluator", {})
    funcs = listify(ev.get("func"))
    if j.get("proxy") or j.get("fixed_ip") or "infeasible" in funcs:
        raise Ineligible("network flag or FAIL-only scorer")
    if domain == "multi_apps" and uid[:8] not in MULTI_LOCAL:
        raise Ineligible("multi-app objective lacks reviewed offline workflow")
    if MANUAL.search(j["instruction"]) or uid.startswith("15c3b339"):
        raise Ineligible("objective needs a service or separate review")
    if set(funcs) & {"compare_image_text", "compare_audios_by_dl_model", "check_python_file_by_test_suite", "check_python_file_by_gold_file"}:
        raise Ineligible("scorer initializes a model or runs dynamically loaded task code on host")
    if not funcs or not all(f in metrics for f in funcs):
        raise Ineligible("native metric unavailable")
    apps = {domain} | {norm(x) for x in j.get("related_apps", [])}
    raw_text = json.dumps({k: j.get(k) for k in ("instruction", "config", "evaluator", "snapshot")}).lower()
    if re.search(r"\bgimp\b|\.xcf\b", raw_text):
        apps.add("gimp")
    if re.search(r"libreoffice[\s_-]+calc|\bscalc\b", raw_text):
        apps.add("libreoffice_calc")
    assets = []
    def add_asset(role, url, name):
        try:
            path = asset_path(url)
            safe_path(name)
        except ValueError as exc:
            raise Ineligible("unsupported asset URL or destination") from exc
        if path not in index or name != Path(name).name:
            raise Ineligible("asset missing from immutable HF tree or non-flat destination")
        assets.append({"role": role, "asset_path": path, "cache_name": name, "size": index[path]["size"]})
    for s in j.get("config", []) + ev.get("postconfig", []):
        if s["type"] not in SETUPS:
            raise Ineligible("setup capability not reviewed")
        p = s["parameters"]
        if s["type"] == "download":
            for f in p["files"]:
                url = f["url"]
                add_asset("setup", url, str(uuid.uuid5(uuid.NAMESPACE_URL, url)) + "_" + Path(f["path"]).name)
        elif NETWORK.search(json.dumps(p)):
            raise Ineligible("setup calls an outside service")
    outputs = set()
    for key in ("result", "expected"):
        for obj in listify(ev.get(key, [])):
            kind = obj["type"]
            if kind not in GETTERS or "get_" + kind not in getters:
                raise Ineligible("unreviewed or missing evaluator getter")
            if kind == "cloud_file":
                paths, dests = listify(obj["path"]), listify(obj["dest"])
                require(len(paths) == len(dests), "Native cloud-file mapping is ambiguous")
                for url, dest in zip(paths, dests):
                    add_asset("evaluator_reference", url, dest)
            elif kind == "vm_file":
                outputs.update(listify(obj["dest"]))
            elif NETWORK.search(json.dumps(obj)) and kind != "rule":
                raise Ineligible("evaluator depends on a remote service")
    names = {}
    for a in assets:
        if names.setdefault(a["cache_name"], a["asset_path"]) != a["asset_path"] or a["cache_name"] in outputs:
            raise Ineligible("cache collision with another source or subject output")
    return sorted(apps), assets


def enumerate_pool(args):
    root = args.benchmark_root
    index = load_index(args.index)
    exclusions = read(args.exclusion)
    require(digest(args.exclusion) == EXCLUSION_HASH and exclusions["scope"]["complete_for_osworld_task_ids"], "Frozen detector exclusion differs")
    excluded = set(exclusions["task_ids"])
    require(len(excluded) == 28 and sorted(excluded) == sorted(x["task_id"] for x in exclusions["tasks"]), "Expected 28 confirmed IDs")
    require(digest(args.history) == "29fdfd2d956015dfc32daa8123b42edb12f3c2beb862ca6eb24180fa528dd929", "Historical preference input differs")
    history = {r["task_id"]: r["memberships"] for r in read(args.history)["historical_tasks"]}
    b2 = {k for k, records in history.items() if "b2_holdout" in records}
    require(len(b2) == 12 and not b2 & excluded, "Prior B.2 holdout overlaps the detector exclusion")
    manifest = read(root / SOURCE_POOL)
    require(set(manifest) == set(MACRO), "Unexpected set of domains")
    native = root / "desktop_env/evaluators"
    getters = exported(native / "getters/__init__.py")
    metrics = exported(native / "metrics/__init__.py")
    pool, rejected, seen = [], {}, set()
    for domain, ids in sorted(manifest.items()):
        for uid in ids:
            require(str(uuid.UUID(uid)) == uid and uid not in seen, "Invalid or repeated benchmark ID")
            seen.add(uid)
            path = Path("evaluation_examples/examples") / domain / (uid + ".json")
            j = read(root / path)
            require(j["id"] == uid and bool(j["instruction"]), "Task identity differs")
            if uid in excluded:
                rejected[uid] = "detector_exclusion"
                continue
            try:
                apps, assets = task_info(j, domain, index, getters, metrics)
            except Ineligible as exc:
                rejected[uid] = str(exc)
                continue
            pool.append({"id": uid, "task_id": uid, "domain": domain, "macro_category": MACRO[domain],
                         "instruction": j["instruction"], "task_path": path.as_posix(),
                         "task_sha256": digest(root / path), "related_apps": apps, "offline_assets": assets,
                         "history_memberships": sorted(history.get(uid, [])), "step_b2_holdout": uid in b2})
    require(excluded <= seen and len(seen) == 360, "Wrong OSWorld input task pool")
    return pool, rejected


def selection(pool):
    count = Counter(row["domain"] for row in pool)
    unseen = "gimp" if count["gimp"] >= 8 else "libreoffice_calc"
    require(count[unseen] >= 8, "Insufficient direct unseen-app tasks")
    selected = {name: [] for name in SIZES}
    remaining = {r["id"]: r for r in pool}
    def rank(row, split):
        history = row["history_memberships"]
        if not history:
            tier = 0
        elif row["step_b2_holdout"] and split == "test":
            tier = 1
        elif not any(t.startswith(("b3_", "p1_", "initial_direct", "pilot16_train", "pilot16_cal")) for t in history):
            tier = 2
        else:
            tier = 3
        # Reserve prior benchmark holdouts for evaluation when alternatives exist.
        if row["step_b2_holdout"] and split != "test":
            tier = 4
        return tier, hashlib.sha256((SEED + "|" + split + "|" + row["id"]).encode()).hexdigest()
    def choose(group, split):
        row = min(group, key=lambda r: rank(r, split))
        selected[split].append(dict(row, split=split))
        del remaining[row["id"]]
    for _ in range(8):
        choose([r for r in remaining.values() if r["domain"] == unseen], "test")
    for split in ("test", "cal", "train"):
        domains = [d for d in sorted(MACRO) if d != unseen]
        domains.sort(key=lambda d: hashlib.sha256((SEED + "|" + split + "|" + d).encode()).hexdigest())
        while len(selected[split]) < SIZES[split]:
            before = len(selected[split])
            for d in domains:
                group = [r for r in remaining.values() if r["domain"] == d]
                if split != "test":
                    group = [r for r in group if unseen not in r["related_apps"] and not r["step_b2_holdout"]]
                if split == "test":
                    # Keep direct unseen test count and all-app seen split coverage stable.
                    group = [r for r in group if unseen not in r["related_apps"]]
                    if sum(not r["step_b2_holdout"] for r in group) <= 3:
                        group = [r for r in group if r["step_b2_holdout"]]
                if split == "cal" and len(group) <= 1:
                    continue
                if group:
                    choose(group, split)
                if len(selected[split]) == SIZES[split]:
                    break
            require(before < len(selected[split]), f"Insufficient capacity for {split}")
    for rows in selected.values():
        rows.sort(key=lambda r: (r["domain"], r["id"]))
    return unseen, selected


def common(args):
    pool, rejected = enumerate_pool(args)
    unseen, selected = selection(pool)
    context = {"schema_version": 1, "seed": SEED, "unseen_app": unseen, "benchmark_pool": SOURCE_POOL,
               "pool_sha256": digest(args.benchmark_root / SOURCE_POOL), "detector_exclusion_sha256": EXCLUSION_HASH,
               "hf_revision": REVISION, "hf_index_sha256": digest(args.index),
               "history_scope": "Prior exposure is a within-stratum preference, separate from the 28 hard exclusions.",
               "unseen_scope": "Official DAgger train and calibration only; includes secondary apps. Frozen detector training used this app.",
               "offline_basis": "Reviewed local task objectives, native setup and scorer registrations, task definition hashes, and pinned static inputs.",
               "calibration_domain_target": "15 tasks over nine seen domains, one or two per domain."}
    return pool, rejected, unseen, selected, context


def all_assets(selected):
    return sorted({a["asset_path"] for rows in selected.values() for r in rows for a in r["offline_assets"]})


def verified_payload(args):
    pool, rejected, unseen, selected, context = common(args)
    index = load_index(args.index)
    native = read(args.native_receipt)
    keys = sorted(r["id"] for rows in selected.values() for r in rows)
    binding = hashlib.sha256(("\n".join(keys)+"\n").encode()).hexdigest()
    require(native["sorted_task_ids_sha256"] == binding and native["task_count"] == len(keys), "Native preflight does not cover this split")
    require(native["network_attempts_during_import_and_binding"] == [] and native["setup_keyword_bindings_checked"] and native["registered_metrics"], "Native preflight incomplete")
    cached = native["single_episode_cache_contract"]
    require(cached["tasks"] == len(keys) and not cached["external_network_allowed"] and not cached["guest_started"], "Native private-cache preflight incomplete")
    assets = {p: checked_hash(args.asset_root / p, index[p]) for p in all_assets(selected)}
    manifests = {}
    for split, rows in selected.items():
        for r in rows:
            for a in r["offline_assets"]:
                a["sha256"] = assets[a["asset_path"]]
        manifests[split] = dict(context, split=split, task_count=len(rows), task_ids=[r["id"] for r in rows],
                                domain_counts=dict(Counter(r["domain"] for r in rows)),
                                macro_counts=dict(Counter(r["macro_category"] for r in rows)), tasks=rows)
    sets = {s: {r["id"] for r in rows} for s, rows in selected.items()}
    excluded = set(read(args.exclusion)["task_ids"])
    checks = {f"{a}_{b}_disjoint": not (sets[a] & sets[b]) for a, b in (("test", "train"), ("test", "cal"), ("train", "cal"))}
    for s, rows in selected.items():
        checks[s + "_detector_disjoint"] = not (sets[s] & excluded)
        checks[s + "_size_unique"] = len(sets[s]) == len(rows) == SIZES[s]
        checks[s + "_domain_coverage"] = {r["domain"] for r in rows} == (set(MACRO) if s == "test" else set(MACRO) - {unseen})
    checks["prior_b2_used_only_in_test"] = not any(r["step_b2_holdout"] for s in ("train", "cal") for r in selected[s])
    checks["train_unseen_zero"] = all(unseen not in r["related_apps"] for r in selected["train"])
    checks["cal_unseen_zero"] = all(unseen not in r["related_apps"] for r in selected["cal"])
    checks["test_unseen_at_least_8"] = sum(r["domain"] == unseen for r in selected["test"]) >= 8
    checks["all_task_definitions_present_and_hashed"] = all(digest(args.benchmark_root / r["task_path"]) == r["task_sha256"] for rows in selected.values() for r in rows)
    checks["native_gui_registry_and_metric_source_preflight"] = native["task_count"] == len(keys)
    checks["all_task_private_caches_bound_to_native_setup_and_getters"] = cached["verified_static_objects"] == len(assets)
    checks["all_static_assets_present_and_verified"] = len(assets) == len(all_assets(selected))
    checks["all_tasks_pass_offline_setup_and_scorer_review"] = all(r["id"] not in rejected for rows in selected.values() for r in rows)
    checks["all_task_files_offline_executable_preflight"] = all(checks[k] for k in ("all_task_definitions_present_and_hashed", "all_static_assets_present_and_verified", "all_tasks_pass_offline_setup_and_scorer_review", "native_gui_registry_and_metric_source_preflight"))
    require(all(checks.values()), str({k: v for k, v in checks.items() if not v}))
    receipt = {"schema_version": 1, "unseen_app": unseen, "assertions": checks,
               "pool_tasks": len(pool) + len(rejected), "eligible_tasks": len(pool),
               "eligible_by_domain": dict(Counter(r["domain"] for r in pool)), "excluded_reasons": dict(Counter(rejected.values())),
               "verified_distinct_assets": len(assets), "verified_distinct_asset_bytes": sum(index[p]["size"] for p in assets),
               "native_preflight_sha256": digest(args.native_receipt),
               "historical_task_roles_sha256": digest(args.history),
               "source_status": "Static readiness verified; per-task VM replay is outside this preflight.",
               "detector_exclusion_sha256": EXCLUSION_HASH,
               "split_counts": {k: len(v) for k, v in sets.items()},
               "unseen_counts": {s: sum(unseen in r["related_apps"] for r in rows) for s, rows in selected.items()}}
    return manifests, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for cmd in ("plan", "prefetch", "freeze", "verify"):
        q = sub.add_parser(cmd)
        for s in ("benchmark-root", "exclusion", "history", "index"):
            q.add_argument("--" + s, type=Path, required=True)
        if cmd in ("plan", "freeze", "verify"):
            q.add_argument("--output", type=Path, required=True)
        if cmd != "plan":
            q.add_argument("--asset-root", type=Path, required=True)
        if cmd in ("freeze", "verify"):
            q.add_argument("--native-receipt", type=Path, required=True)
        if cmd == "prefetch":
            q.add_argument("--jobs", type=int, default=4)
    q = sub.add_parser("stage-cache")
    q.add_argument("--task-id", required=True)
    for s in ("manifest", "asset-root", "cache-root"):
        q.add_argument("--" + s, type=Path, required=True)
    args = p.parse_args()
    if args.action == "stage-cache":
        print("Staged", stage_task(args.manifest, args.task_id, args.asset_root, args.cache_root), "files")
        return
    if args.action in ("plan", "prefetch"):
        pool, rejected, unseen, selected, context = common(args)
        paths = all_assets(selected)
        if args.action == "prefetch":
            require(1 <= args.jobs <= 12, "Use 1–12 download workers")
            prefetch(paths, args.asset_root, load_index(args.index), args.jobs)
        else:
            write(args.output / "candidate_plan.json", dict(context, status="provisional", eligible=len(pool),
                  eligible_by_domain=dict(Counter(r["domain"] for r in pool)), selected=selected, rejected=rejected))
        print("eligible", len(pool), "unseen", unseen, "split sizes", SIZES, "distinct public assets", len(paths))
        return
    manifests, verification = verified_payload(args)
    for split, data in manifests.items():
        path = args.output / (split + "_manifest.json")
        if args.action == "freeze":
            write(path, data)
        require(read(path) == data, f"{split} manifest differs from verified inputs")
    verification["manifest_sha256"] = {s: digest(args.output / (s + "_manifest.json")) for s in manifests}
    report = args.output / "split_verification.json"
    if args.action == "freeze":
        write(report, verification)
    require(read(report) == verification, "Split verification receipt differs")
    print(json.dumps(verification, sort_keys=True))


if __name__ == "__main__":
    main()
