"""Freeze the vetted prefix of the 8A pool and stage immutable inputs only under 8B."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
import osworld_offline_split as split
from osworld_assets import checked_hash, digest, load_index, prefetch, read, require, safe_path, write

FROZEN = CODE / "manifests/osworld_v1"
DRAFT_SHA = "a48cb44cf35910a1f6988173361941f2069b83b0efd6cee316b29fd4825a0ff5"
PRIOR_A_SHA = "9974bb4e61d30973ad434c5f87949be613402e5205b26964d7d77ed608f6060a"
PRIOR_B_SHA = "c15d3e56096f8a5224e69febb389314e33ff3219aa7a543ad0529d54ec702c33"
SIZES = dict(detector_train_exclude=28, cal_manifest=15, test_manifest=80, train_manifest=54)
PROTOCOL = "c4449436c9dc99a17110d72769f4215bef75bf59"
SEED = "stage8a_draft_20261216"


def stable_ids(ids):
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()


def freeze(path, obj):
    if path.exists():
        require(not path.is_symlink() and read(path) == obj, f"Changed frozen receipt: {path.name}")
    else:
        write(path, obj)


def vetted_prefix(draft, clean, rejected, frozen):
    """Static passes are ranked before review-only lines in the hash-pinned 8A draft."""
    eligible = clean - rejected.keys()
    ids = draft["task_ids"]
    require(draft["seed"] == SEED and len(ids) == len(set(ids)) == 66 and
            len(eligible) == 36 and set(ids[:36]) == eligible and ids == [r["task_id"] for r in draft["tasks"]]
            and all(r["offline_static_filter"] is True and not r["historical_task_roles"]
                    for r in draft["tasks"][:36]), "8A static eligibility or ranking differs")
    chosen = ids[:35]
    require(len(clean) == 135 and len(clean - set(chosen)) == 100 and
            not set(chosen) & set.union(*frozen.values()), "Reserve or split overlap")
    return chosen


def batches(ids):
    return [ids[i:i+10] for i in range(0, len(ids), 10)]


def oec_selection(ext, prior, a, b):
    require(set(prior) == set(a) == set(b) and not prior.keys() & ext.keys(), "Prior receipts or split differ")
    # Use primary domains, as in all reported 9-domain tables. Multi-app may invoke Office.
    gate = [t for t, row in ext.items() if not row["domain"].startswith("libreoffice_")]
    eligible = [t for t, row in prior.items() if not row["domain"].startswith("libreoffice_")]
    zero = [t for t in eligible if a[t]["native_score"] == 0 or b[t][-1]["native_score"] == 0]
    require(len(gate) == 5 and len(eligible) == 23 and len(zero) == 21, "8B non-Office roster differs")
    return [gate[:4], *batches(zero)]


def audit_pool(native, draft):
    binding = draft["binding"]
    for label, pin in binding["frozen_sha256"].items():
        require(digest(FROZEN / (label + ".json")) == pin, "Changed frozen split: " + label)
    require(digest(Path(split.__file__)) == binding["split_script_sha256"] and
            digest(native / split.SOURCE_POOL) == binding["source_sha256"], "Changed static filter or source")
    args = SimpleNamespace(benchmark_root=native, index=FROZEN/"hf_index.json",
                           exclusion=FROZEN/"detector_train_exclude.json", history=FROZEN/"historical_task_roles.json")
    pool, rejected = split.enumerate_pool(args)
    valid = {r["id"]: r for r in pool}
    domain = {t:d for d, ids in read(native / split.SOURCE_POOL).items() for t in ids}
    paths = {t:native/"evaluation_examples/examples"/d/(t+".json") for t,d in domain.items()}
    hashes = {t:digest(p) for t,p in paths.items()}
    encoded = (json.dumps(hashes, indent=2, ensure_ascii=False, sort_keys=True)+"\n").encode()
    require(hashlib.sha256(encoded).hexdigest() == binding["task_definition_hashes_sha256"] and
            len(paths) == 360 and set(paths) == valid.keys() | rejected.keys(), "Changed native task definitions")
    frozen = {k:set(read(FROZEN/(k+".json"))["task_ids"]) for k in SIZES}
    used = set.union(*frozen.values())
    require(len(used) == 177 and used <= domain.keys() and {k:len(v) for k,v in frozen.items()} == SIZES,
            "Frozen membership or cardinality differs")
    gimp = set()
    for t,path in paths.items():
        doc = read(path)
        if (domain[t] == "gimp" or "gimp" in map(split.norm, doc.get("related_apps", []))
                or re.search(r"\bgimp\b|\.xcf\b", json.dumps(doc), re.I)):
            gimp.add(t)
    history = {r["task_id"] for r in read(args.history)["historical_tasks"]}
    clean = set(domain) - used - gimp - history
    chosen = vetted_prefix(draft, clean, rejected, frozen)
    reasons = {t:rejected[t] for t in sorted(clean & rejected.keys())}
    require(len(reasons) == 99 and not (frozen["train_manifest"] | set(chosen)) & gimp,
            "GIMP or unexpected static rejections")
    audit = dict(stage="8B", candidate_sha256=DRAFT_SHA, seed=SEED, binding=binding,
                 ranked_prefix=35, upstream=len(paths), frozen_counts=SIZES, eligible=36,
                 clean_non_gimp_without_known_history=len(clean), reserve_without_known_history=len(clean)-35,
                 reserve_ids_sha256=stable_ids(clean-set(chosen)), reserve_static_pass=1,
                 ext_overlaps={k:len(set(chosen) & v) for k,v in dict(**frozen, gimp=gimp, history=history).items()},
                 rejected_count=len(reasons), rejected_reasons=dict(Counter(reasons.values())),
                 rejected_by_domain={d:dict(Counter(r for t,r in reasons.items() if domain[t]==d))
                                     for d in sorted(set(domain.values())-{"gimp"})},
                 rejected_by_id=reasons)
    return {t:dict(valid[t], split="train") for t in chosen}, audit


def assets_for(tasks):
    return sorted({safe_path(a["asset_path"]) for row in tasks for a in row["offline_assets"]})


def stage_assets(root, old, tasks, index, fetch):
    """Preflight is local-only. Optional downloads use official revision and pinned object digests."""
    names = assets_for(tasks)
    missing = []
    hashes = {}
    for name in names:
        dest = root / name
        require(dest.resolve() == dest and not dest.is_symlink(), "Cross-linked asset directory")
        if not dest.exists() and (old/name).is_file():
            checked_hash(old/name, index[name])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (old/name).open("rb") as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        if dest.exists():
            hashes[name] = checked_hash(dest, index[name])
        else:
            missing.append(name)
    if missing and fetch:
        prefetch(missing, root, index, jobs=4)
        hashes.update({n:checked_hash(root/n, index[n]) for n in missing})
    return hashes, [n for n in missing if n not in hashes]


def manifest(name, rows, groups, source):
    ids = [r["id"] for r in rows]
    require(len(set(ids)) == len(ids) == sum(map(len, groups)) and ids == sum(groups, []) and
            all(r["id"] == r["task_id"] and r["split"] == "train" and r["domain"] != "gimp" and
                "gimp" not in r["related_apps"] for r in rows), "Wrong manifest order or split")
    return dict(stage="8B", schema_version=1, name=name, split="train", seed=SEED, task_count=len(ids),
                tasks=rows, task_ids=ids, batches=groups, sorted_task_ids_sha256=stable_ids(ids),
                domain_counts=dict(Counter(r["domain"] for r in rows)),
                macro_counts=dict(Counter(r["macro_category"] for r in rows)),
                source_candidate_sha256=DRAFT_SHA, frozen_protocol_commit=PROTOCOL,
                **{k:source[k] for k in ("benchmark_pool", "pool_sha256", "hf_revision",
                                         "hf_index_sha256", "detector_exclusion_sha256", "unseen_app")})


def native_binding(root, native, extra, paper):
    plan = root/"manifests/native_preflight_plan.json"
    freeze(plan, {"selected":{"train":list(extra.values())}})
    path = root/"native_preflight.json"
    cmd = [sys.executable, "-B", str(CODE/"scripts/osworld_native_preflight.py"),
           "--benchmark-root", native, "--candidate-plan", plan, "--output", path,
           "--asset-root", root/"static_files", "--index", FROZEN/"hf_index.json",
           "--temp-root", paper/"tmp", "--alignment", paper/"alignment/server_a_alignment.json"]
    subprocess.run(cmd, check=True, cwd=root)
    data = read(path)
    require(data["task_count"] == 35 and data["sorted_task_ids_sha256"] == stable_ids(extra)
            and data["setup_keyword_bindings_checked"] and data["registered_metrics"]
            and not data["network_attempts_during_import_and_binding"]
            and data["single_episode_cache_contract"]["tasks"] == 35, "Native binding audit differs")


def build(fetch=False, bind=False):
    paper = Path(os.environ["SG_PAPER_ROOT"])
    root = Path(os.environ["R8B_ROOT"])
    native = Path(os.environ["STATEGUARD_FROZEN_AGENT"])
    require(root == root.resolve() == paper/"stage8b_stagnation_oec" and CODE == root/"code" and
            os.environ["CUDA_VISIBLE_DEVICES"] == "" and sys.flags.dont_write_bytecode and
            sys.version_info[:3] == (3,10,22), "Run with the isolated 8B CPU environment")
    draft = paper/"stage8a_diag_and_ab1_modernbert/train_ext_66_candidate.json"
    prev_a = paper/"stage7a_v5_protocol_v2_sft/native_mas_train_54/report.json"
    prev_b = paper/"stage7b_v2_protocol_v2_dagger/collection_54/summary.json"
    require([digest(p) for p in (draft, prev_a, prev_b)] == [DRAFT_SHA, PRIOR_A_SHA, PRIOR_B_SHA],
            "Unexpected selection or prior collection inputs")
    extra, audit = audit_pool(native, read(draft))
    source = read(FROZEN/"train_manifest.json")
    prior = {r["id"]:r for r in source["tasks"]}
    train = {**prior, **extra}
    groups = oec_selection(extra, prior, read(prev_a)["tasks"], read(prev_b)["per_task"])
    oec = [train[t] for group in groups for t in group]
    audit.update(extension_domains=dict(Counter(r["domain"] for r in extra.values())),
                 oec_domains=dict(Counter(r["domain"] for r in oec)),
                 prior_zero_in_either=21, gate_domains=[train[t]["domain"] for t in groups[0]],
                 gate_secondary_office=sum(any(a.startswith("libreoffice_") for a in train[t]["related_apps"])
                                           for t in groups[0]),
                 oec_prior_sha256=[PRIOR_A_SHA, PRIOR_B_SHA],
                 gate_selection="First four new tasks outside the three LibreOffice primary domains.")
    freeze(root/"static_filter_audit.json", audit)
    rows = list(extra.values()) + oec[4:]
    index = load_index(FROZEN/"hf_index.json")
    hashes, missing = stage_assets(root/"static_files", paper/"stage1_resources/files", rows, index, fetch)
    receipt = dict(required=len(assets_for(rows)), extension_required=len(assets_for(extra.values())),
                   verified=len(hashes), missing=len(missing), missing_paths=missing,
                   verified_bytes=sum(index[n]["size"] for n in hashes), sha256=hashes)
    write(root/"asset_preflight.json", receipt)
    print("8B static files", receipt["verified"], "verified,", len(missing), "missing", flush=True)
    if missing:
        return 2
    for row in rows:
        for a in row["offline_assets"]:
            sha = hashes[a["asset_path"]]
            require(a.get("sha256", sha) == sha, "Existing training asset changed")
            a["sha256"] = sha
    manifests = {"train_ext_35": (list(extra.values()), batches(list(extra))),
                 "train_89": (list(train.values()), batches(list(train))), "oec_25": (oec, groups)}
    for name, (rows, grouped) in manifests.items():
        freeze(root/"manifests"/(name+".json"), manifest(name, rows, grouped, source))
    if bind:
        native_binding(root, native, extra, paper)
    print(json.dumps(dict(domains=audit["extension_domains"], reasons=audit["rejected_reasons"],
                          reserve=audit["reserve_without_known_history"],
                          sha256={k:digest(root/"manifests"/(k+".json")) for k in manifests})))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-assets", action="store_true")
    parser.add_argument("--native-preflight", action="store_true")
    opts = parser.parse_args()
    raise SystemExit(build(opts.fetch_assets, opts.native_preflight))
