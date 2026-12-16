"""8B train extension, cache integrity and track A controls. No VM, GPU or network."""
import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import stage8b_manifest as ext, stage8b_native as native


def prefix():
    ids = [str(k) for k in range(135)]
    draft = dict(seed=ext.SEED, task_ids=ids[:66],
                 tasks=[dict(task_id=t, offline_static_filter=i<36, historical_task_roles=[])
                        for i, t in enumerate(ids[:66])])
    return draft, set(ids), {t:"reason" for t in ids[36:]}, {"train": {"prior"}}


def test_ranked_prefix_keeps_one_eligible_and_ninety_nine_blocked():
    draft, pool, rejected, frozen = prefix()
    picked = ext.vetted_prefix(draft, pool, rejected, frozen)
    assert picked == draft["task_ids"][:35]
    assert pool - set(picked) == {"35"} | rejected.keys()
    assert [len(g) for g in ext.batches(picked)] == [10, 10, 10, 5]


@pytest.mark.parametrize("defect", ["prior", "history", "overspend", "changed_seed", "blocked"])
def test_no_history_reuse_or_frozen_intersection(defect):
    draft, pool, rejected, frozen = prefix()
    if defect == "prior":
        frozen["train"].add("1")
    if defect == "history":
        draft["tasks"][20]["historical_task_roles"] = ["seen"]
    if defect == "overspend":
        pool.remove("110")
    if defect == "changed_seed":
        draft["seed"] += "_other"
    if defect == "blocked":
        rejected["23"] = "blocked"
    with pytest.raises(ValueError):
        ext.vetted_prefix(draft, pool, rejected, frozen)


def test_all_non_office_historical_zeroes_after_new_gate():
    extension = {f"e{n}":dict(domain="multi_apps" if n%7==0 else "libreoffice_calc") for n in range(35)}
    prior = {f"p{n}":dict(domain="os" if n<23 else "libreoffice_impress") for n in range(54)}
    a = {t:dict(native_score=int(i>=20)) for i,t in enumerate(prior)}
    b = {t:[dict(native_score=int(i!=20))] for i,t in enumerate(prior)}
    batches = ext.oec_selection(extension, prior, a, b)
    assert batches[0] == ["e0", "e7", "e14", "e21"]
    assert sum(batches[1:], []) == [f"p{n}" for n in range(21)]
    assert list(map(len,batches)) == [4,10,10,1]


def test_assets_copy_authorized_names_and_fail_closed_on_corruption(tmp_path):
    root, old = tmp_path/"new", tmp_path/"old"
    old.mkdir()
    (old/"one").write_bytes(b"abcd")
    data = dict(size=4, lfs_sha256=hashlib.sha256(b"abcd").hexdigest())
    index = {"one":data, "two":data}
    tasks = [dict(offline_assets=[dict(asset_path=k) for k in index])]
    with patch.object(ext, "prefetch", side_effect=AssertionError):
        assert ext.stage_assets(root, old, tasks, index, False) == ({"one":data["lfs_sha256"]}, ["two"])
        (root/"one").write_bytes(b"bad!")
        with pytest.raises(ValueError):
            ext.stage_assets(root, old, tasks, index, True)
    assert (old/"one").read_bytes() == b"abcd"


def test_output_freeze_is_idempotent_and_rejects_changed_plan(tmp_path):
    dest = tmp_path/"plan.json"
    ext.freeze(dest, {"v":1})
    ext.freeze(dest, {"v":1})
    with pytest.raises(ValueError):
        ext.freeze(dest, {"v":2})
    assert ext.read(dest) == {"v":1}


def debit():
    ids = [str(t) for t in range(25)]
    rows = [dict(task_id=t, call_id=i, port=8112) for i,t in enumerate(ids)]
    summary = dict(teacher=dict(http=25), teacher_http_calls=25, teacher_http_reserved=25,
                   passed=True, completed=25, per_task={t:[{}] for t in ids}, pipeline_commit="head")
    return summary, rows, ids, "head"


def test_teacher_budget_is_shared_and_persisted(tmp_path):
    args = debit()
    prior = native.track_b_debit(*args)
    assert native.CAP-prior == 2575
    native.write(tmp_path/"run_config.json", dict(teacher_http_limit=native.CAP-prior))
    def summarize(_):
        return {"8112":{"http_calls":0}}
    with patch.dict(sys.modules, native_http_meter=SimpleNamespace(summarize_native_http=summarize)):
        assert native.account(tmp_path)["combined_teacher_reserved"] == prior


@pytest.mark.parametrize("defect", ["duplicate", "unsealed", "wrong_port", "reserved"])
def test_mismatched_teacher_debits_stop_before_native(defect):
    summary, ledger, ids, head = debit()
    if defect == "duplicate":
        ledger[0]["call_id"] = ledger[-1]["call_id"]
    if defect == "wrong_port":
        ledger[0]["port"] = 8114
    if defect == "reserved":
        summary["teacher_http_reserved"] += 1
    if defect == "unsealed":
        summary["passed"] = False
    with pytest.raises(ValueError):
        native.track_b_debit(summary, ledger, ids, head)


def test_retry_unscored_once_after_receipt_only():
    miss = dict(status="unscored", native_score=None, baseline_preserved=True)
    history = {"a":[miss], "b":[dict(status="scored",native_score=0)], "c":[miss,miss], "d":[]}
    assert native.planned(list(history), history) == (1,["d"])
    assert native.planned(["a","b","c"], history) == (2,["a"])
    assert native.planned(["b","c"], history) == (None,[])
    miss["baseline_preserved"] = False
    with pytest.raises(ValueError):
        native.planned(["a"], history)


def test_bound_capture_path_adapter_has_single_permitted_lookup(tmp_path):
    root = native.CaptureRoot(tmp_path/"native_mas_train_35")
    assert root/"native_mas_train_54/attempts" == tmp_path/"native_mas_train_35/attempts"
    with pytest.raises(ValueError):
        root/"official_test"
