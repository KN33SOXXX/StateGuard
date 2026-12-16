import pytest
from scripts.stage8b_enrollment import _enroll, training_tasks
from stateguard.probes import stage7a_protocol


def candidate():
    tasks = [dict(id=str(i), task_id=str(i), domain="multi_apps", split="train", related_apps=[])
             for i in range(35)]
    return dict(task_ids=[t["id"] for t in tasks], tasks=tasks)


def test_registration_scoped_to_training():
    table = stage7a_protocol._registered_domains()
    initial = table.copy()
    binding = stage7a_protocol.binding
    with pytest.raises(RuntimeError):
        with _enroll(table, candidate()):
            assert stage7a_protocol._registered_domains()["15"] == "multi_apps"
            assert initial.items() <= table.items()
            assert binding is stage7a_protocol.binding
            raise RuntimeError("trial")
    assert table == initial


@pytest.mark.parametrize("change", [dict(split="test"), dict(domain="gimp"), dict(related_apps=["gimp"]),
                                     dict(id="1", task_id="1")])
def test_bad_enrollment(change):
    table = stage7a_protocol._registered_domains()
    doc = candidate()
    doc["tasks"][0].update(change)
    doc["task_ids"][0] = doc["tasks"][0]["id"]
    with pytest.raises(ValueError):
        with _enroll(table, doc):
            pytest.fail("Unexpected registration")


def test_only_pinned_extension(tmp_path):
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests/train_ext_35.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        with training_tasks(tmp_path):
            pytest.fail("Unverified manifest")
