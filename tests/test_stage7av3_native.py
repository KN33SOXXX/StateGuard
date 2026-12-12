"""Exercise the inherited native/export entry points without a VM or model."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7av3_native as native
from scripts import stage7av2_action_audit as compiler
from scripts import stage7av2_native_export as exporter
from stateguard.probes import stage7a_protocol, stage7av3_protocol


def test_export_uses_online_v3_policy_and_restores_the_historical_api():
    historical = exporter.TRAIN
    with native.export_binding() as (active, protocol):
        assert active.TRAIN == native.RUN and active.DEST == native.DEST
        assert active.STAGE_NAME == "7A-v3" and protocol is stage7av3_protocol
        assert compiler.protocol is exporter.Renderer(None, protocol=protocol).protocol is protocol
    assert exporter.TRAIN == historical and exporter.STAGE_NAME == "7A-v2"
    assert compiler.protocol is exporter.Renderer(None).protocol is stage7a_protocol


def test_full_export_rejects_unreleased_54_task_run(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "RUN", tmp_path)
    monkeypatch.setattr(native, "verify_source", lambda: None)
    monkeypatch.setattr(sys, "argv", ["stage7av3_native.py", "export"])
    (tmp_path/"report.json").write_text(json.dumps({"status":"complete","export_permitted":False}))
    with pytest.raises(ValueError, match="Strict export gate"):
        native.main()
    assert not (tmp_path/"train.jsonl").exists()


def test_smoke_routes_to_cpu_export_with_registered_v3_policy(monkeypatch):
    monkeypatch.setattr(native, "verify_source", lambda: None)
    monkeypatch.setattr(sys, "argv", ["stage7av3_native.py", "export", "--dry-run-include-nonzero"])
    with patch.object(exporter, "main", return_value=2) as run:
        assert native.main() == 2
    run.assert_called_once_with(["--dry-run-include-nonzero"],protocol=stage7av3_protocol)
