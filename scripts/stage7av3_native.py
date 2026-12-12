"""Route bound native capture and SFT export through the released 7A-v3 protocol."""
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts.stage7a_native_mas_to_v2_export import PAPER, read, require, sha

ROOT = PAPER / "stage7a_v3_protocol_v2_sft"
RUN = ROOT / "native_mas_train_54"
DEST = ROOT / "dataset_sft_v2"
STAGE_NAME = "7A-v3"
ROOT_ENV = "R7AV3_ROOT"
PROTOCOL = "stateguard.probes.stage7av3_protocol"
SMOKE_COMPILE_PERCENT = 80


def verify_source():
    require(os.environ.get(ROOT_ENV) == str(ROOT) and os.environ.get("SG_PAPER_ROOT") == str(PAPER)
            and CODE == ROOT / "code" and CODE.resolve() == CODE, "Unregistered 7A-v3 native entry point")
    cfg = read(RUN / "run_config.json")
    head = subprocess.check_output(["git","-C",str(CODE),"rev-parse","HEAD"], text=True).strip()
    files = subprocess.check_output(["git","-C",str(CODE),"status","--porcelain"])
    baseline = ROOT / "s0_v2_canary_20/report.json"
    gate = ROOT / "s0_v2_canary_20/gate_04.json"
    paired = read(baseline)
    require(not files and cfg["run_commit"] == paired["run_commit"] == head and cfg["stage"] == STAGE_NAME
            and cfg["baseline_sha256"] == sha(baseline.read_bytes()) and paired["status"] == "complete"
            and len(paired["native_scores"]) == 20 and read(gate)["passed"] is True
            and paired["gate_sha256"] == sha(gate.read_bytes()), "Unreleased native collection or baseline")


@contextmanager
def export_binding():
    from scripts import stage7av2_action_audit as compiler, stage7av2_native_export as exporter
    protocol = importlib.import_module(PROTOCOL)
    with patch.object(compiler, "protocol", protocol), patch.multiple(
            exporter, STAGE=ROOT, TRAIN=RUN, DEST=DEST, STAGE_NAME=STAGE_NAME,
            SMOKE_COMPILE_PERCENT=SMOKE_COMPILE_PERCENT):
        yield exporter, protocol


def main():
    verify_source()
    if sys.argv[1:2] == ["worker"]:
        from scripts import stage7av2_native_worker as worker, stage7av2_action_audit as compiler
        protocol = importlib.import_module(PROTOCOL)
        with patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]]), patch.object(
                compiler, "protocol", protocol), patch.multiple(
                worker, ROOT=ROOT, RUN=RUN, STAGE_NAME=STAGE_NAME, ROOT_ENV=ROOT_ENV):
            return worker.main()
    require(sys.argv[1:2] == ["export"], "Expected worker or export")
    with export_binding() as (exporter, protocol):
        if sys.argv[2:] != ["--dry-run-include-nonzero"]:
            native = read(RUN / "report.json")
            require(native["status"] == "complete" and native["export_permitted"] is True
                    and native["run_commit"] == read(RUN / "run_config.json")["run_commit"]
                    and len(native["tasks"]) == 54 and sum(t["native_score"] == 1 for t in native["tasks"].values()) >= 8
                    and read(RUN / "batch0_smoke.json")["passed"] is True, "Strict export gate has not passed")
        return exporter.main(sys.argv[2:], protocol=protocol)


if __name__ == "__main__":
    raise SystemExit(main())
