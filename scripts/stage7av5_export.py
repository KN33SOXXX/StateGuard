"""Audit the registered four-task cohort, then reuse the frozen full-score exporter."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

RUNTIME = "c4449436c9dc99a17110d72769f4215bef75bf59"
CHECKPOINT = "d82004543d17bedddebf6e000352887eb50583867f885db846855d14d230cc08"
BASELINE = "779b6319d5bd4424e7e29d5eb7c61101f0af64c10b528f6eea4ceab05be30d62"
PAPER = Path("/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1")
ROOT = PAPER / "stage7a_v5_protocol_v2_sft"
PREVIOUS = PAPER / "stage7a_v4_protocol_v2_sft"
RUN = ROOT / "native_mas_train_54"
CODE = ROOT / "code"
DEPS = PREVIOUS / "tools/export_deps"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def four_task_gate(audit):
    rows = [row for attempts in audit["tasks"].values() for row in attempts]
    require(audit["smoke"] and len(audit["tasks"]) == 4 and audit["training_samples_written"] == 0,
            "Expected a four-task dry run")
    full = [row for row in rows if row["native_score"] == 1]
    full_total = sum(row["non_wait"] for row in full)
    full_compiled = sum(row["compiled_non_wait"] for row in full)
    totals = audit["totals"]
    total = totals["non_wait"]
    frame = audit["random_real_frame"] or {}
    all_ok = total > 0 and 100 * totals["compiled_non_wait"] >= 70 * total
    full_ok = full_total > 0 and 100 * full_compiled >= 80 * full_total
    passed = (total > 0 and totals["bound_non_wait"] == total
              and audit["missing_bound_pre_action_observation"] == 0 and (all_ok or full_ok)
              and frame.get("image_tokens") == 2040 and 0 < frame.get("total_tokens", 0) <= 8192
              and audit["modes"]["FINISH"] == totals["terminal_required"])
    return dict(audit, status="passed" if passed else "stopped", passed=passed,
                full_compilation_rate=full_compiled / full_total if full_total else None,
                full_non_wait=full_total, full_compiled_non_wait=full_compiled,
                combined_threshold_met=all_ok, full_threshold_met=full_ok)


def live_attempts(root, registered, cohort, checkpoint):
    """Read each native attempt exactly once, retaining unscored attempts in coverage."""
    require(len(cohort) == 4 and set(checkpoint["task_ids"]) == cohort <= registered.keys()
            and {p.name for p in (root / "attempts").iterdir()} == cohort,
            "Unexpected live gate membership")
    seen = {}
    for tid in sorted(cohort):
        task = registered[tid]
        receipts = [p for p in (root / "attempts" / tid).glob("*/attempt.json")]
        receipts.sort(key=lambda p: read(p)["attempt_number"])
        require(len(receipts) in (1, 2), "Invalid retry count")
        for number, path in enumerate(receipts, 1):
            info = read(path)
            folder = path.parent
            require(path.resolve() == path and info["task_id"] == tid and info["domain"] == task["domain"]
                    and info["run_commit"] == RUNTIME and info["attempt_id"] == folder.name
                    and info["attempt_number"] == number, "Incorrect native attempt registration")
            seen[folder.name] = digest(path)
            score = info["native_score"]
            native = folder / info["native_result_dir"]
            require(native.resolve(strict=True) == native and native.is_relative_to(folder),
                    "Unexpected native result location")
            result = native / "result.txt"
            if score is None:
                require(info["status"] == "unscored" and not result.exists(), "Ambiguous missing score")
            else:
                require(info["status"] == "scored" and type(score) in (float, int) and 0 <= score <= 1
                        and number == len(receipts) and float(result.read_text().strip()) == score,
                        "Score or retry disagrees with native evaluator")
            yield task, folder, native, score
    require(seen == checkpoint["attempt_sha256"], "Changed four-task checkpoint")


def verify_source():
    require(Path(os.environ["R7AV5_ROOT"]) == ROOT and Path(os.environ["SG_PAPER_ROOT"]) == PAPER,
            "Incorrect stage registration")
    head = subprocess.check_output(["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True).strip()
    require(head == RUNTIME and not subprocess.check_output(["git", "-C", str(CODE), "status", "--porcelain"]),
            "Frozen policy checkout changed")
    require(digest(ROOT / "s0_v2_canary_20/report.json") == BASELINE
            and digest(RUN / "checkpoints/batch_00.json") == CHECKPOINT, "Inherited evidence changed")
    cfg = read(RUN / "run_config.json")
    require(cfg["run_commit"] == RUNTIME and cfg["stage"] == "7A-v5" and cfg["route"] == "B"
            and cfg["baseline_sha256"] == BASELINE and cfg["capture_bound_observations"] is True
            and cfg["gui_only"] is False, "Wrong native collection")
    return cfg


@contextmanager
def export_binding():
    cfg = verify_source()
    sys.path[:0] = [str(CODE), str(CODE / "scripts"), str(DEPS)]
    from scripts import stage7av2_action_audit as compiler
    from stateguard.probes import stage7av4_protocol as protocol
    # Import only the offline row writer from the reviewed release. The protocol,
    # action compiler and their dependencies still come from the frozen checkout.
    with patch.object(sys, "path", [str(ROOT), *sys.path]):
        from release.scripts import stage7av2_native_export as exporter
    require(Path(exporter.__file__).resolve() == ROOT / "release/scripts/stage7av2_native_export.py"
            and Path(protocol.__file__).resolve() == CODE / "stateguard/probes/stage7av4_protocol.py",
            "Unexpected offline writer or runtime")

    original_attempts = exporter.attempts
    original_run = exporter.run
    inherited = read(RUN / "checkpoints/batch_00.json")
    require(cfg["batches"][0] == inherited["task_ids"], "Inherited cohort changed")

    def attempts(root, registered, smoke):
        require(root == RUN, "Wrong native dataset")
        if smoke:
            extra = [next(t for t, v in registered.items() if v["domain"] == domain)
                     for domain in ("libreoffice_writer", "libreoffice_impress")]
            require(cfg["batches"][1] == extra, "Expanded gate differs from manifest order")
            records = live_attempts(root, registered, set(inherited["task_ids"] + extra),
                                    read(RUN / "checkpoints/batch_01.json"))
        else:
            summary = read(root / "report.json")
            gate = read(root / "batch0_smoke.json")
            require(summary["run_commit"] == RUNTIME and summary["status"] == "complete"
                    and summary["export_permitted"] and summary["outcomes"]["full"] >= 8 and gate["passed"]
                    and gate["checkpoint_sha256"] == digest(root / "checkpoints/batch_01.json")
                    and four_task_gate(gate)["passed"], "Full export has not been released")
            records = original_attempts(root, registered, False)
        for task, folder, native, score in records:
            if task["id"] in inherited["task_ids"]:
                # The original image path participates in the sealed snapshot ID.
                source = PREVIOUS / root.name / folder.relative_to(root)
                expected = inherited["attempt_sha256"][folder.name]
                require(digest(source / "attempt.json") == digest(folder / "attempt.json") == expected,
                        "Original attempt metadata changed")
                native = source / native.relative_to(folder)
                require(source.resolve() == source and native.resolve() == native
                        and float((native / "result.txt").read_text().strip()) == score, "Original score changed")
                folder = source
            yield task, folder, native, score

    def run(*args, **kwargs):
        result = original_run(*args, **kwargs)
        return four_task_gate(result) if result["smoke"] else result

    with patch.object(compiler, "protocol", protocol), patch.multiple(
            exporter, STAGE=ROOT, TRAIN=RUN, DEST=ROOT / "dataset_sft_v2", STAGE_NAME="7A-v5",
            attempts=attempts, run=run):
        yield exporter, protocol


def main():
    require(sys.version_info[:3] == (3, 11, 15) and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "Use the CPU export environment")
    with export_binding() as (exporter, protocol):
        return exporter.main(sys.argv[1:], protocol=protocol)


if __name__ == "__main__":
    raise SystemExit(main())
