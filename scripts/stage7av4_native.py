"""Version-bound live capture, smoke validation and strict export for 7A-v4."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts import stage7av3_native as previous

ROOT = previous.PAPER / "stage7a_v4_protocol_v2_sft"
STAGE = "7A-v4"
SMOKE_COMPILE_PERCENT = 75


@contextmanager
def installation():
    with patch.multiple(previous, ROOT=ROOT, RUN=ROOT / "native_mas_train_54",
                        DEST=ROOT / "dataset_sft_v2", STAGE_NAME=STAGE, ROOT_ENV="R7AV4_ROOT",
                        PROTOCOL="stateguard.probes.stage7av4_protocol", SMOKE_COMPILE_PERCENT=SMOKE_COMPILE_PERCENT):
        yield


def verify_source():
    with installation():
        previous.verify_source()


@contextmanager
def export_binding():
    with installation(), previous.export_binding() as binding:
        yield binding


def main():
    with installation():
        return previous.main()


if __name__ == "__main__":
    raise SystemExit(main())
