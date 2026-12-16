"""Enroll the hash-pinned training extension for acquisition and offline replay only."""
from contextlib import contextmanager
from hashlib import sha256
import json
from unittest.mock import patch

EXT_SHA = "9c296bdafe77b381a11b7bee808684e50e3623ff5bb9c155c4395a0b36a203d5"


@contextmanager
def training_tasks(root):
    """Extend only the cached id to domain data, with no changes to any binding function."""
    from stateguard.probes import stage7a_protocol
    raw = (root / "manifests/train_ext_35.json").read_bytes()
    if sha256(raw).hexdigest() != EXT_SHA:
        raise ValueError("Training extension checksum mismatch")
    doc = json.loads(raw)
    with _enroll(stage7a_protocol._registered_domains(), doc):
        yield


@contextmanager
def _enroll(original, doc):
    rows = doc["tasks"]
    extra = {t["id"]: t["domain"] for t in rows}
    if (len(original) != 134 or list(extra) != doc["task_ids"] or len(extra) != len(rows)
            or len(extra) != 35 or original.keys() & extra.keys()
            or any(t["split"] != "train" or t["id"] != t["task_id"] or "gimp" in t["related_apps"]
                   or t["domain"] not in {"multi_apps", "libreoffice_calc", "libreoffice_impress"}
                   for t in rows)):
        raise ValueError("Unexpected training registration")
    with patch.dict(original, extra):
        yield
