"""Official OSWorld file cache, pinned by repository object ID. No model dependencies."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
import urllib.parse
import urllib.request

REVISION = "e28460ae734cb1b33901d232cef8747c20ccd677"
REPO = "xlangai/ubuntu_osworld_file_cache"
BASE = "https://huggingface.co/datasets/" + REPO + "/resolve/"
INDEX_SHA256 = "732f600a4db82c20105a7a1a4908b864294669d868aece51c3521b329b2dca4c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
        fp.write(encoded)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def safe_path(name):
    p = PurePosixPath(name)
    require(name and not p.is_absolute() and ".." not in p.parts and str(p) == name and "\\" not in name, "Unsafe relative path")
    return name


def load_index(path):
    require(digest(path) == INDEX_SHA256, "Pinned official HF index differs")
    index = read(path)
    require(index["revision"] == REVISION and index["repository"] == REPO, "Unexpected file cache repository")
    return index["files"]


def asset_path(url):
    require(url.startswith(BASE), "Only official OSWorld static inputs are eligible")
    tail = url[len(BASE):]
    version, path = tail.split("/", 1)
    require(version in ("main", REVISION) and "?" not in path and "#" not in path, "Unknown OSWorld static URL")
    return safe_path(urllib.parse.unquote(path))


def checked_hash(path, expected):
    require(path.is_file() and path.stat().st_size == expected["size"], f"Missing asset or size differs: {path}")
    record = hashlib.sha256()
    blob = hashlib.sha1()
    blob.update(f"blob {expected['size']}\x00".encode())
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            record.update(block)
            blob.update(block)
    sha = record.hexdigest()
    if "lfs_sha256" in expected:
        require(sha == expected["lfs_sha256"], f"LFS object hash differs: {path}")
    else:
        require(blob.hexdigest() == expected["git_blob_sha1"], f"Git object hash differs: {path}")
    return sha


def prefetch(paths, asset_root, index, jobs):
    """Fetch only selected immutable official files. A pre-existing corrupt file fails validation."""
    def fetch(name):
        dest = asset_root / safe_path(name)
        if dest.exists():
            return checked_hash(dest, index[name])
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = BASE + REVISION + "/" + urllib.parse.quote(name)
        for trial in range(4):
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                    tmp = Path(out.name)
                    with urllib.request.urlopen(url, timeout=65) as response:
                        shutil.copyfileobj(response, out, 1 << 20)
                sha = checked_hash(tmp, index[name])
                os.replace(tmp, dest)
                return sha
            except (OSError, ValueError) as exc:
                if trial == 3:
                    raise RuntimeError(f"Could not verify official asset {name}: {exc}") from exc
                time.sleep(2 ** trial)
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        return dict(zip(paths, pool.map(fetch, paths)))


def stage_task(manifest, task_id, asset_root, cache_root):
    tasks = [row for row in read(manifest)["tasks"] if row["id"] == task_id]
    require(len(tasks) == 1, "Expected exactly one matching task")
    row = tasks[0]
    target = cache_root / safe_path(task_id)
    target.mkdir(parents=True, exist_ok=True)
    required = {a["cache_name"]: a for a in row["offline_assets"]}
    require(not ({p.name for p in target.iterdir()} - set(required)), "Use a fresh session cache; unexpected cached outputs are present")
    for name, a in required.items():
        require(safe_path(name) == Path(name).name, "Cache filename must be flat")
        src = asset_root / safe_path(a["asset_path"])
        require(digest(src) == a["sha256"], "Static asset hash differs")
        dest = target / name
        if dest.exists():
            require(digest(dest) == a["sha256"], "Session cache hash differs")
            continue
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as out:
            tmp = Path(out.name)
            try:
                with src.open("rb") as fp:
                    shutil.copyfileobj(fp, out)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            require(digest(tmp) == a["sha256"], "Cache copy did not verify")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    return len(required)
