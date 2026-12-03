"""Use the native OSWorld Linux port lock without writing to the root disk."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat
import time
from unittest.mock import patch

SHARED_LOCK = Path("/tmp/docker_port_allocation.lck")


@contextmanager
def read_only_flock(path, timeout):
    from filelock import Timeout

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        identity = os.fstat(fd)
        if not stat.S_ISREG(identity.st_mode):
            raise RuntimeError(f"Expected an existing regular provider lock at {path}")
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Timeout(str(path))
                time.sleep(min(.05, max(0, deadline-time.monotonic())))
        if not os.path.samestat(identity, os.stat(path, follow_symlinks=False)):
            raise RuntimeError("Native port lock was replaced during acquisition")
        yield
    finally:
        os.close(fd)  # releases the flock; the original shared inode stays in place


@contextmanager
def native_provider_lock():
    """Install inside the GUI worker, across DesktopEnv construction and reset."""
    from desktop_env.providers.docker import provider

    def file_lock(path, timeout):
        if Path(path) != SHARED_LOCK:
            raise RuntimeError(f"Unexpected native provider lock path: {path}")
        return read_only_flock(path, timeout)

    with patch.object(provider, "FileLock", file_lock):
        yield
