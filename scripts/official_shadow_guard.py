"""Server A stage-2 isolation, network receipt and observer instrumentation."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import asdict
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
from urllib.parse import urlsplit
from urllib import request

PAPER = Path('/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1')
GUI = Path('/data/qin/projects/StructAgent-base26-stagnation60-20261123/env')
CODE = PAPER/'official_v1_code'
STAGE = PAPER/'stage2_calibration'
LABEL = 'org.stateguard.osworld.official-shadow-attempt'
STUDENT = 'http://127.0.0.1:8110/v1/chat/completions'
VERSION = 'post-action-policy-v3-active'


class Stop(BaseException):
    """A hard boundary which cannot be consumed as an invalid model proposal."""


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    temporary = path.with_suffix('.new')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def append(path, data):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def require_host():
    if (socket.gethostname().split('.')[0] != 'micl-jotyssvr3' or
            sys.version_info[:3] != (3, 10, 22) or Path(sys.prefix) != GUI):
        raise Stop('Use the server A GUI Python 3.10.22 environment')
    if os.environ.get('SG_PAPER_ROOT') != str(PAPER) or PAPER.resolve() != PAPER:
        raise Stop('Unexpected experiment root')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not sys.dont_write_bytecode:
        raise Stop('Start with CUDA_VISIBLE_DEVICES empty and Python -B')


def isolate(*, calibration_threads=True):
    require_host()
    paths = dict(TMPDIR='tmp', TEMP='tmp', TMP='tmp',
                 HF_HOME='cache/hf', TORCH_HOME='cache/torch', TRITON_CACHE_DIR='cache/triton',
                 XDG_CACHE_HOME='cache/xdg', VLLM_CACHE_ROOT='cache/vllm',
                 MPLCONFIGDIR='cache/matplotlib', NUMBA_CACHE_DIR='cache/numba',
                 XDG_CONFIG_HOME='cache/xdg-config', XDG_DATA_HOME='cache/xdg-data')
    for key, name in paths.items():
        path = (PAPER/name).resolve()
        if not path.is_relative_to(PAPER):
            raise Stop(f'Unsafe cache path {path}')
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    for key in list(os.environ):
        if key.lower().endswith('_proxy') or key.startswith(('VLLM_QWEN', 'DOCKER_HOST', 'OSWORLD_VM_PATH')):
            os.environ.pop(key)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                      CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false',
                      NO_PROXY='*')
    if calibration_threads:
        os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tempfile.tempdir = str(PAPER/'tmp')


class Firewall:
    def __init__(self, receipt=None, deadline=0):
        self.receipt = receipt
        self.deadline = deadline
        self.student_dispatch = False
        self.violation = None
        self.calls = 0

    def deny(self, message):
        if self.violation is not None:
            write(self.violation, dict(reason=message, unix=time.time()))
        raise Stop(message)

    def require_destination(self, host, port):
        if str(port) == '8112':
            self.deny('Teacher port blocked')
        if str(port) == '8110' and (not self.student_dispatch or host != '127.0.0.1'):
            self.deny('Unscoped student endpoint access blocked')
        if str(port) == '8110' and time.monotonic() >= self.deadline:
            raise TimeoutError('S0 decision cutoff elapsed')
        if host == 'localhost' or host in (None, ''):
            return
        try:
            if ipaddress.ip_address(host).is_loopback:
                return
        except ValueError:
            pass
        self.deny(f'External host blocked: {host!r}')

    def audit(self, event, args):
        if event in {'socket.connect', 'socket.sendto'} and isinstance(args[1], tuple):
            self.require_destination(*args[1][:2])
        elif event == 'socket.getaddrinfo':
            self.require_destination(*args[:2])
        elif event == 'urllib.Request':
            url = urlsplit(args[0])
            if url.scheme in {'http', 'https'}:
                self.require_destination(url.hostname, url.port)
                if url.port == 8110 and (args[0] != STUDENT or args[3] != 'POST'):
                    self.deny('Student URL or method outside S0 scope')
        elif event == 'open':
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                check_write(args[0])
        elif event == 'os.mkdir':
            if not Path(os.fsdecode(args[0])).is_dir():
                check_write(args[0])
        elif event in {'os.remove', 'os.rmdir', 'os.rename', 'os.link', 'os.symlink'}:
            for path in (args[:2] if event == 'os.rename' else
                         [args[1] if event in {'os.link','os.symlink'} else args[0]]):
                check_write(path)

    @contextmanager
    def student(self):
        original = request.urlopen
        def dispatch(req, *args, **kwargs):
            if not isinstance(req, request.Request) or req.full_url != STUDENT or req.get_method() != 'POST':
                return original(req, *args, **kwargs)
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('S0 decision cutoff elapsed')
            body = json.loads(req.data)
            if body.get('model') != 'Qwen/Qwen3.5-9B' or body.get('stream'):
                self.deny('Unexpected S0 request')
            self.calls += 1
            append(self.receipt, dict(call=self.calls, event='dispatch', endpoint=8110, unix=time.time()))
            kwargs['timeout'] = min(kwargs.get('timeout',120), remaining)
            self.student_dispatch = True
            try:
                return original(req, *args, **kwargs)
            finally:
                self.student_dispatch = False
        with patch.object(request, 'urlopen', dispatch):
            yield


def check_write(target):
    if isinstance(target, (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(target)).resolve()
        if path != Path('/dev/null') and not path.is_relative_to(PAPER):
            raise Stop(f'Host write outside experiment: {path}')


def resource_check():
    disk = subprocess.check_output(['df','-h','/'], text=True)
    mem = subprocess.check_output(['free','-g'], text=True)
    fs = os.statvfs('/')
    free = fs.f_bavail * fs.f_frsize
    ram = next(int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()
               if r.startswith('MemAvailable:'))
    if free < 4*2**30 or ram < 15*2**30:
        raise Stop(f'Insufficient resources: {disk}\n{mem}')
    return dict(df=disk, free=mem, root_available_bytes=free, memory_available_bytes=ram)


def split_inventory(containers, baseline, ours):
    all_ids, running = baseline
    found = {c.id for c in containers if LABEL not in c.labels}
    live = {c.id for c in containers if LABEL not in c.labels and c.status == 'running'}
    added = [c for c in containers if LABEL in c.labels]
    if (len(all_ids) != 40 or len(running) != 37 or found != all_ids or live != running or
            len(added) > 2 or any(c.labels[LABEL] not in ours or c.id in all_ids for c in added)):
        raise Stop('Original container inventory or authorized concurrency changed')
    return added


def baseline():
    return tuple(set((PAPER/'alignment'/name).read_text().split())
                 for name in ('initial_container_ids.txt','initial_running_ids.txt'))


def inventory(client, ours):
    return split_inventory(client.containers.list(all=True), baseline(), set(ours))


def cleanup(client, ours):
    # Only immutable IDs returned for the exact attempt label, excluding every original ID.
    originals = baseline()[0]
    for attempt_id in ours:
        for c in client.containers.list(all=True, filters={'label': LABEL+'='+attempt_id}):
            if c.labels.get(LABEL) != attempt_id or c.id in originals:
                raise Stop('Container cleanup ownership mismatch')
            c.remove(force=True)


@contextmanager
def record_controller(Controller, Journal, destination):
    """Add the actual action to the native signal; log resets synchronously in source order."""
    sequence = 0
    decision = None
    def emit(kind, fields):
        nonlocal sequence
        append(destination, dict(fields, kind=kind, record_index=sequence, decision_id=decision,
                                 decision_index=int(decision.rsplit(':',1)[1]) if decision else None))
        sequence += 1
    old_journal, old_reset = Journal.append, Controller.reset_counts
    def journal(self, file, row):
        nonlocal decision
        if file == 'decisions_started.jsonl':
            decision = row['decision_id']
        return old_journal(self, file, row)
    def reset(self):
        result = old_reset(self)
        emit('reset_counts', dict(scope=asdict(self.scope) if self.scope else None))
        return result
    def instrument(method, kind):
        def observed(self, **kwargs):
            row = method(self, **kwargs)
            if row is None:
                raise Stop('Unexpected duplicate/missing controller window')
            row['action'] = deepcopy(kwargs.get('action'))
            emit(kind, row)
            return row
        return observed
    with ExitStack() as stack:
        stack.enter_context(patch.object(Journal,'append',journal))
        stack.enter_context(patch.object(Controller,'reset_counts',reset))
        stack.enter_context(patch.object(Controller,'update',instrument(Controller.update,'update')))
        stack.enter_context(patch.object(Controller,'record_probe',instrument(Controller.record_probe,'probe')))
        yield
