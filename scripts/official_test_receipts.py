"""Stage 3A student transport receipts and exact experiment-owned Docker lifetimes."""
from contextlib import contextmanager
from datetime import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch
from urllib import request
from urllib.error import HTTPError
from uuid import uuid4

from official_shadow_guard import LABEL, STUDENT, Firewall, Stop, append, baseline, read


SAMPLING = dict(enable_thinking=False, temperature=0.0, top_p=1.0, max_tokens=512, seed=0)
RUN = 'org.stateguard.osworld.official-test-commit'


def archive(path, body):
    with gzip.open(path, 'xb', compresslevel=1) as f:
        f.write(body)
    return hashlib.sha256(body).hexdigest()


class MeteredStudent(Firewall):
    student_url = STUDENT
    student_model = 'Qwen/Qwen3.5-9B'
    student_port = 8110

    @contextmanager
    def student(self):
        original = request.urlopen
        directory = self.receipt.parent
        bodies = directory/'http_io'
        bodies.mkdir()
        def dispatch(req, *args, **kwargs):
            if not isinstance(req, request.Request) or req.full_url != self.student_url or req.get_method() != 'POST':
                return original(req, *args, **kwargs)
            remaining = self.deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('S0 cutoff reached')
            body = json.loads(req.data)
            if (body.get('model')!=self.student_model or body.get('stream') or
                    body.get('temperature') != SAMPLING['temperature'] or
                    body.get('max_tokens') != SAMPLING['max_tokens'] or
                    body.get('chat_template_kwargs',{}).get('enable_thinking') is not False):
                self.deny('Frozen native S0 request differs from run_config')
            body.update(seed=SAMPLING['seed'], top_p=SAMPLING['top_p'])
            req.data = json.dumps(body,ensure_ascii=False).encode('utf-8')
            self.calls += 1
            identity = dict(call=self.calls, request_id=uuid4().hex, endpoint=self.student_port)
            stem = f"{self.calls:03d}"
            req_path = bodies/(stem+'.request.json.gz')
            req_sha = archive(req_path,req.data)
            remaining = self.deadline-time.monotonic()
            if remaining<=0:
                self.calls-=1
                raise TimeoutError('S0 cutoff reached before transport dispatch')
            append(self.receipt,dict(identity,event='dispatch',unix=time.time(),sampling=SAMPLING,
                    request_path=str(req_path.relative_to(directory)),request_sha256=req_sha))
            start = time.monotonic()
            kwargs['timeout'] = min(kwargs.get('timeout',120),remaining)
            self.student_dispatch=True
            raw=None
            status=None
            final = dict(identity,event='error',prompt_tokens=None,completion_tokens=None)
            try:
                with original(req,*args,**kwargs) as resp:
                    status=resp.status
                    raw=resp.read()
                parsed=json.loads(raw)
                usage=parsed.get('usage') or {}
                for key in ('prompt_tokens','completion_tokens'):
                    if type(usage.get(key))==int and usage[key]>=0:
                        final[key]=usage[key]
                final['event']='returned'
                return io.BytesIO(raw)
            except BaseException as exc:
                if isinstance(exc, HTTPError):
                    status=exc.code
                    try:
                        raw=exc.read()
                    except (TimeoutError,OSError):
                        pass
                final.update(event='interrupted' if isinstance(exc,(TimeoutError,KeyboardInterrupt,SystemExit)) else 'error',
                             error=repr(exc))
                raise
            finally:
                self.student_dispatch=False
                final.update(unix=time.time(),elapsed_seconds=time.monotonic()-start,http_status=status)
                if raw is not None:
                    path=bodies/(stem+'.response.json.gz')
                    final.update(response_path=str(path.relative_to(directory)),response_sha256=archive(path,raw))
                append(self.receipt,final)
        with patch.object(request,'urlopen',dispatch):
            yield


def vm_rows(directory):
    path=directory/'vm_lifecycle.jsonl'
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def docker_time(value):
    if not value or value.startswith('0001-'):
        return None
    match=re.fullmatch(r'(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})',value)
    if not match:
        raise Stop(f'Unrecognized Docker timestamp: {value}')
    # Python 3.10 accepts microseconds, while Docker normally emits RFC3339Nano.
    base,fraction,zone=match.groups()
    instant=datetime.fromisoformat(base+('+00:00' if zone=='Z' else zone))
    return instant.timestamp()+(int(fraction)/10**len(fraction) if fraction else 0)


def log_vm(directory,event,stamp,container=None,**detail):
    append(directory/'vm_lifecycle.jsonl',dict(event=event,unix=stamp,container_id=container,
           attempt_id=directory.name,**detail))


def validate_owned(container, directory, commit):
    cid = container.id
    if (not re.fullmatch(r'[0-9a-f]{64}',cid) or cid in baseline()[0] or
            container.labels.get(LABEL)!=directory.name or container.labels.get(RUN)!=commit):
        raise Stop('Container ownership differs from protected original inventory or experiment')
    name=container.name
    receipts=vm_rows(directory)
    if not any(x['event']=='create_requested' and x['name']==name for x in receipts):
        raise Stop('Container name was never reserved by this attempt')
    known = [r['container_id'] for r in receipts if r.get('name')==name and r.get('container_id')]
    if known and set(known)!={cid}:
        raise Stop('Container ID differs from its creation receipt')
    return receipts


def vm_creation(container,directory):
    attrs=container.attrs
    devices=attrs['HostConfig'].get('Devices') or []
    kvm=any(d.get('PathOnHost')=='/dev/kvm' and d.get('PathInContainer')=='/dev/kvm' for d in devices)
    log_vm(directory,'created',docker_time(attrs['Created']),container.id,name=container.name,
           devices=devices,kvm=kvm,image_id=attrs['Image'],image_name=attrs['Config']['Image'])
    return kvm


def record_started(container,directory,commit):
    container.reload()
    rows=validate_owned(container,directory,commit)
    if any(x['event']=='start' and x['container_id']==container.id for x in rows):
        return
    stamp=docker_time(container.attrs.get('State',{}).get('StartedAt'))
    if stamp is not None:
        log_vm(directory,'start',stamp,container.id,name=container.name)


def remove_owned(container,directory,commit):
    container.reload()
    rows=validate_owned(container,directory,commit)
    if not any(x['event']=='created' and x['container_id']==container.id for x in rows):
        vm_creation(container,directory)
    record_started(container,directory,commit)
    # Never run the native remove() or stop() followed by remove(). Both routes use this exact command.
    completed=subprocess.run(['docker','rm','-f','-v',container.id],check=True,capture_output=True,text=True)
    if completed.stdout.strip()!=container.id:
        raise Stop('Docker removal receipt did not name the exact requested immutable ID')
    log_vm(directory,'removed',time.time(),container.id,name=container.name,command=completed.args)


@contextmanager
def own_provider_lifecycle(directory, commit, ContainerCollection, Container):
    create, start=ContainerCollection.create,Container.start
    removed=set()
    sequence=0
    def owned_create(self,*args,**kwargs):
        nonlocal sequence
        if (kwargs.get('labels') or {}).get(LABEL)!=directory.name:
            raise Stop('Docker create lacks current native worker ownership')
        sequence+=1
        name=f'sg3a-{directory.name}-{sequence}'
        kwargs.update(name=name,labels={**kwargs['labels'],RUN:commit})
        log_vm(directory,'create_requested',time.time(),name=name)
        obj=create(self,*args,**kwargs)
        obj.reload()
        validate_owned(obj,directory,commit)
        if not vm_creation(obj,directory):
            raise Stop('Real VM must expose /dev/kvm')
        return obj
    def owned_start(self,*args,**kwargs):
        validate_owned(self,directory,commit)
        result=start(self,*args,**kwargs)
        record_started(self,directory,commit)
        return result
    def owned_remove(self,*args,**kwargs):
        if self.id not in removed:
            remove_owned(self,directory,commit)
            removed.add(self.id)
    with (patch.object(ContainerCollection,'create',owned_create),patch.object(Container,'start',owned_start),
          patch.object(Container,'stop',owned_remove),patch.object(Container,'remove',owned_remove)):
        yield


def cleanup_attempt(client,directory,commit):
    for obj in client.containers.list(all=True,filters={'label':LABEL+'='+directory.name}):
        remove_owned(obj,directory,commit)
    rows=vm_rows(directory)
    created={x['container_id'] for x in rows if x['event']=='created'}
    removed={x['container_id'] for x in rows if x['event']=='removed'}
    if created!=removed:
        raise Stop('VM lifetime missing a verified docker rm -f -v receipt')


@contextmanager
def score_meter(directory,profile,head):
    """Observe the actual encoded classifier input and native per-window latency without re-encoding."""
    import os
    from stateguard.dagger import frozen_detector as frozen
    from stateguard.dagger import stagnation
    from stateguard.dagger.contracts import Journal
    from official_shadow import process_identity

    encoded = {}
    identity=process_identity()
    native_encode=frozen.encode_window
    native_score=stagnation.FrozenScorer.score
    native_update=stagnation.Controller.update
    native_append=Journal.append
    decision=None
    count=0
    path=directory/'score_samples.jsonl'
    path.touch(exist_ok=False)

    def observe_tokens(*args,**kwargs):
        ids=native_encode(*args,**kwargs)
        encoded['tokens']=len(ids)
        return ids

    def score(self,*args,**kwargs):
        encoded['start_unix']=time.time()
        encoded['start_monotonic']=time.monotonic()
        try:
            return native_score(self,*args,**kwargs)
        finally:
            encoded['end_unix']=time.time()
            encoded['end_monotonic']=time.monotonic()

    def record(self,name,row):
        nonlocal decision
        if name=='decisions_started.jsonl':
            decision=row['decision_id']
        return native_append(self,name,row)

    def update(self,**kwargs):
        nonlocal count
        encoded.clear()
        row=native_update(self,**kwargs)
        if row and row['status']=='scored':
            if not {'tokens','start_unix','end_unix'}<=encoded.keys():
                raise Stop('Native scorer returned a score without original input/timing receipts')
            ts=self.scorer._model.torch
            threads,interop=ts.get_num_threads(),ts.get_num_interop_threads()
            if profile=='16' and threads!=16:
                raise Stop('Realized detector thread count differs from Config 2')
            append(path,dict(encoded,window_id=row['window_id'],scope=row['scope'],attempt_id=directory.name,
                    pid=os.getpid(),process_identity=identity,first_in_process=count==0,
                    task_id=directory.parent.name,thread_profile=profile,run_commit=head,decision_id=decision,
                    model_score_seconds=row['model_score_seconds'],torch_threads=threads,
                    torch_interop_threads=interop,unix=encoded['end_unix'],monotonic=encoded['end_monotonic'],
                    p_stagnant=row['p_stagnant'],status=row['status']))
            count+=1
        return row
    with (patch.object(frozen,'encode_window',observe_tokens),patch.object(stagnation.FrozenScorer,'score',score),
          patch.object(Journal,'append',record),patch.object(stagnation.Controller,'update',update)):
        yield
