"""Role-scoped local transport and durable teacher reservations for Stage 4."""
import contextlib
import contextvars
import fcntl
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch
from uuid import uuid4

from official_shadow_guard import Stop, append
from official_test_receipts import MeteredStudent

MODEL = 'Qwen/Qwen3.5-27B'
GUI_STEPS = {'click','left_double','right_single','drag','type','hotkey','scroll','wait','finished','impossible'}
FORBIDDEN = re.compile(r'\b(?:open_app|cli_run|edit_json|navigate|note_write|extract_info|(?:calc|impress|writer)_[\w*]+)\b', re.I)
SCOPE = contextvars.ContextVar('stage4_teacher_dispatch', default=False)
SNAPSHOT = contextvars.ContextVar('stage4_teacher_snapshot', default=None)


class RoleFirewall(MeteredStudent):
    def __init__(self, role, student_port):
        super().__init__()
        self.role = role
        self.student_port = student_port
        self.student_model = 'stage4-student' if student_port == 8114 else 'Qwen/Qwen3.5-9B'
        self.student_url = f'http://127.0.0.1:{student_port}/v1/chat/completions'

    def require_destination(self, host, port):
        if str(port) in ('8110','8112','8114'):
            student = (self.role == 'episode' and port == self.student_port and self.student_dispatch)
            teacher = self.role == 'teacher' and port == 8112 and SCOPE.get()
            if host != '127.0.0.1' or not (student or teacher):
                self.deny(f'Unscoped {self.role} access to {host}:{port}')
            if time.monotonic() >= self.deadline:
                raise TimeoutError('Model dispatch deadline expired')
            return
        if self.role in ('episode','teacher') and host not in (None,''):
            self.deny(f'Unexpected model worker network destination: {host}:{port}')
        super().require_destination(host,port)


def reserve(path, task, attempt, task_ids, task_limit, total_limit):
    """Append under the shared lock before dispatch; a killed worker cannot refund a request."""
    path = Path(path)
    if task not in task_ids:
        raise Stop('Unregistered teacher task')
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        rows = [json.loads(s) for s in f]
        if any(r['task_id'] not in task_ids for r in rows):
            raise Stop('Teacher reservation scope changed')
        if len(rows) >= total_limit or sum(r['task_id']==task for r in rows) >= task_limit:
            raise ValueError('Teacher HTTP limit reached')
        row = dict(call_id=uuid4().hex, task_id=task, attempt_id=attempt, unix=time.time(), port=8112)
        f.write(json.dumps(row)+'\n')
        f.flush()
        os.fsync(f.fileno())
        return row


def clean_prompt(messages, instruction=None):
    """Remove private MAS script menus/shortcuts and retain the student-visible task and image."""
    def gui(text):
        marker='__STAGE4_ORIGINAL_TASK__'
        masked=text.replace(instruction,marker) if instruction else text
        filtered='\n'.join(line for line in masked.split('\n') if not FORBIDDEN.search(line))
        return filtered.replace(marker,instruction) if instruction else filtered
    scoped=[]
    for message in messages:
        content=message.get('content')
        if isinstance(content,str):
            content=gui(content)
        elif isinstance(content,list):
            content=[dict(item,text=gui(item['text'])) if item.get('type')=='text' else item for item in content]
        scoped.append(dict(message,content=content))
    scope={'role':'system','content':'Use only screenshot-grounded clicks, double/right clicks, drag, typing, hotkeys, scroll or wait. To open or focus an application, use a visible dock/menu or a keyboard shortcut. Never execute commands or scripts.'}
    if scoped and scoped[0]['role']=='system' and isinstance(scoped[0]['content'],str):
        scoped[0]['content']=scope['content']+'\n'+scoped[0]['content']
        return scoped
    return [scope,*scoped]


@contextlib.contextmanager
def gui_policy(StructAgent, *, rejection_sink=None, instruction=None):
    """Mask native action menus, Step 0 focus and compiled actions inside one worker."""
    from mm_agents.structagent.core.actor import decomposer_actor as actor
    from openai.resources.chat.completions import Completions

    create=Completions.create
    parse=actor._parse_decomposer_response_with_diagnostics
    def completion(client,*args,**kwargs):
        if args or 'messages' not in kwargs or kwargs.get('tools'):
            raise Stop('Unexpected GUI-only API or undeclared tools')
        snap=SNAPSHOT.get()
        task=snap.data()['instruction'] if snap else instruction
        return create(client, **dict(kwargs,messages=clean_prompt(kwargs['messages'],task)))
    def parse_gui(*args,**kwargs):
        accepted,rejected=parse(*args,**kwargs)
        if rejected and rejection_sink is not None:
            rejection_sink(rejected)
        if rejected:
            return [],rejected  # never accept only the benign half of a mixed batch
        return accepted,rejected
    with (patch.object(actor,'_ALLOWED_ACTIONS',GUI_STEPS),
          patch.object(actor,'_parse_decomposer_response_with_diagnostics',parse_gui),
          patch.object(StructAgent,'_activate_app_for_domain',lambda self,env,domain: None),
          patch.object(Completions,'create',completion)):
        yield


@contextlib.contextmanager
def teacher_transport(fw, directory, config):
    """One worker sees a single snapshot at a time; intercept the actual SDK path and verify on-wire body."""
    from integrations.structagent import dagger as integration
    from openai._base_client import SyncAPIClient
    from mm_agents import model_endpoints
    from mm_agents.structagent.loop import StructAgent

    class ScopedMeter(integration.TeacherMeter):
        @contextlib.contextmanager
        def installed(self):
            send=SyncAPIClient._send_request
            def measured(client,req,*,stream,**kwargs):
                body=json.loads(req.content)
                if (str(req.url)!='http://127.0.0.1:8112/v1/chat/completions' or req.method!='POST'
                        or body.get('model')!=MODEL or stream or body.get('stream') or body.get('tools')):
                    fw.deny('Unexpected teacher transport')
                if time.monotonic()>=fw.deadline or self.budget.remaining('teacher_http_calls')<=0:
                    raise integration.TeacherAccessError('Teacher HTTP limit or deadline reached')
                snapshot=SNAPSHOT.get()
                if snapshot is None:
                    fw.deny('Teacher request outside a registered label')
                row=reserve(config['ledger'],directory.parent.name,directory.name,config['task_ids'],
                            config['teacher_http_per_task'],config['teacher_http_total'])
                row.update(snapshot_id=snapshot.id)
                self.budget.consume('teacher_http_calls')
                self.calls+=1
                stem=self.directory/row['call_id']
                stem.with_suffix('.request.json').write_bytes(req.content)
                start=time.monotonic()
                if start>=fw.deadline:
                    raise integration.TeacherAccessError('Teacher deadline reached before transport')
                receipt=dict(call_id=row['call_id'],status='failed',usage=None)
                append(directory/'teacher_http.jsonl',dict(row,event='dispatch'))
                token=SCOPE.set(True)
                try:
                    response=send(client,req,stream=False,**kwargs)
                    raw=response.json()
                    receipt.update(raw=raw,usage=raw.get('usage'),http_status=response.status_code,
                                   status='returned' if response.is_success else 'http_error')
                    return response
                except BaseException as exc:
                    receipt['error']=repr(exc)
                    raise
                finally:
                    SCOPE.reset(token)
                    receipt['elapsed_seconds']=time.monotonic()-start
                    self.receipts.append(receipt)
                    stem.with_suffix('.response.json').write_text(json.dumps(receipt))
                    append(directory/'teacher_http.jsonl',dict(row,event='terminal',**{
                        k:v for k,v in receipt.items() if k not in ('raw','call_id')}))
            with patch.object(SyncAPIClient,'_send_request',measured):
                yield

    # Only this dedicated snapshot worker sees these overrides. The native agent's
    # Step 0 focus helper cannot invoke a host/guest shortcut or bypass the actor.
    os.environ.update(VLLM_QWEN35_VL_URL='http://127.0.0.1:8112/v1', VLLM_QWEN35_27B_URL='http://127.0.0.1:8112/v1')
    native_label=integration.FusionTeacherBackend.label
    def scoped_label(backend,snapshot):
        token=SNAPSHOT.set(snapshot)
        try:
            return native_label(backend,snapshot)
        finally:
            SNAPSHOT.reset(token)
    def rejected(names):
        snap=SNAPSHOT.get()
        append(directory/'teacher_action_rejections.jsonl',dict(snapshot_id=snap.id,actions=names))
    with (gui_policy(StructAgent,rejection_sink=rejected),
          patch.object(integration.FusionTeacherBackend,'label',scoped_label),
          patch.dict(model_endpoints._REGISTRY,{'qwen35-vl':(MODEL,'http://127.0.0.1:8112/v1')}),
          patch.object(integration,'TeacherMeter',ScopedMeter)):
        yield
