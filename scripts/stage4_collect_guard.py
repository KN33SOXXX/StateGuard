"""Role-scoped local transport and durable teacher reservations for Stage 4."""
import contextlib
import contextvars
import fcntl
import json
import os
from pathlib import Path
from collections import Counter
import re
import time
from unittest.mock import patch
from uuid import uuid4

from official_shadow_guard import Stop, append
from official_test_receipts import MeteredStudent
from integrations.structagent.gui_keyboard import actor_response_evidence, gui_keyboard_overlay, source_evidence

MODEL = 'Qwen/Qwen3.5-27B'
GUI_STEPS = {'click','left_double','right_single','right_click','drag','type','press','hotkey','scroll','wait','finished','impossible'}
FORBIDDEN = re.compile(r'\b(?:open_app|cli_run|edit_json|navigate|note_write|extract_info|(?:calc|impress|writer)_[\w*]+)\b', re.I)
SCOPE = contextvars.ContextVar('stage4_teacher_dispatch', default=False)
SNAPSHOT = contextvars.ContextVar('stage4_teacher_snapshot', default=None)
LAST_TEACHER_HTTP = contextvars.ContextVar('stage5c_latest_teacher_http', default=None)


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


def reservation_rows(path):
    """Readers see complete lines even while the other VM is appending a reservation."""
    try:
        reader = Path(path).open()
    except FileNotFoundError:
        return []
    with reader:
        fcntl.flock(reader, fcntl.LOCK_SH)
        return [json.loads(line) for line in reader]


def remaining_reservations(rows, task, task_ids, task_limit, total_limit, *,
                           step=None, early_cap=None, fair_floor=0, completed=(), pilot_ids=(), pilot_limit=None):
    by_task = Counter(r['task_id'] for r in rows)
    scope = set(task_ids)
    if task not in scope or not (set(by_task) | set(completed)) <= scope:
        raise Stop('Unregistered teacher task')
    room = min(task_limit - by_task[task], total_limit - len(rows))
    if pilot_limit is not None and task in pilot_ids:
        room = min(room, pilot_limit - sum(by_task[t] for t in pilot_ids))
    if fair_floor:
        other_open = scope - {task} - set(completed)
        protected = sum(max(0,fair_floor - by_task[t]) for t in other_open)
        room = min(room,total_limit-len(rows)-protected)
    if early_cap is not None and step < 5:
        room = min(room,early_cap-sum(r['task_id']==task and r['step']<5 for r in rows))
    return max(0,room)


def reserve(path, task, attempt, task_ids, task_limit, total_limit, *, step=None,
            early_cap=None, snapshot_id=None, fair_floor=0, completed=(), pilot_ids=(), pilot_limit=None):
    """Append under the shared lock before dispatch; a killed worker cannot refund a request."""
    path = Path(path)
    if task not in task_ids:
        raise Stop('Unregistered teacher task')
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        rows = [json.loads(s) for s in f]
        if not remaining_reservations(rows,task,task_ids,task_limit,total_limit,step=step,early_cap=early_cap,
                                      fair_floor=fair_floor,completed=completed,pilot_ids=pilot_ids,pilot_limit=pilot_limit):
            raise ValueError('Teacher reservation limit reached')
        row = dict(call_id=uuid4().hex, task_id=task, attempt_id=attempt, unix=time.time(), port=8112)
        if step is not None:
            row['step'] = step
        if snapshot_id is not None:
            row['snapshot_id'] = snapshot_id
        f.write(json.dumps(row)+'\n')
        f.flush()
        os.fsync(f.fileno())
        return row


class GuidedQuota:
    """Persistent, distinct logical and transport pools, including previous attempts."""
    def __init__(self, config, directory):
        self.config = config
        self.task, self.attempt = directory.parent.name, directory.name
        self.http_path = Path(config['ledger'])
        self.logical_path = self.http_path.with_name('teacher_query_ledger.jsonl')
        # A worker owns one wave. Only earlier finished waves have released unused shares.
        self.inherited = config.get('inherited_pilot', {})
        self.completed = set(self.inherited.get('task_ids', []))
        if self.task in self.completed:
            raise Stop('Cannot reserve a new query for a sealed pilot task')
        for path in self.http_path.parent.glob('attempts/*/*/attempt_disposition.json'):
            prior = json.loads(path.read_bytes())
            if prior['status'] in ('scored','unscored_exhausted'):
                self.completed.add(path.parent.parent.name)

    def logical(self, step):
        if type(step) is not int or not 0 <= step < self.config['limits']['decisions']:
            raise Stop('Invalid logical query decision index')
        return dict(task_ids=self.config['task_ids'],task_limit=self.config['limits']['teacher_queries'],
                    total_limit=self.config['teacher_queries_total']-self.inherited.get('logical_queries_reserved',0),step=step,early_cap=self.config['early_step_query_cap'])

    def physical(self):
        return dict(task_ids=self.config['task_ids'],task_limit=self.config['teacher_http_per_task'],
                    total_limit=self.config['teacher_http_total']-self.inherited.get('teacher_http_reserved',0),fair_floor=self.config['teacher_http_fair_floor'],
                    completed=self.completed,pilot_ids=self.config.get('batches',[[]])[0],
                    pilot_limit=self.config.get('pilot_http_limit'))

    def available(self, step, attempt_budget):
        if attempt_budget is not None and attempt_budget <= 0:
            return 0
        if not remaining_reservations(reservation_rows(self.http_path),self.task,**self.physical()):
            return 0
        logical = remaining_reservations(reservation_rows(self.logical_path),self.task,**self.logical(step))
        return min(logical,attempt_budget) if attempt_budget is not None else logical

    def reserve_query(self, step, snapshot_id):
        return reserve(self.logical_path,self.task,self.attempt,snapshot_id=snapshot_id,**self.logical(step))

    def reserve_http(self, snapshot_id):
        return reserve(self.http_path,self.task,self.attempt,snapshot_id=snapshot_id,**self.physical())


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
    scope={'role':'system','content':'Use only screenshot-grounded clicks, double/right clicks, drag, typing, single-key presses, hotkeys, scroll or wait. To open or focus an application, use a visible dock/menu or a keyboard shortcut. Never execute commands or scripts.'}
    if scoped and scoped[0]['role']=='system' and isinstance(scoped[0]['content'],str):
        scoped[0]['content']=scope['content']+'\n'+scoped[0]['content']
        return scoped
    return [scope,*scoped]


@contextlib.contextmanager
def gui_policy(StructAgent, *, rejection_sink=None, instruction=None, keyboard_sink=None, source_sink=None):
    """Mask native action menus, Step 0 focus and compiled actions inside one worker."""
    from mm_agents.structagent.core.actor import decomposer_actor as actor
    from mm_agents.structagent.core.actor import action_compile as compiler
    from openai.resources.chat.completions import Completions

    if source_sink is not None:
        source_sink(source_evidence(actor,compiler))
    create=Completions.create
    def completion(client,*args,**kwargs):
        if args or 'messages' not in kwargs or kwargs.get('tools'):
            raise Stop('Unexpected GUI-only API or undeclared tools')
        snap=SNAPSHOT.get()
        task=snap.data()['instruction'] if snap else instruction
        return create(client, **dict(kwargs,messages=clean_prompt(kwargs['messages'],task)))
    with (patch.object(actor,'_ALLOWED_ACTIONS',GUI_STEPS),
          gui_keyboard_overlay(actor,compiler,receipt_sink=keyboard_sink,get_call_id=LAST_TEACHER_HTTP.get),
          patch.object(StructAgent,'_activate_app_for_domain',lambda self,env,domain: None),
          patch.object(Completions,'create',completion)):
        parse=actor._parse_decomposer_response_with_diagnostics
        def parse_gui(*args,**kwargs):
            accepted,rejected=parse(*args,**kwargs)
            if rejected and rejection_sink is not None:
                rejection_sink(rejected)
            return ([],rejected) if rejected else (accepted,rejected)
        with patch.object(actor,'_parse_decomposer_response_with_diagnostics',parse_gui):
            yield


@contextlib.contextmanager
def teacher_transport(fw, directory, config):
    """One worker sees a single snapshot at a time; intercept the actual SDK path and verify on-wire body."""
    from integrations.structagent import dagger as integration
    from openai._base_client import SyncAPIClient
    from mm_agents import model_endpoints
    from mm_agents.structagent.loop import StructAgent
    managed = GuidedQuota(config,directory) if config.get('guided_collection') else None

    class ScopedMeter(integration.TeacherMeter):
        @contextlib.contextmanager
        def installed(self):
            send=SyncAPIClient._send_request
            def measured(client,req,*,stream,**kwargs):
                body=json.loads(req.content)
                if (str(req.url)!='http://127.0.0.1:8112/v1/chat/completions' or req.method!='POST'
                        or body.get('model')!=MODEL or stream or body.get('stream') or body.get('tools')):
                    fw.deny('Unexpected teacher transport')
                if (time.monotonic()>=fw.deadline or self.calls>=self.max_calls
                        or self.budget.remaining('teacher_http_calls')<=0):
                    raise integration.TeacherAccessError('Teacher HTTP limit or deadline reached')
                snapshot=SNAPSHOT.get()
                if snapshot is None:
                    fw.deny('Teacher request outside a registered label')
                row=(managed.reserve_http(snapshot.id) if managed else
                     reserve(config['ledger'],directory.parent.name,directory.name,config['task_ids'],
                             config['teacher_http_per_task'],config['teacher_http_total']))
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
                    LAST_TEACHER_HTTP.set(row['call_id'])
                    if any(m.get('role')=='system' and isinstance(m.get('content'),str)
                           and '[GUI-ONLY] Emit exactly one JSON object' in m['content']
                           for m in body.get('messages',[])):
                        choices=(receipt.get('raw') or {}).get('choices') or []
                        content=(choices[0].get('message') or {}).get('content') if choices else None
                        append(directory/'keyboard_compile.jsonl',dict(
                            event='actor_response',call_id=row['call_id'],snapshot_id=snapshot.id,
                            http_status=receipt['status'],**actor_response_evidence(content)))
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
    def keyboard(row):
        append(directory/'keyboard_compile.jsonl',dict(row,snapshot_id=SNAPSHOT.get().id))
    def sources(row):
        (directory/'keyboard_runtime.json').write_text(json.dumps(row)+'\n')
    with (gui_policy(StructAgent,rejection_sink=rejected,keyboard_sink=keyboard,source_sink=sources),
          patch.object(integration.FusionTeacherBackend,'label',scoped_label),
          patch.dict(model_endpoints._REGISTRY,{'qwen35-vl':(MODEL,'http://127.0.0.1:8112/v1')}),
          patch.object(integration,'TeacherMeter',ScopedMeter)):
        yield
