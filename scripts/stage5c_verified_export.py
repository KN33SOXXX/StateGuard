"""Join verified training decisions to original, canonical GUI and teacher receipts."""
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from xml.etree import ElementTree

from stateguard.dagger.contracts import Snapshot, canonical
from stateguard.dagger.teacher import TeacherLabel


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def full(score):
    return type(score) in (float, int) and score == 1.0


def table_words(doc):
    ns = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    with ZipFile(doc) as z:
        body = ElementTree.fromstring(z.read('word/document.xml')).find(ns+'body')
    return [[[''.join(t.text or '' for t in cell.iter(ns+'t')) for cell in row.findall(ns+'tc')]
             for row in table.findall(ns+'tr')] for table in body.findall(ns+'tbl')]


def task_semantics(task, data, desktop, native_root):
    """The colored-word grader can award a vacuous 1 after all table words have been deleted."""
    f = (native_root / task['task_path']).resolve()
    if not f.is_relative_to(native_root) or sha(f) != task['task_sha256']:
        raise ValueError('Frozen training task changed')
    cfg = read(f)['evaluator']
    if cfg.get('func') != 'evaluate_colored_words_in_tables':
        return {'evaluator':cfg.get('func'), 'task_sha256':task['task_sha256']}
    gold, result = cfg['expected']['dest'], cfg['result']['dest']
    asset = next((a for a in task['offline_assets'] if a['role'] == 'evaluator_reference' and a['cache_name'] == gold),None)
    folder = desktop/'cache'/data['task_id']
    try:
        if not asset or sha(folder/gold) != asset['sha256']:
            return None
        reference = table_words(folder/gold)
        if (not any(cell.strip() for table in reference for row in table for cell in row)
                or table_words(folder/result) != reference):
            return None
    except (OSError, KeyError, ValueError, BadZipFile, ElementTree.ParseError):
        return None
    return {'evaluator':cfg['func'], 'task_sha256':task['task_sha256'], 'gold_sha256':asset['sha256'],
            'validated_table_words':True,'result_sha256':sha(folder/result)}


class VerifiedCollection:
    def __init__(self, records, manifest, native_root):
        self.root, self.native_root = records.parent, native_root
        cfg = read(self.root/'run_config.json')
        index = read(self.root/'canonical_attempts.json')
        if (records.name != 'export_input.jsonl' or cfg.get('verified_teacher_progress') is not True
                or cfg.get('run_stage') != '5C'
                or not cfg.get('run_commit') or cfg['run_commit'] != index['run_commit']
                or sha(manifest) != index['manifest_sha256'] or sha(manifest) != cfg['manifest_sha256']):
            raise ValueError('Verified export requires one matching verified collection and frozen manifest')
        self.tasks = {r['id']:r for r in read(manifest)['tasks']}
        chosen = [r for r in index['attempts'] if r['canonical']]
        self.attempts = {r['task_id']:r for r in chosen}
        if (len(chosen) != len(self.attempts) or not set(self.attempts) <= self.tasks.keys()
                or any(r['run_commit'] != cfg['run_commit'] for r in chosen)):
            raise ValueError('Inconsistent canonical verified attempts')
        self.loaded = None
        self.seen = set()
        self.expected = set()
        for tid, a in self.attempts.items():
            aid = a['attempt_id']
            if any(Path(k).name != k or k in ('..','.') for k in (tid,aid)):
                raise ValueError('Invalid task/attempt identity')
            ep = self.root/'attempts'/tid/aid/('rollout_'+aid)/'episode'
            if a['episode_dir'] != str(ep.relative_to(self.root)):
                raise ValueError('Unbound canonical episode')
            p = ep/'decisions.jsonl'
            if p.exists():
                for d in lines(p):
                    key = d['decision_id']
                    if key in self.expected:
                        raise ValueError('Duplicate original decision')
                    self.expected.add(key)

    def prepare(self, r):
        tid, aid, key = r['task_id'], r['attempt_id'], r['decision_id']
        attempt = self.attempts.get(tid)
        if (not attempt or attempt['attempt_id'] != aid or key in self.seen or r.get('source') != 'dagger'
                or r['student_input']['scope']['episode_id'] != 'rollout_'+aid
                or r['student_input']['task_id'] != tid):
            raise ValueError('Mixed source, noncanonical attempt or duplicate decision')
        self.seen.add(key)
        if self.loaded != aid:
            self.rollout = (self.root/attempt['episode_dir']).parent
            raw = lines(self.rollout/'episode/decisions.jsonl')
            self.decisions = {d['decision_id']:d for d in raw}
            self.loaded = aid
        original = self.decisions.get(key)
        if (original is None or any(k not in r or r[k] != val for k,val in original.items())
                or any(k not in original for k in ('student_input','snapshot_id','execution','teacher_target','teacher_query'))
                or any(k in r and k not in original for k in ('verified_takeover','progress_observed'))):
            raise ValueError('Export record differs from original GUI decision')
        if not r['teacher_query']['queried']:
            return r, None
        snapshot = Snapshot(canonical(r['student_input']))
        if r['snapshot_id'] != snapshot.id:
            raise ValueError('Snapshot hash mismatch')
        label = r.get('teacher_target') or {}
        target = label.get('action') or {}
        if target.get('mode') == 'ACT' and not (label.get('query_cost') or {}).get('terminal_proposal'):
            return r, None
        f = self.rollout/'teacher/labels'/snapshot.id/'label.json'
        if not f.is_file():
            return r, None
        raw = read(f)
        if raw['snapshot_id'] != snapshot.id or any(raw['label'].get(k) != label.get(k) for k in
                ('snapshot_id','action','status','evidence_refs','uses_additional_observation','alignment')):
            raise ValueError('Mismatched native teacher label')
        terminal = raw.get('terminal_proposal') or {}
        if (label.get('uses_additional_observation') is not False or label.get('snapshot_id') != snapshot.id
                or raw.get('environment_access') != 'snapshot_only' or raw.get('student_candidate_supplied') is not False
                or terminal.get('source') != 'native_task_planner' or terminal.get('mode') != 'DONE'
                or terminal.get('disposition') not in ('accepted','ledger_deferred_wait')
                or terminal.get('snapshot_id') != snapshot.id
                or terminal.get('sequence') != r['student_input']['observation']['sequence']
                or terminal.get('image_sha256') != r['student_input']['observation']['image_sha256']):
            return r, None
        proof = self.terminal_proof(attempt,r,snapshot)
        if not proof:
            return r, None
        proof['teacher_receipt_sha256'] = sha(f)
        proof['original_target'] = target.get('mode')
        proof['raw_teacher_disposition'] = terminal['disposition']
        finish = TeacherLabel(snapshot.id,'expert_labeled',{'mode':'FINISH','actions':[]},
                              [r['student_input']['observation']['image_sha256']],alignment='supported_by_student_input')
        return dict(r,teacher_target=finish.to_dict()), proof

    def terminal_proof(self, attempt, record, snapshot):
        if not full(attempt['native_score']):
            return None
        ep = self.rollout/'episode'
        desktop = self.rollout/'desktop'
        native = read(ep/'episode.json')
        if not full(native.get('native_score')) or native.get('task_success') is not True:
            return None
        rows = list(self.decisions.values())
        started = lines(ep/'decisions_started.jsonl')
        transitions = lines(ep/'transitions.jsonl') if (ep/'transitions.jsonl').exists() else []
        if ([d['decision_id'] for d in rows] != [d['decision_id'] for d in started]
                or transitions != [t for d in rows for t in d['execution']]):
            return None
        i = next(i for i,d in enumerate(rows) if d['decision_id'] == record['decision_id'])
        s = record['student_input']['observation']
        if any(d['execution'] for d in rows[i:]):
            return None
        frames = sorted((desktop/'observations').glob('observation_*.json'))
        last = read(frames[-1]) if frames else {}
        if (not last.get('valid') or s['image_sha256'] != last.get('image_sha256')
                or s['controls'] != last.get('controls') or sha(frames[-1].with_suffix('.png')) != s['image_sha256']):
            return None
        ipc = []
        for p in sorted(desktop.glob('*_finish.response.json')):
            resp = read(p)['response']
            req = read(p.with_name(p.name.replace('.response.json','.request.json')))
            v = resp.get('value') or {}
            if (req.get('request_id') != resp.get('request_id') or req.get('method') != 'finish' or resp.get('ok') is not True
                    or v.get('status') != 'native_scored' or not full(v.get('native_score'))):
                return None
            ipc.append(sha(p))
        if not ipc:
            return None
        semantics = task_semantics(self.tasks[record['task_id']],record,desktop,self.native_root)
        if semantics:
            return dict(snapshot_id=snapshot.id,native_score=1.0,final_frame_sha256=s['image_sha256'],native_finish_sha256=ipc,
                        evaluator_evidence=semantics)

    def finish(self):
        if self.seen != self.expected:
            raise ValueError('Verified export input omitted canonical decision records')
