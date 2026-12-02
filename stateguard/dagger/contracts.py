"""Public, time-bound inputs. Teacher and audit state are deliberately separate."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Scope:
    episode_id: str
    node_id: str = 'task_root'
    node_generation: int = 0


@dataclass(frozen=True)
class Observation:
    sequence: int
    image: str
    image_sha256: str
    controls: str
    valid: bool = True
    image_kind: str = 'raw_desktop'

    def verify(self):
        if not self.valid or self.image_kind != 'raw_desktop':
            raise ValueError('A valid unannotated current observation is required')
        if hashlib.sha256(Path(self.image).read_bytes()).hexdigest() != self.image_sha256:
            raise ValueError('Observation bytes changed')


@dataclass(frozen=True)
class Snapshot:
    """JSON is immutable; every consumer receives a separate decoded copy."""
    payload: str

    @classmethod
    def build(cls, *, task_id, instruction, domain, scope, observation, history,
              memory, progress_alert, round_id, student_version, split):
        observation.verify()
        return cls(canonical(dict(task_id=task_id, instruction=instruction, domain=domain,
            scope=asdict(scope), observation=asdict(observation), actual_history=history,
            student_memory=memory, progress_alert=progress_alert, round_id=round_id,
            student_version=student_version, split=split)))

    @property
    def id(self):
        return hashlib.sha256(self.payload.encode()).hexdigest()

    def data(self):
        return json.loads(self.payload)

    def evidence_refs(self):
        data = self.data()
        return {data['observation']['image_sha256'],
                *[x['after_ref'] for x in data['actual_history'] if x.get('after_ref')]}


@dataclass(frozen=True)
class Progress:
    status: str = 'progress_unknown'
    evidence_refs: tuple[str, ...] = ()
    target: str = 'task_root'
    reasonable_wait: bool = False
    recovery_in_progress: bool = False

    def __post_init__(self):
        if self.status not in {'progress_observed', 'no_effect_supported', 'progress_unknown'}:
            raise ValueError('Invalid public progress status')
        if (self.status != 'progress_unknown' or self.reasonable_wait or self.recovery_in_progress) and not self.evidence_refs:
            raise ValueError('Progress/no-effect claims require public evidence')


class Journal:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)

    def append(self, name, row):
        with (self.directory / name).open('a', encoding='utf-8') as f:
            f.write(canonical(row) + '\n')

    def save(self, name, row):
        with (self.directory / name).open('x', encoding='utf-8') as f:
            f.write(canonical(row) + '\n')
