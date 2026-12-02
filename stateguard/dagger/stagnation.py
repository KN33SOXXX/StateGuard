"""Incremental post-action scoring and zero-extra-generation recovery feedback."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import time
from types import SimpleNamespace

from .contracts import Progress, digest
from .frozen_detector import recent_observations

PREPROCESS_VERSION = '34243fc-causal-actions-observed-controls-v1'


def scoring_runtime_versions():
    from importlib.metadata import PackageNotFoundError, version
    result = {}
    for name in ('torch', 'transformers', 'tokenizers', 'numpy'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


@dataclass(frozen=True)
class DetectorConfig:
    mode: str = 'shadow'
    threshold: float | None = None
    threshold_provenance: str | None = None
    patience: int = 2
    cooldown: int = 2
    recovery_grace: int = 3
    version: str = 'post-action-policy-v1'

    def __post_init__(self):
        if self.mode not in {'off', 'shadow', 'active', 'rules'}:
            raise ValueError('Invalid detector mode')
        if self.mode == 'active' and (self.threshold is None or
                not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1 or
                not self.threshold_provenance):
            raise ValueError('Active detection requires a calibrated threshold and provenance')
        if min(self.patience, self.cooldown, self.recovery_grace) < 0 or self.patience < 1:
            raise ValueError('Invalid detector counts')


class Window:
    def __init__(self, scope, observation):
        self.reset(scope, observation)

    def reset(self, scope, observation):
        watermark = self.last_event if getattr(self, 'scope', None) == scope else 0
        self.scope = scope
        self.actions = deque(maxlen=8)
        self.observations = deque([observation], maxlen=3)
        self.last_event = watermark

    def append(self, event, action_code, after):
        if event <= self.last_event:
            return None
        if after.sequence <= self.observations[-1].sequence:
            raise ValueError('Post-action observation must be newer')
        self.last_event = event
        block = f'Step {event}:\nAction: {action_code}'
        self.actions.append(dict(step=event, text=block[:700], truncated=len(block) > 700))
        self.observations.append(after)
        return digest(dict(scope=asdict(self.scope), event=event,
            observations=[x.sequence for x in self.observations], preprocessing=PREPROCESS_VERSION))

    def features(self):
        current = self.observations[-1]
        if not current.valid or not current.controls or not self.actions:
            return None
        frames = [SimpleNamespace(step_idx=x.sequence, a11y=x.controls)
                  for x in self.observations if x.valid]
        observations = recent_observations(frames[:-1], frames[-1], current.sequence)
        if len(observations) < 2:
            return None
        return list(self.actions), observations


class FrozenScorer:
    def __init__(self, model_dir, head_path, version):
        self.model_dir, self.head_path, self.version = model_dir, head_path, version
        self.runtime_versions = scoring_runtime_versions()
        self._model = None

    def score(self, instruction, actions, observations, proposal=None):
        if proposal is not None:
            raise ValueError('This fitted detector is not a candidate-action critic')
        if self._model is None:
            from .frozen_detector import load_scorer
            self._model = load_scorer(self.model_dir, self.head_path)
            self._model.model.requires_grad_(False)
        return self._model.score(instruction, actions, observations, proposal=None)


def equivalent(a, b):
    """Same operation and semantic fields, within two native pixels only."""
    if a.keys() != b.keys():
        return False
    for key in a:
        if key in {'x', 'y'}:
            if abs(a[key] - b[key]) > 2:
                return False
        elif a[key] != b[key]:
            return False
    return True


class Controller:
    def __init__(self, config, scorer=None):
        self.config, self.scorer = config, scorer
        self.records = []
        self.scope = None
        self.reset_counts()

    def reset_counts(self):
        self.high = self.ineffective = 0
        self.consecutive_probes = 0
        self.last_probe_alert_at = 0
        self.last_action = None
        self.last_alert_step = -10**9
        self.level = 0
        self.seen_window = None

    def update(self, *, window_id, window, instruction, event, action, progress=Progress()):
        if self.scope != window.scope:
            self.scope = window.scope
            self.reset_counts()
        if window_id is None or window_id == self.seen_window:
            return None
        self.seen_window = window_id
        started = time.monotonic()
        row = dict(window_id=window_id, event=event, scope=asdict(self.scope),
            detector_version=getattr(self.scorer, 'version', None),
            detector_runtime=getattr(self.scorer, 'runtime_versions', None),
            controller_version=self.config.version, preprocessing=PREPROCESS_VERSION,
            proposal=None, status='disabled', p_stagnant=None, next_alert=None,
            progress=asdict(progress), extra_generation_calls=0)
        self.consecutive_probes = 0
        self.last_probe_alert_at = 0
        repeated = self.last_action is not None and equivalent(action, self.last_action)
        self.last_action = action.copy()
        features = window.features()
        row['feature_build_seconds'] = time.monotonic() - started
        row['window_features'] = features
        row['model_score_seconds'] = 0.0
        if self.config.mode in {'active', 'shadow'}:
            row['status'] = 'insufficient_history' if features is None else 'unavailable'
            if features is not None and self.scorer is not None:
                score_started = time.monotonic()
                try:
                    p = self.scorer.score(instruction, *features, proposal=None)
                    if not math.isfinite(p) or not 0 <= p <= 1:
                        raise ValueError('Invalid detector probability')
                    row.update(status='scored', p_stagnant=p)
                except Exception as exc:
                    row.update(status='unavailable', error=repr(exc))
                finally:
                    row['model_score_seconds'] = time.monotonic() - score_started
        valid_evidence = bool(progress.evidence_refs) and progress.target == self.scope.node_id
        if progress.status == 'progress_observed' and valid_evidence:
            self.high = self.ineffective = self.level = 0
            self.last_action = None
            row['resolution'] = 'progress_cancelled_alert'
        elif valid_evidence and (progress.reasonable_wait or progress.recovery_in_progress):
            self.high = self.ineffective = 0
            row['resolution'] = 'continue_supported_wait_or_recovery'
        else:
            high = (row['status'] == 'scored' and self.config.threshold is not None
                    and row['p_stagnant'] >= self.config.threshold)
            self.high = self.high + 1 if high else 0
            no_effect = progress.status == 'no_effect_supported' and valid_evidence
            self.ineffective = self.ineffective + 1 if no_effect and repeated else int(no_effect)
            fallback = row['status'] in {'unavailable', 'insufficient_history', 'disabled'}
            model_trigger = self.high >= self.config.patience
            rule_trigger = self.ineffective >= self.config.patience
            # Active mode combines learned stagnation score with deterministic repeat no_effect rules
            # so a scored ModernBERT probability never suppresses repeated no-effect stagnation.
            trigger = ((self.config.mode == 'active' and (model_trigger or rule_trigger))
                       or (self.config.mode == 'rules' and rule_trigger))
            row['model_trigger'] = model_trigger
            row['rule_trigger'] = rule_trigger
            row['trigger_source'] = (
                'model+rule' if (self.config.mode == 'active' and model_trigger and rule_trigger) else
                'model' if (self.config.mode == 'active' and model_trigger) else
                'rule' if (self.config.mode in {'active', 'rules'} and rule_trigger) else
                None
            )
            gap = max(self.config.cooldown, self.config.recovery_grace if self.level else 0)
            if trigger and event - self.last_alert_step >= gap:
                self.level = 2 if self.level and rule_trigger else 1
                self.last_alert_step = event
                row['next_alert'] = dict(status='suspected_no_progress', level=self.level,
                    target=self.scope.node_id, scope=asdict(self.scope), source_window_id=window_id,
                    recent_attempts=list(window.actions)[-2:],
                    observed_effect=progress.status, evidence_refs=list(progress.evidence_refs),
                    detector_unavailable=fallback,
                    trigger_source=row['trigger_source'],
                    guidance=('Reassess this method using current evidence; acquire missing evidence or choose a '
                              'local alternative. Waiting, scrolling or recovery may continue when justified.'))
        row['elapsed_seconds'] = time.monotonic() - started
        self.records.append(row)
        return row

    def record_probe(self, *, window, event, decision_index, observation_ref=None, had_substantive_progress=False):
        """Track consecutive PROBE decisions without clearing StagnationWindow or action counts."""
        if self.scope != window.scope:
            self.scope = window.scope
            self.reset_counts()
        started = time.monotonic()
        probe_window_id = f'probe:{self.scope.episode_id}:{decision_index}'
        row = dict(window_id=probe_window_id, event=event, decision_index=decision_index,
            scope=asdict(self.scope),
            detector_version=getattr(self.scorer, 'version', None),
            detector_runtime=getattr(self.scorer, 'runtime_versions', None),
            controller_version=self.config.version, preprocessing=PREPROCESS_VERSION,
            proposal=None, status='probe_no_action', p_stagnant=None, next_alert=None,
            progress=asdict(Progress(
                status='progress_observed' if had_substantive_progress else 'progress_unknown',
                evidence_refs=(observation_ref,) if observation_ref else (),
            )),
            extra_generation_calls=0,
            feature_build_seconds=0.0, model_score_seconds=0.0,
            had_substantive_progress=bool(had_substantive_progress))
        if had_substantive_progress:
            self.consecutive_probes = 0
            self.last_probe_alert_at = 0
            row['consecutive_probes'] = 0
            row['resolution'] = 'probe_observed_progress'
        else:
            self.consecutive_probes += 1
            row['consecutive_probes'] = self.consecutive_probes
            probe_trigger = self.consecutive_probes >= 2
            row['probe_trigger'] = probe_trigger
            gap = max(1, self.config.cooldown)
            if (self.config.mode in {'active', 'rules'} and probe_trigger
                    and (self.consecutive_probes - self.last_probe_alert_at) >= gap):
                self.level = max(1, self.level)
                self.last_probe_alert_at = self.consecutive_probes
                row['trigger_source'] = 'consecutive_probe'
                row['next_alert'] = dict(status='suspected_no_progress', level=self.level,
                    target=self.scope.node_id, scope=asdict(self.scope), source_window_id=probe_window_id,
                    recent_attempts=list(window.actions)[-2:],
                    observed_effect='consecutive_probe_no_progress',
                    evidence_refs=[observation_ref] if observation_ref else [],
                    detector_unavailable=False,
                    trigger_source='consecutive_probe',
                    guidance=('Multiple consecutive PROBE calls observed no substantive GUI progress. '
                              'Switch to a concrete GUI action (click, hotkey, write, scroll) or change strategy.'))
        row['elapsed_seconds'] = time.monotonic() - started
        self.records.append(row)
        return row
