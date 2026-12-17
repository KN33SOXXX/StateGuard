"""Stage 9A decision-level controls. No VM, network, scorer or policy imports.

Inputs are *already validated* frozen student proposals and executed operations.
Retries use the caller's bound observation and HTTP meter. No arena step takes
place until select() returns. One controller instance owns one VM attempt.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot
import re

from stateguard.dagger.contracts import digest

ACTIVE = "Active-0T"
ROUTE = "StateGuard-Route"
PERIODIC = "Periodic-Route"
ARMS = (ACTIVE, ROUTE, PERIODIC)
B, K, COOLDOWN = 2, 3, 2
CHECKPOINTS = (4, 12)
MAX_DECISIONS = 25
RADIUS_PX = 25
ESCAPE_STEPS = 2
MAX_RESAMPLES = 2
# burst_guard is ordinary within-decision execution feedback in all arms.
SOURCES = ("model", "model+rule", "rule", "consecutive_probe")


def _kind(atom):
    op = atom["op"]
    if op == "click" and atom.get("button") == "right":
        return "rightClick"
    return op


def _point(atom):
    if _kind(atom) in ("click", "doubleClick", "rightClick"):
        return atom["x"], atom["y"]
    return None


def _fingerprint(atom):
    # Same one-atom canonical target hash as the previous student data audit.
    if atom["op"] == "PROBE":
        return digest(dict(mode="PROBE", actions=[]))
    return digest(dict(mode="ACT", actions=[atom]))


@dataclass(frozen=True)
class _Ban:
    sha256: str
    kind: str
    point: tuple | None
    through: int

    def matches(self, atom):
        if self.sha256 == _fingerprint(atom):
            return True
        if self.point is None or _kind(atom) != self.kind:
            return False
        x, y = _point(atom)
        return hypot(x - self.point[0], y - self.point[1]) <= RADIUS_PX

    def describe(self):
        if self.point is None:
            return self.kind
        x, y = self.point
        return f"{self.kind} at ({x}, {y}) or within {RADIUS_PX} px"


def _matches(bans, decision):
    atoms = [{"op": "PROBE"}] if decision["mode"] == "PROBE" else decision["actions"]
    # Never execute even a prefix of a burst that would repeat a blocked atom.
    return [b.sha256 for b in bans if any(b.matches(a) for a in atoms)]


def _suffix(bans):
    descriptions = "; ".join(dict.fromkeys(b.describe() for b in bans))
    return ("\n[ACTIVE_ESCAPE] Do not repeat these stalled actions: " + descriptions +
            ". Choose a different control, a keyboard shortcut, or an offered cli_run or "
            "office_tool operation within the task permissions. Use the same JSON format.")


def _summary_label(item):
    # Native code, shell arguments, document contents and model text stay out
    # of student history. The native adapter supplies short action type names.
    label = item.get("op") if isinstance(item, dict) else item
    if isinstance(label, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,47}", label):
        return label
    return "native_action"


class RouteController:
    """Advance once after every environment decision, never once per GUI atom."""

    def __init__(self, arm, task_id, *, spent_bursts=0):
        if arm not in ARMS or not task_id:
            raise ValueError("Unknown arm or missing task")
        if type(spent_bursts) is not int or not 0 <= spent_bursts <= (0 if arm == ACTIVE else B):
            raise ValueError("Invalid previous burst count")
        self.arm, self.task_id = arm, task_id
        self.student_steps = self.teacher_steps = 0
        self.spent_bursts = spent_bursts
        self.bursts = self.remaining = self.cooldown = self.handoffs = 0
        self.finished = self.done = False
        self.trigger_steps, self.trigger_sources = [], []
        self._summary = []
        self._seen = set()
        self._recent = deque(maxlen=2)
        self._bans = {}
        self._sampled_at = None
        self.interceptions = self.resamples = self.escapes = self.blacklist_escape_failed = 0

    @property
    def teacher(self):
        return self.remaining > 0 and not self.finished

    @property
    def steps(self):
        return self.student_steps + self.teacher_steps

    def state(self):
        return dict(arm=self.arm, student_steps=self.student_steps, teacher_steps=self.teacher_steps,
                    bursts=self.bursts, spent_bursts=self.spent_bursts, remaining=self.remaining,
                    cooldown=self.cooldown, teacher=self.teacher, finished=self.finished, done=self.done,
                    trigger_steps=list(self.trigger_steps), trigger_sources=list(self.trigger_sources),
                    handoffs=self.handoffs, interceptions=self.interceptions, resamples=self.resamples,
                    escapes=self.escapes, blacklist_escape_failed=self.blacklist_escape_failed)

    def select(self, initial, retry):
        """Retry only a legal blocked first draw; return last legal if both retries fail.

        retry(suffix, temperature, top_p, seed) must apply the original validators
        and return a proposal with valid_schema and decision, just like initial.
        Transport/accounting errors propagate. Seeds depend solely on task and
        student decision index, so parallel scheduling has no effect.
        """
        if self.teacher or self.finished or self._sampled_at == self.student_steps:
            raise RuntimeError("Not a fresh student decision")
        self._sampled_at = self.student_steps
        step = self.student_steps + 1
        bans = tuple(b for b in self._bans.values() if b.through >= step)
        samples = []
        selected, index, seed = initial, 0, 0
        candidate = initial
        for draw in range(MAX_RESAMPLES + 1):
            if draw:
                seed = 1 + int(digest([self.task_id, step])[:7], 16) * 2 + draw
                candidate = retry(_suffix(bans), 0.4, 0.95, seed)
            valid = bool(candidate and candidate.get("valid_schema") and candidate.get("decision"))
            matches = _matches(bans, candidate["decision"]) if valid and bans else []
            samples.append(dict(seed=seed, valid=valid, blocked=bool(matches), matched_sha256=matches))
            if valid:
                selected, index = candidate, draw
                if not matches:
                    break
            elif not draw:
                break
        intercepted = samples[0]["blocked"]
        escaped = intercepted and not samples[index]["blocked"]
        failed = intercepted and not escaped
        retries = len(samples) - 1
        self.interceptions += int(intercepted)
        self.resamples += retries
        self.escapes += int(escaped)
        self.blacklist_escape_failed += int(failed)
        return selected, dict(student_step=step, active=bool(bans), intercepted=intercepted,
                              resamples=retries, escaped=escaped, blacklist_escape_failed=failed,
                              selected_index=index, requests=len(samples), samples=samples,
                              blocked_sha256=[b.sha256 for b in bans])

    def _source(self, alert):
        if self.arm == PERIODIC or not alert or alert.get("trigger_source") not in SOURCES:
            return None
        # A rejected proposal can leave the same alert visible in another
        # snapshot. It must neither refresh bans nor override a cooldown.
        window = alert.get("source_window_id")
        if window is not None:
            if window in self._seen:
                return None
            self._seen.add(window)
        return alert["trigger_source"]

    def after_student(self, alert, actions, terminal=False):
        """Consume this step's newly emitted post-action alert, if any."""
        if self.teacher or self.finished:
            raise RuntimeError("Unexpected student decision")
        self.student_steps += 1
        if terminal or self.steps >= MAX_DECISIONS:
            self.finished = True
            return False
        source = self._source(alert)
        if self.arm == ACTIVE:
            self._recent.extend(dict(atom) for atom in (actions or ()))
            self._bans = {h: b for h, b in self._bans.items() if b.through > self.student_steps}
            if source:
                # The scorer window is reset on observed progress. Never add
                # an action preceding that reset to a newly emitted blacklist.
                n = len(alert.get("recent_attempts", self._recent))
                recent = list(self._recent)[-n:] if n else []
                if source == "consecutive_probe":
                    recent.append({"op": "PROBE"})
                for atom in recent:
                    key = _fingerprint(atom)
                    self._bans[key] = _Ban(key, _kind(atom), _point(atom), self.student_steps + ESCAPE_STEPS)
            return False
        if self.cooldown:
            self.cooldown -= 1
            return False
        if self.bursts + self.spent_bursts >= B:
            return False
        if self.arm == PERIODIC and self.student_steps in CHECKPOINTS:
            source = "periodic"
        if not source:
            return False
        self.bursts += 1
        self.remaining = K
        self._summary.clear()
        self.trigger_steps.append(self.steps)
        self.trigger_sources.append(source)
        return True

    def after_teacher(self, actions, done=False, terminal=False):
        """One native decision, including WAIT or DONE, spends one K slot.

        A nonempty handoff tells the caller to reset the detector, clear its
        alert and put exactly this summary into student history.
        """
        if not self.teacher:
            raise RuntimeError("Unexpected teacher decision")
        self.teacher_steps += 1
        self.remaining -= 1
        labels = [_summary_label(x) for x in (actions or ())]
        self._summary.append(", ".join(labels[:5]) if labels else "no action")
        if done or terminal or self.steps >= MAX_DECISIONS:
            self.done, self.finished, self.remaining = bool(done), True, 0
            return None
        if self.remaining:
            return None
        self.handoffs += 1
        self.cooldown = COOLDOWN
        return "[RECOVERY_HANDOFF] executed: " + " | ".join(self._summary)
