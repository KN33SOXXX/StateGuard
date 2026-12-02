"""Persistent limits, shared by rounds/reloads; expired grants never renew themselves."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import time

from .contracts import canonical, digest


class ResourceLimit(BaseException):
    """Stops the run instead of becoming a retry, invalid action or teacher label."""


class Budget:
    def __init__(self, allowance_path):
        if allowance_path is None:
            raise ValueError('No unconsumed live resource allowance is configured')
        self.path = Path(allowance_path)
        self.allowance = json.loads(self.path.read_text())
        if not self.allowance.get('authorization_ref'):
            raise ValueError('Allowance requires an explicit authorization reference')
        if not self.allowance['gpu_ids'] or not set(self.allowance['gpu_ids']) <= {3, 4, 5, 6}:
            raise ValueError('Only GPU3-6 may be newly allocated')
        self.signature = digest(self.allowance)
        self.carried = self._carryover()
        self.check_time()

    def _carryover(self):
        reference = self.allowance.get('carryover')
        if not reference:
            return {}
        path = Path(reference['allowance_path'])
        previous = json.loads(path.read_text())
        used = json.loads(path.with_suffix('.usage.json').read_text())
        if (digest(previous) != reference['allowance_sha256'] or
                digest(used) != reference['usage_sha256'] or
                used['allowance_sha256'] != digest(previous)):
            raise ValueError('Prior allowance/usage changed; do not reset carried reservations')
        if any(cap > previous['limits'].get(key, 0) for key, cap in self.allowance['limits'].items()):
            raise ValueError('A new time window must not increase the prior resource caps')
        return {key:used.get(key, 0) for key in previous['limits']}

    def usage(self):
        if self._carryover() != self.carried:
            raise ValueError('Carried usage changed')
        path = self.path.with_suffix('.usage.json')
        used = json.loads(path.read_text()) if path.exists() else dict(
            self.carried, allowance_sha256=self.signature)
        if used.get('allowance_sha256') != self.signature or any(
                used.get(key, 0) < value for key, value in self.carried.items()):
            raise ValueError('A prior allowance cannot be reset in place')
        return used

    def check_time(self):
        if time.time() >= self.allowance['deadline_unix']:
            raise ResourceLimit('Resource allowance expired; no automatic renewal')

    def consume(self, resource, count=1):
        if count <= 0:
            raise ValueError('Positive resource reservation required')
        with self.path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.check_time()
            if digest(json.loads(self.path.read_text())) != self.signature:
                raise ValueError('Allowance changed during run')
            used_path = self.path.with_suffix('.usage.json')
            used = self.usage()
            total = used.get(resource, 0) + count
            attempt_cap = self.allowance.get('attempt_limits', self.allowance['limits']).get(resource, 0)
            if (total > self.allowance['limits'].get(resource, 0) or
                    total-self.carried.get(resource, 0) > attempt_cap):
                raise ResourceLimit('Resource budget exhausted: ' + resource)
            used[resource] = total
            temporary = used_path.with_suffix('.tmp')
            temporary.write_text(canonical(used))
            temporary.replace(used_path)

    def remaining(self, resource):
        self.check_time()
        used = self.usage()
        return min(self.allowance['limits'].get(resource, 0)-used.get(resource, 0),
            self.allowance.get('attempt_limits', self.allowance['limits']).get(resource, 0)
            -used.get(resource, 0)+self.carried.get(resource, 0))


class BudgetedStudent:
    def __init__(self, student, budget):
        self.student, self.budget = student, budget

    def generate(self, snapshot):
        self.budget.consume('student_calls')
        return self.student.generate(snapshot)

    def close(self):
        self.student.close()
