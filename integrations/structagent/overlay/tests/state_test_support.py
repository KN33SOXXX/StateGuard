"""Load real state modules without importing optional GUI/model SDKs."""
import ast
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor'))
package = types.ModuleType('mm_agents.structagent')
package.__path__ = [str(ROOT / 'mm_agents/structagent')]
with patch.dict(sys.modules, {'mm_agents.structagent': package}):
    ledger_module = importlib.import_module('mm_agents.structagent.ledger.core.ledger')
    boundary = importlib.import_module('mm_agents.structagent.core.verifier.boundary_verify')
    timeline = importlib.import_module('mm_agents.structagent.ledger.core.timeline')
    task_module = importlib.import_module('mm_agents.structagent.task_state')

Outcome = ledger_module.Outcome
ProgressLedger = ledger_module.ProgressLedger
InitialContext = ledger_module.InitialContext
TaskState = task_module.TaskState
VerificationBudget = task_module.VerificationBudget


# Use the production ledger property, without loading optional model SDKs.
tree = ast.parse((ROOT / 'mm_agents/structagent/loop.py').read_text())
agent_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'StructAgent')
property_class = ast.ClassDef(name='LedgerOwner', bases=[], keywords=[], decorator_list=[],
    body=[n for n in agent_class.body if isinstance(n, ast.FunctionDef) and n.name == 'ledger'])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[property_class], type_ignores=[])),
             'loop.py', 'exec'), scope)


class StateAgent(scope['LedgerOwner'], types.SimpleNamespace):
    def __init__(self, ledger=None, **attributes):
        super().__init__(task_state=TaskState(ledger=ledger), **attributes)


def audit_stub(agent, result=None, audit_id='x'):
    def run(_agent, _env, _obs, step, outcomes=(), trigger='task_done'):
        attempt = agent.task_state.begin_audit('Task', outcomes, step, trigger)
        attempt.audit_id = audit_id
        attempt.result = result or dict(judgement='unknown')
        agent.task_state.finish_audit()
        return attempt.result['judgement'] == 'verified', False, 'test receipt'
    return run


def method(path, name):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    scope = dict(os=os, json=json, re=re, logger=None, List=List, Dict=Dict, TaskState=TaskState,
                 Optional=Optional, Tuple=Tuple, Any=Any)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope[name]
