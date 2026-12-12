"""Count compilable, actually returned native actions; this audit writes no examples."""
import argparse
import ast
from collections import Counter, defaultdict, deque
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts import stage7a_native_mas_to_v2_export as prior
from stateguard.dagger.actions import action_code, from_mas_actions
from stateguard.probes import stage6b_adapter as paired
from stateguard.probes import stage7a_protocol as protocol


def load_base():
    """Resolve the same source-checked office compiler and policy used by B-Struct-v2."""
    folder = prior.PAPER / "stage6a_pivot_probe/tools"
    sys.path.insert(0, str(folder))
    import probe_policy
    tools = paired.tool_module(probe_policy)
    native = tools.source_root()
    tools.catalog(str(native))
    sys.path.insert(0, str(native))
    return probe_policy


def same_program(reference, candidate):
    """Ignore Python whitespace and comments, never drop executable statements."""
    return ast.dump(ast.parse(reference)) == ast.dump(ast.parse(candidate))


@lru_cache(maxsize=3)
def office_library_forms(family):
    """Read both representations from the pinned native generator without changing its process cache."""
    from mm_agents.structagent.actions.uno import _ops_lib_remote as cache
    from mm_agents.structagent.actions.uno.cli_run_uno_helpers import _ops_library_for

    domain = "libreoffice_" + family
    library = cache._lib_text_for(domain)
    prior.require(library, "Missing frozen office library")
    mod = cache._module_prefix(domain) + "_" + hashlib.sha256(library.encode()).hexdigest()[:12]
    # Extract only the generator's literal shim with its single module-name field.
    # This reproduces a cache hit without mutating _UPLOADED_HASH in a live planner.
    fn = ast.parse(inspect.getsource(_ops_library_for)).body[0]
    [branch] = [n for n in fn.body if isinstance(n, ast.If)
                and ast.dump(n.test) == ast.dump(ast.parse("mod is not None", mode="eval").body)]
    [ret] = branch.body
    prior.require(isinstance(ret, ast.Return) and isinstance(ret.value, ast.JoinedStr), "Unknown native shim format")
    pieces = []
    for node in ret.value.values:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            pieces.append(node.value)
        else:
            prior.require(isinstance(node, ast.FormattedValue) and isinstance(node.value, ast.Name)
                          and node.value.id == "mod" and node.conversion == -1 and node.format_spec is None,
                          "Unexpected native module-name slot")
            pieces.append(mod)
    return library, "".join(pieces)


def parameter_program(program, slot):
    tree = ast.parse(program)
    assignments = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == slot]
    if len(assignments) != 1 or not isinstance(assignments[0].value, ast.Constant):
        return None, None
    node = assignments[0].value
    raw = node.value
    if not isinstance(raw, str):
        return None, None
    node.value = ""
    return ast.dump(tree), raw


def match_office_program(reference, compiled, family):
    a, x = parameter_program(reference, "_script")
    b, y = parameter_program(compiled, "_script")
    if not a or a != b:
        return False
    library, shim = office_library_forms(family)
    for inline, cached in ((x,y),(y,x)):
        if inline.count(library) == 1 and cached.count(shim) == 1 and inline.replace(library,shim,1) == cached:
            return True
    return False


def cli_comparison(reference, compiled):
    a, old = parameter_program(reference, "_cmd")
    b, new = parameter_program(compiled, "_cmd")
    if not a or a != b:
        return None, "native_tool_program_differs"
    # Fail closed on shell substitution or operators outside the verified office grammar.
    original, canonical = shlex.split(old), shlex.split(new)
    if (original[:2] == ["find", "."] and canonical[0:1] == ["find"] and
            len(canonical) > 1 and canonical[1].startswith("/")):
        return None, "cli_current_directory_not_witnessed"
    if (original[:1] == ["find"] and "-exec" in original and "cp" in original
            and any(x.startswith("/") and x.endswith("/") and x.rstrip("/") in canonical for x in original)):
        return None, "cli_copy_destination_directory_not_proven"
    # A literal cd DIR && find . ... -exec cat {} \; | wc -l counts the same
    # stream when the compiler spells the root as DIR and repeats a pure -type f.
    # No arbitrary shell text is substituted, and the directory must be specified by this very command.
    root_word = r"(/[A-Za-z0-9_./-]+)"
    pattern_word = r"""(["'])([A-Za-z0-9_*?.-]+)\2"""
    old_match = re.fullmatch(r"cd " + root_word + r" && find \. -name " + pattern_word +
                             r" -type f -exec cat \{\} \\; \| wc -l", old)
    if old_match:
        root, _, pattern = old_match.groups()
        dest = re.escape(root)
        new_match = re.fullmatch(r"cd "+dest+r" && find "+dest+r" -name '"+re.escape(pattern)+
            r"' -type f -type f -exec cat '\{\}' ';' \| wc -l",new)
        if new_match and ".." not in Path(root).parts:
            return "cli_explicit_root_count", None
    return None, "native_cli_arguments_differ"


def compile_evidence(base, task, code, response=None, tool_hint=None):
    if code == "WAIT":
        return None, "native_wait", None
    if not isinstance(code, str) or not code.strip():
        return None, "missing_returned_program", None
    reported = prior.recorded_tool(response)
    if tool_hint is not None and (not isinstance(tool_hint, dict) or tool_hint.get("op") not in prior.TOOLS):
        return None, "not_a_student_tool", None
    atom = reported if reported is not None else tool_hint
    decision = prior.native_decision(code, atom)
    if decision is None:
        if isinstance(response, str) and re.search(r"(?:^|\n)Action:\s*extract_info\b", response, re.I):
            return None, "extract_info", None
        return None, "unrepresentable_returned_program", None
    tid, dom = task["id"], task["domain"]
    with protocol.binding(base, dom, tid) as (tools, offered):
        schemas = paired.schemas(base.schema, "B", dom, offered)

        def validate(action, normalized):
            return (*paired.classify(base, "B", action, schemas, dom, tid),
                    paired.proposed_tools({"proposed_tools": []}, normalized, schemas))

        def parse(value):
            content = json.dumps({"thought":"Perform the selected action.", **value}, allow_nan=False)
            accepted, diag = protocol.classify_choice({"finish_reason":"stop","message":{"content":content}}, validate)
            if not diag["valid_schema"]:
                return None, diag["reason"]
            doc = json.loads(accepted)
            return {"mode":doc["mode"], "actions":doc["actions"]}, None

        decision, reason = parse(decision)
        if decision is None:
            return None, reason, None
        if reported is not None and tool_hint is not None and tool_hint != reported:
            check, _ = parse({"mode":"ACT","actions":[tool_hint]})
            if check != decision:
                return None, "conflicting_tool_witnesses", None
        if atom is None:
            if from_mas_actions([action_code(decision)]) != decision:
                return None, "gui_round_trip_differs", None
            return decision, None, "literal_gui_round_trip"
        try:
            [atom] = decision["actions"]
            _, paths = tools.restrictions(atom, dom, tid)
            reference = tools.checked_guest_program(code, paths)
            compiled = tools.compile_tool(atom, dom, tid)
            if not compiled:
                return None, "native_tool_not_compilable", None
            if same_program(reference, compiled):
                return decision, None, "exact_native_program"
            if atom["op"] == "office_tool" and match_office_program(reference, compiled, atom["name"].split("_",1)[0]):
                return decision, None, "native_office_library_content_hash"
            if atom["op"] == "cli_run":
                proof, reason = cli_comparison(reference, compiled)
                return (decision, None, proof) if proof else (None, reason, None)
        except (KeyError, SyntaxError, ValueError, TypeError):
            return None, "native_tool_not_compilable", None
        return None, "native_tool_program_differs", None


def compile_step(base, task, code, response=None, tool_hint=None):
    """Return (canonical decision, None) or (None, sanitized reason); never run guest code."""
    decision, reason, _ = compile_evidence(base, task, code, response, tool_hint)
    return decision, reason


def audit_episode(task, folder, native, compiler):
    responses = defaultdict(deque)
    for t in prior.lines(prior.contained(native, native / "traj.jsonl")):
        if "step_num" in t and "action" in t:
            responses[t["step_num"], t["action"]].append(t.get("response"))
    rejected, categories, atoms, proofs = Counter(), Counter(), Counter(), Counter()
    canonical = prior.returned_steps(folder)
    skipped = 0
    for step in canonical:
        code = step["action"]
        response = None
        if step["source"] == "main_loop":
            records = responses[step["decision"], code]
            prior.require(records, "Unmatched returned main-loop decision and native trajectory")
            response = records.popleft()
        if code == "WAIT":
            skipped += 1
            continue
        decision, reason, proof = compiler(task, code, response)
        if decision is None:
            rejected[reason] += 1
            continue
        ops = [a["op"] for a in decision["actions"]]
        categories[ops[0] if ops[0] in prior.TOOLS else "gui"] += 1
        atoms.update(ops)
        proofs[proof] += 1
    total = len(canonical) - skipped
    prior.require(total == sum(categories.values()) + sum(rejected.values()), "Compilability accounting mismatch")
    return dict(domain=task["domain"], returned=len(canonical), ignored_waits=skipped, nonwait=total,
                compilable=sum(categories.values()), compiled_steps_by_kind=dict(categories),
                compiled_atoms=dict(atoms), compilation_proof=dict(proofs), excluded_steps=dict(rejected))


def audit(base):
    registered = prior.manifest("test")
    per_task = {}
    for task, folder, native in prior.canonical_successes(prior.HISTORICAL, registered, True):
        per_task[task["id"]] = audit_episode(task, folder, native, lambda *args: compile_evidence(base, *args))
    totals = {k:sum(v[k] for v in per_task.values()) for k in ("returned","ignored_waits","nonwait","compilable")}
    for k in ("compiled_steps_by_kind", "compiled_atoms", "compilation_proof", "excluded_steps"):
        counter = Counter()
        for item in per_task.values():
            counter.update(item[k])
        totals[k] = dict(counter)
    prior.require((len(per_task), totals["returned"], totals["ignored_waits"], totals["nonwait"]) == (29,260,22,238),
                  "Historical action set differs from the sealed 7A receipt")
    return dict(stage="7A-v2", audit="action_compilation_only", native_full_tasks=len(per_task),
                totals=totals, per_task=per_task, source_report_sha256=hashlib.sha256(
                    (prior.HISTORICAL / "report.json").read_bytes()).hexdigest(),
                fraction=totals["compilable"] / totals["nonwait"], threshold=0.80,
                passed=totals["compilable"] * 100 >= 80 * totals["nonwait"],
                endpoint_requests=0, training_samples_written=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-action-compilation-only", action="store_true", required=True)
    parser.parse_args(argv)
    prior.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Audit requires CPU-only visibility")
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    def offline(event, args):
        if (event == "socket.getaddrinfo" or
                event in ("socket.connect", "socket.sendto") and isinstance(args[1], tuple)):
            raise RuntimeError("Offline audit attempted a network connection")
    sys.addaudithook(offline)
    result = audit(load_base())
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
