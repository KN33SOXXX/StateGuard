"""Reproduce the phase 4A.1 audit from the frozen test receipts, offline."""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stateguard.dagger.actions import from_mas_actions
from stateguard.dagger.stagnation import equivalent

NAMES = {"doubleClick": "double_click", "rightClick": "right_click", "dragTo": "drag", "moveTo": "move"}
GUI_OPS = ("click", "double_click", "right_click", "write", "press", "hotkey", "scroll", "drag", "move", "wait")
MAS_CLASSES = ("gui_atomic", "gui_sequence", "native_wait", "cli_run", "open_app", "libreoffice_wrapper", "unknown")
GUI = set(MAS_CLASSES[:3])
FLAGS = ("repeat", "two_no_effect", "repeat_or_two_no_effect", "single_no_effect", "repeat_and_two_no_effect")
NAME = "stage4a_failure_and_space_audit"


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rate(n, d):
    return {"n": n, "denominator": d, "rate": n/d if d else None}


def op_name(op):
    if op["op"] == "click" and op.get("button") == "right":
        return "right_click"
    return NAMES.get(op["op"], op["op"])


def first_hits(recorded, transitions, decision_ids, progress_status=None):
    """One-based depth on both clocks. Detector scores never enter the predicates."""
    first, prev, last_scope, prev_no, action_count = {}, None, None, False, 0
    executed = {r["event"]: r for r in transitions if r["receipt"]["executed"]}
    order = {event: i for i, event in enumerate(sorted(executed), 1)}
    updated = set()
    for index, s in enumerate(recorded):
        check(s["record_index"] == index, "Controller record order")
        if s["kind"] == "reset_counts" or s.get("scope") != last_scope:
            prev, prev_no = None, False
        last_scope = s.get("scope")
        if s["kind"] == "reset_counts":
            continue
        di = decision_ids[s["decision_id"]]
        check(s["decision_index"] + 1 == di, "Decision clock mismatch")
        if s["kind"] == "probe":
            if s.get("consecutive_probes", 0) >= 2 and not s.get("had_substantive_progress"):
                first.setdefault("repeated_probe_decision", di)
            prev, prev_no = None, False
            continue
        check(s["kind"] == "update" and s["event"] not in updated, "Unknown or duplicate update")
        t = executed[s["event"]]
        updated.add(s["event"])
        op, = t["executed_action"]["actions"]
        check(t["executed_by"] == "student" and s["action"] == op, "Action provenance mismatch")
        event_number = order[s["event"]]
        # Failed or terminal intervening operations cannot establish consecutive evidence.
        if event_number != action_count+1 or (prev is not None and s["event"] != previous_event+1):
            prev, prev_no = None, False
        action_count, previous_event = event_number, s["event"]
        p = s["progress"]
        if progress_status is not None:
            progress_status[p["status"]] += 1
        protected = p["reasonable_wait"] or p["recovery_in_progress"] or p["status"] == "progress_observed"
        repeat = bool(prev and not protected and op["op"] not in ("wait", "scroll") and equivalent(prev, op))
        no = p["status"] == "no_effect_supported" and not protected
        if no:
            check(p["target"] == s["scope"]["node_id"] and t["before_ref"] == t["after_ref"]
                  and t["before_ref"] and list(p["evidence_refs"]) == [t["before_ref"], t["after_ref"]],
                  "No-effect claim lacks matching public image references")
        double = bool(no and prev_no)
        for k, flag in zip(FLAGS, (repeat, double, repeat or double, no, repeat and double)):
            if flag:
                first.setdefault(k, [di, action_count])
        prev, prev_no = (None if protected else op), no
    for event in set(executed)-updated:
        t = executed[event]
        check(t["receipt"].get("terminal") or not t.get("after_ref"), "Missing update for observed execution")
    return first


def student_episode(group, a):
    ep = group/a["episode_dir"]
    calls, proposed, actual = Counter(), Counter(), Counter()
    decisions = {}
    for i, r in enumerate(rows(ep/"student_calls.jsonl"), 1):
        key = r["decision_id"]
        check(key not in decisions, "Duplicate student call")
        decisions[key] = i
        response = r["response"]
        if response["valid_schema"]:
            act = response["decision"]
            mode = act["mode"]
            calls["DONE" if mode == "FINISH" else mode] += 1
            proposed.update(op_name(op) for op in act["actions"])
        else:
            calls["invalid"] += 1
    transitions = list(rows(ep/"transitions.jsonl"))
    check(len({t["event"] for t in transitions}) == len(transitions), "Duplicate transition")
    for t in transitions:
        if t["receipt"]["executed"]:
            check(t["executed_by"] == "student", "Teacher execution in test")
            op, = t["executed_action"]["actions"]
            actual[op_name(op)] += 1
    progress = Counter()
    first = first_hits(rows(group/a["replay_events"]), transitions, decisions, progress)
    return calls, proposed, actual, progress, first


def student_group(group, report):
    entries = read(group/"canonical_attempts.json")["attempts"]
    final = {a["task_id"]: a for a in entries if a["canonical"]}
    check(len(final) == sum(a["canonical"] for a in entries) == 80, "Expected 80 canonical tasks")
    outcomes = {q["id"]: q for q in report["task_results"]}
    check(set(final) == set(outcomes), "A/B report task identities")
    aggregate = {k: Counter() for k in ("decision_modes", "proposed_atoms", "executed_atoms", "public_progress_status")}
    first, failures = {}, {}
    for tid, a in sorted(final.items()):
        q = outcomes[tid]
        check(q["native_score"] == a["native_score"], "Native score differs")
        if a["status"] == "env_unrecoverable":
            failures[tid] = [student_failure(group, x) for x in entries if x["task_id"] == tid]
        if q["outcome"] != "zero":
            continue
        check(q["native_score"] == 0, "Zero subset mismatch")
        calls, proposed, actual, progress, first[tid] = student_episode(group, a)
        for k, c in zip(aggregate, (calls, proposed, actual, progress)):
            aggregate[k].update(c)
    n = len(first)
    check(n == 76, "Expected 76 native zero trajectories")
    depths = {
        clock: {str(cut): {flag: rate(sum(flag in f and f[flag][i] <= cut for f in first.values()), n)
                           for flag in FLAGS} for cut in (4, 5)}
        for i, clock in enumerate(("student_decision", "executed_atom"))
    }
    modes = aggregate["decision_modes"]
    for mode in ("ACT", "PROBE", "DONE", "ABSTAIN", "invalid"):
        modes.setdefault(mode, 0)
    for c in ("proposed_atoms", "executed_atoms"):
        for name in GUI_OPS:
            aggregate[c].setdefault(name, 0)
    return dict(zero_tasks=n, **aggregate, early=depths,
                repeated_probe_decision_only={str(cut): rate(sum(f.get("repeated_probe_decision", 10000) <= cut
                                                                for f in first.values()), n) for cut in (4, 5)},
                first_depths_by_task=first), failures


def student_failure(group, a):
    directory = group/a["attempt_dir"]
    evidence = next(directory.glob("rollout_*/desktop/first_failure.json"))
    err = read(evidence)
    frame_log = evidence.parent/"observations/frame_contract.jsonl"
    frames = [x for x in rows(frame_log) if x["terminal_failure"]]
    check("post_action" in err["error"] and "empty_or_missing_frame" in err["error"]
          and any(x["phase"] == "post_action" and x["reason"] == "empty_or_missing_frame" for x in frames),
          "Inspect new student failure evidence before assigning cause")
    ops = [op for r in rows(group/a["episode_dir"]/"transitions.jsonl")
           for op in r["executed_action"]["actions"]]
    # Keep raw guest command and screen text private; only publish auditable predicates.
    submitted = (len(ops) >= 2 and ops[-1] == {"op":"press", "key":"enter"}
                 and ops[-2]["op"] == "write"
                 and shlex.split(ops[-2]["text"]) == ["chmod","-R","644","."])
    last = max((read(f) for f in (group/a["observations_dir"]).glob("observation_*.json")),
               key=lambda o:o["sequence"])
    visible = bool(submitted and ops[-2]["text"] in last["controls"]
                   and re.search(r":\s*~\s*\$", last["controls"])
                   and "terminal" in last["controls"].lower())
    return dict(domain=a["domain"], number=a["attempt_number"], native_status=a["native_status"],
                recursive_permission_edit_followed_by_enter=submitted, home_prompt_and_command_visible=visible,
                pre_failure_public_frame_sequence=last["sequence"],
                reason="post_action_empty_or_missing_frame", method=err["method"],
                frame_contract_sha256=sha(frame_log), first_failure_sha256=sha(evidence))


@lru_cache(maxsize=2048)
def classify(code, tool):
    """Identify wrappers before inspecting GUI calls inside a CLI implementation."""
    if tool == "open_app":
        return "open_app", None, False
    if code == "WAIT":
        return "native_wait", 0, False
    if code.lstrip().startswith("# __cli_run_uno_wrapped__"):
        return "libreoffice_wrapper", None, False
    if (tool == "cli_run" or re.search(r"^_cmd\s*=", code, re.M) and "_last_cli_run.json" in code):
        return "cli_run", None, False
    from jsonschema import ValidationError
    try:
        dec = from_mas_actions([code])
    except (ValueError, KeyError, TypeError, SyntaxError, ValidationError):
        return "unknown", None, False
    if dec["mode"] != "ACT":
        return "unknown", None, False
    atoms = dec["actions"]
    # A literal terminal command on this corpus; count separately from transport syntax.
    shell_text = any(x["op"] == "write" and re.search(r"^\s*find\s.+\s-exec\s+chmod\s", x["text"])
                     for x in atoms)
    return ("gui_atomic" if len(atoms) == 1 else "gui_sequence"), len(atoms), shell_text


def mas_episode(directory, a, result_dir):
    trajectory = defaultdict(deque)
    for t in rows(result_dir/"traj.jsonl"):
        if "step_num" in t and "action" in t:
            match = re.search(r"(?:^|\n)Action:\s*([a-zA-Z_]\w*)", t.get("response") or "", re.I)
            trajectory[t["step_num"], t["action"]].append(match.group(1).lower() if match else "")
    classes, atom_count, shell, failed = Counter(), 0, 0, Counter()
    started, ended = {}, set()
    for row in rows(directory/"environment_actions.jsonl"):
        i, stage = row["attempt"], row["stage"]
        if stage == "attempt":
            check(i not in started, "Duplicate env dispatch")
            started[i] = row
            continue
        check(i in started and i not in ended and row["action"] == started[i]["action"], "Invalid env receipt")
        ended.add(i)
        key = (row["decision"], row["action"])
        if row["source"] == "main_loop" and stage == "returned":
            check(bool(trajectory[key]), "Missing traj match for returned main-loop action")
            tool = trajectory[key].popleft()
        else:
            tool = ""
        category, atoms, shell_text = classify(row["action"], tool)
        if stage != "returned":
            check(stage == "error", "Unknown env outcome")
            failed[category] += 1
            continue
        classes[category] += 1
        atom_count += atoms or 0
        shell += shell_text
    check(set(started) == ended and sum(classes.values()) == a["executed_actions"]
          and len(started) == a["environment_attempts"], "MAS physical action total mismatch")
    return dict(returned=dict(classes), student_schema_gui_atoms=atom_count, gui_typed_shell_steps=shell,
                failed_dispatches=dict(failed),
                all_gui_wait=bool(classes) and not ((set(classes) | set(failed))-GUI) and not shell,
                all_single_gui_or_wait=bool(classes) and not ((set(classes) | set(failed))-{"gui_atomic","native_wait"}))


def mas_issue(directory, a):
    d = directory/a["native_result_dir"]
    term = d/"termination.json"
    q = read(term) if term.exists() else {}
    log = (directory/"runner.log").read_text(errors="replace")
    explanation = q.get("details", {}).get("explanation", "")
    reason = q.get("reason") or a.get("error")
    prefix = ("contradicted" if explanation.startswith("Progressive verification contradicted:") else
              "unknown_invalid_evidence_ref" if "ValueError: invalid evidence refer" in explanation else
              "unknown_json_decode" if "JSONDecodeError" in explanation else None)
    return dict(number=a["attempt_number"], domain=a["domain"], reason=reason, budget_reason=a.get("budget_reason"),
                verification_outcome=prefix, cleanup_alarm_conflict="conflicts with an existing alarm" in str(q.get("cleanup_error")),
                evaluator_started=a.get("scoring_started_unix") is not None, result_file=(d/"result.txt").is_file(),
                evaluator_file_404_log_count=log.count("Failed to get file. Status code: 404"),
                attempt_sha256=sha(directory/"attempt.json"), termination_sha256=sha(term) if term.exists() else None)


def mas_group(group, report):
    scores, failures, examples = report["tasks"], {}, {}
    check(len(scores) == 80, "MAS task count")
    for cp in sorted((group/"checkpoints").glob("batch_*.json")):
        batch = read(cp)
        check(len(batch["task_ids"]) == len(batch["final_attempt_ids"]) == 10, "Invalid MAS checkpoint")
        for tid, aid in zip(batch["task_ids"], batch["final_attempt_ids"]):
            d = group/"attempts"/tid/aid
            a = read(d/"attempt.json")
            check(a["task_id"] == tid and a["attempt_id"] == aid and a["native_score"] == scores[tid]["native_score"],
                  "Checkpoint and final native score differ")
            if a["status"] == "env_unrecoverable":
                issues = []
                for f in sorted(d.parent.glob("*/attempt.json")):
                    issues.append(mas_issue(f.parent, read(f)))
                failures[tid] = sorted(issues, key=lambda x: x["number"])
            if a["native_score"] == 1:
                result_dir = d/a["native_result_dir"]
                check(float((result_dir/"result.txt").read_text()) == 1 and tid not in examples, "MAS result mismatch")
                examples[tid] = mas_episode(d, a, result_dir)
    check(len(examples) == 29, "Expected 29 native full trajectories")
    classes = Counter({k: 0 for k in MAS_CLASSES})
    for x in examples.values():
        classes.update(x["returned"])
    all_gui = sum(x["all_gui_wait"] for x in examples.values())
    return dict(successful_tasks=29, env_steps=sum(classes.values()), returned_classes=classes,
                step_shares={k: rate(n, sum(classes.values())) for k,n in classes.items()},
                all_gui_wait_tasks=rate(all_gui, len(examples)),
                all_single_gui_or_wait_tasks=sum(x["all_single_gui_or_wait"] for x in examples.values()),
                gui_typed_shell_steps=sum(x["gui_typed_shell_steps"] for x in examples.values()),
                returned_gui_schema_atoms=sum(x["student_schema_gui_atoms"] for x in examples.values()),
                tasks=dict(sorted(examples.items()))), failures


def audit(test_root):
    groups, failures, hashes = {}, {}, {}
    reports = {}
    for g in ("group_a", "group_b", "full_mas"):
        directory = test_root/g
        src = directory/"report.json"
        report = read(src)
        reports[g] = report
        groups[g], failures[g] = (mas_group if g == "full_mas" else student_group)(directory, report)
        hashes[g] = sha(src)
    check(len({v["test_manifest_sha256"] for v in reports.values()}) == 1, "Manifest mismatch")
    check(len({v["run_commit"] for v in reports.values()}) == 1, "Native run commit mismatch")
    ids = [{t["id"] for t in reports[g]["task_results"]} for g in ("group_a","group_b")]
    check(ids[0] == ids[1] == set(reports["full_mas"]["tasks"]), "Study task identities differ")
    scores = {g: {t["id"]: t["native_score"] for t in reports[g]["task_results"]} for g in ("group_a","group_b")}
    scores["full_mas"] = {tid:v["native_score"] for tid,v in reports["full_mas"]["tasks"].items()}
    return dict(schema_version=1, run_commit=reports["group_a"]["run_commit"],
                test_manifest_sha256=reports["group_a"]["test_manifest_sha256"], report_sha256=hashes,
                study_tasks=80, groups=groups, env_unrecoverable=failures,
                env_overlap={g1+"__"+g2: sorted(set(failures[g1])&set(failures[g2]))
                             for g1,g2 in (("group_a","group_b"),("group_a","full_mas"),("group_b","full_mas"))},
                scores_for_env_cases={tid: {g: v[tid] for g,v in scores.items()}
                                      for tid in sorted(set().union(*failures.values()))},
                definitions={
                    "student_population":"每组独立按最终原生评分恰为零选取76/80，道次分母固定76；未评分、成功、早先重试均排除。",
                    "early":"1起计。主口径在前N个实际返回的学生原子动作内，出现相邻语义重复（原生equivalent，坐标容差2像素，同一字段；排除wait/scroll），或连续两次公开证据支持无效（可为不同操作）；任一达到计该题一次。另按含PROBE在内的前N次模型决策计，burst可含多步。短轨迹仍在分母。",
                    "no_effect":"仅接受同scope且与该event执行回执前后截图哈希一致的no_effect_supported；原生判据还要求非空控件完全相同。双步均须满足。PROBE、reset、失败或缺测操作中断相邻性。合理等待、恢复和已观测进度均中断。未知进度单独保留，概率与模型提醒不参与判据。",
                    "interpretation":"前缀事件为重复/停滞信号；同一动作可能合理，后续可能恢复。首现并非持续卡死或最终零分的因果证明。",
                    "student_actions":"proposed_atoms为合法ACT提议内全部原子动作（含burst截断的尾部）；executed_atoms仅计成功返回的环境动作。PROBE及DONE(FINISH)按模型决策另计。click(button=right)计为right_click。",
                    "mas_actions":"分母为满分最终尝试所有返回的原生env.step，含内部WAIT；来自environment_actions，主循环按(step_num,实际代码)与traj逐次匹配。纯GUI单步=原生解析器仅产1个合法原子操作；GUI序列可产多个原子操作。裸WAIT按原生时序单列。未执行DONE不在环境步分母。",
                    "pure_trajectory":"整条均为可解析GUI操作/裸WAIT，无脚本调度或已识别命令行文本。另列严格单原子+WAIT。单纯执行成功不证明一条示范可从任意中间状态重放。gui_typed_shell_steps仅标注本次实际观察到的终端文件权限操作。",
                    "env":"三次尝试均无原生分数。异常类与评分缺失跟踪分别来自原始attempt、first_failure、frame_contract、termination与runner；原生验证器内部判断不是OSWorld最终得分。"},
                recommendation={
                    "teacher_takeover_default":False,
                    "dagger":"54题主实验采用 teacher_takeover=False，保留学生访问的状态分布，优先在上述事件询标。若测训练期救援，单列训练消融，每局最多1次、每次最多2个实际动作，标记executed_by=teacher_takeover；评测始终禁用。既有零分轨迹无法估计接管的因果收益。",
                    "offline_sft_gui_only_default":True,
                    "offline_sft":"后续获准的4C用gui_only=True采完整可示范成功轨迹，禁用cli_run、open_app和办公脚本封装；导出时再核对学生schema、前动作观察与终端命令用途。原生成功轨迹的GUI筛选可另作对照；脚本后的可执行状态可能由学生无法复现。完整成功率和可导出量须在训练划分独立实测。"})


def pct(r):
    return f'{r["n"]}/{r["denominator"]}（{100*r["rate"]:.1f}%）'


def markdown(data):
    a,b,m = (data["groups"][g] for g in ("group_a","group_b","full_mas"))
    lines = ["# 阶段 4A.1 失败深度与动作空间审计", "",
             "三组均为同一批80题。A/B分开统计各自最终原生评分为零的76题，Full MAS统计最终满分的29题。",
             "", "## 学生在哪一步出现重复或可验证停滞", "",
             "| 前缀与指标 | A 前4步 | A 前5步 | B 前4步 | B 前5步 |", "|---|---:|---:|---:|---:|"]
    for clock, desc in (("executed_atom","已执行原子动作"),("student_decision","模型决策")):
        for flag, name in (("repeat_or_two_no_effect","重复或连续两次无效"),("repeat","相邻语义重复"),
                           ("two_no_effect","连续两次有证据的无效"),("repeat_and_two_no_effect","两次均无效且动作重复")):
            vals = [pct(g["early"][clock][k][flag]) for g in (a,b) for k in ("4","5")]
            lines.append("| "+" | ".join([desc+" · "+name]+vals)+" |")
    lines.extend(["",data["definitions"]["early"],"",data["definitions"]["no_effect"],"",data["definitions"]["interpretation"],"",
                  "## 学生动作分布","",
                  "| 原子动作 | A 提议 | A 执行（占比） | B 提议 | B 执行（占比） |","|---|---:|---:|---:|---:|"])
    for op in GUI_OPS:
        cols=[]
        for g in (a,b):
            n=g["executed_atoms"][op]
            cols += [str(g["proposed_atoms"][op]), f'{n}（{n/sum(g["executed_atoms"].values()):.1%}）']
        lines.append("| "+" | ".join([op]+cols)+" |")
    lines += ["| 合计 | "+" | ".join(str(sum(g[k].values())) for g in (a,b) for k in ("proposed_atoms","executed_atoms"))+" |",
              "", "以下为模型决策次数，分母与原子动作不同。", "",
              "| 决策 | A | B |","|---|---:|---:|"]
    for md in ("ACT","PROBE","DONE","ABSTAIN","invalid"):
        lines.append(f'| {md} | {a["decision_modes"][md]} | {b["decision_modes"][md]} |')
    lines += ["",data["definitions"]["student_actions"],"",
              f'实际动作的公开判据中，A 有 {a["public_progress_status"]["progress_unknown"]} 次进度未知、{a["public_progress_status"]["no_effect_supported"]} 次无效，B 分别为 {b["public_progress_status"]["progress_unknown"]} 与 {b["public_progress_status"]["no_effect_supported"]} 次。',"",
              "两组零分局均未提议或执行滚动；单击占实际执行约一半，拖动仅个位数。该分布只描述零分子集。", "",
              "**DAgger R0 建议**　"+data["recommendation"]["dagger"],"",
              "## 满分 Full MAS 轨迹的实际动作", "",
              "| 真实返回的环境步 | 次数 / 总数（占比） |","|---|---:|"]
    for k,title in zip(MAS_CLASSES, ("单个学生GUI原子动作","学生GUI动作序列","原生等待（含内部等待）","cli_run","open_app","LibreOffice脚本封装","未识别")):
        lines.append("| "+title+" | "+pct(m["step_shares"][k])+" |")
    lines.extend(["",f'整条轨迹均为GUI或等待的满分题有 **{pct(m["all_gui_wait_tasks"])}**。其余 {m["successful_tasks"]-m["all_gui_wait_tasks"]["n"]} 题含特权动作。若每个环境步只允许一个GUI原子动作或裸WAIT，满足该口径的有 {m["all_single_gui_or_wait_tasks"]} 题。已识别 {m["gui_typed_shell_steps"]} 个通过GUI输入终端命令的环境步，保留在执行语法类别，整轨判断排除。',"",data["definitions"]["mas_actions"],"",
                  "**4C 建议**　"+data["recommendation"]["offline_sft"],"", "## 三次尝试后均无原生评分的任务","",
                  "| 任务 | 领域 | 组 | 实际终止及根因证据 |","|---|---|---|---|"])
    for g, items in data["env_unrecoverable"].items():
        for tid, evidence in sorted(items.items()):
            counts=Counter(r.get("verification_outcome") or r["reason"] for r in evidence)
            desc="、".join(f"{k} × {v}" for k,v in sorted(counts.items()))
            if g == "full_mas":
                if any(r["cleanup_alarm_conflict"] for r in evidence):
                    desc+="；收尾报警冲突，评分未开始"
                if any(r["evaluator_file_404_log_count"] for r in evidence):
                    desc+="；三次均达时限，评分开始后取文件返回404，未落分数"
            lines.append(f'| {tid} | {evidence[0]["domain"]} | {g} | {desc} |')
    lines.extend(["","A/B 无分交集为同一道 OS 题，Full MAS 在该题获满分；Full MAS 的三题均与 A/B 无分题相异。六次学生尝试均在终端输入递归修改权限的指令并按下回车。最后有效观察显示主目录提示符及待提交指令，随后首个异常为截图缺失。该时序支持代理动作影响桌面可用性的解释；日志未确认命令退出状态、实际权限变化或截图服务失效机制。单凭404也无法区分文件未生成或收集异常。","",
                  f'运行代码 `{data["run_commit"]}`，测试清单 SHA-256 `{data["test_manifest_sha256"]}`。JSON 提供逐题首次事件深度、满分轨迹构成、尝试收据摘要与三组源报告哈希。',""])
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args=p.parse_args()
    data=audit(args.test_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/(NAME+".json")).write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
    (args.output_dir/(NAME+".md")).write_text(markdown(data))


if __name__ == "__main__":
    main()
