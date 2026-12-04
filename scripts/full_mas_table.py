"""Seal Stage 3B after three complete official 80-task groups. Offline, no service calls."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

PORTS = ("8110", "8112")
TOKENS = ("prompt_tokens", "completion_tokens")
MANIFEST_SHA = "dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd"
ARMS = ("Full MAS", "A", "B")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts_by_port():
    return {p: Counter() for p in PORTS}


def tally_http(path, task_id):
    """One SDK/transport dispatch is one start, including each retry; no request bodies are needed."""
    starts, ends = {}, {}
    for row in lines(path):
        require(row["event"] in ("start", "end"), "Unknown native HTTP event")
        target = starts if row["event"] == "start" else ends
        call = row["call_id"]
        require(call not in target, "Duplicate HTTP receipt")
        target[call] = row
    require(ends.keys() <= starts.keys(), "HTTP response has no request")
    totals = counts_by_port()
    for call, start in starts.items():
        port = str(start["port"])
        require(port in PORTS and start["task_id"] == task_id, "Wrong task or endpoint in native meter")
        c = totals[port]
        c["calls"] += 1
        c["streaming_calls"] += bool(start.get("streaming"))
        end = ends.get(call, {})
        if end:
            require(end["result"] in ("returned", "send_error", "http_error"), "Unknown HTTP end result")
        c[end.get("result", "unfinished")] += 1
        usage = end.get("usage", {})
        require(isinstance(usage, dict), "Invalid usage receipt")
        missing = False
        for k in TOKENS:
            val = usage.get(k)
            if val is None:
                c["missing_"+k] += 1
                missing = True
                continue
            require(type(val) is int and val >= 0, "Invalid measured token count")
            c["observed_"+k] += val
        c["missing_usage_calls"] += missing
        if end.get("result") == "returned" and not missing:
            c["normal_complete_calls"] += 1
            for k in TOKENS:
                c["normal_"+k] += usage[k]
        if (end.get("error_type") == "WallStop" or end.get("interrupted_by_wall_deadline") is True) and missing:
            c["interrupted_requests_count"] += 1
    return totals


def token_summary(c):
    """Model the missing field at this endpoint's fully returned mean; this is no mathematical upper bound."""
    lost = c["attempts_with_incomplete_dispatch"]
    result = {k: c[k] for k in ("calls","returned","http_error","send_error","unfinished",
                                "streaming_calls","normal_complete_calls","missing_usage_calls",
                                "interrupted_requests_count","attempts_with_incomplete_dispatch",
                                "sampling_unmatched_count")}
    result["dispatch_count_complete"] = not lost
    result["exact_calls"] = None if lost else c["calls"]
    result["interruption_count_complete"] = not lost and not c["unfinished"]
    for k in TOKENS:
        known = c["observed_"+k]
        missing = c["missing_"+k]
        denom = c["normal_complete_calls"]
        mean = c["normal_"+k] / denom if denom else None
        result[k] = {
            "observed_lower_bound": known, "exact_total": None if missing or lost else known,
            "requests_missing_field": missing, "normal_return_mean": mean,
            "mean_imputed_total": None if lost else known if not missing else
                                  known + missing*mean if mean is not None else None,
        }
    return result


def group_outcomes(m, tasks, chosen):
    by = {}
    for kind in ("domain","macro_category","seen"):
        buckets = defaultdict(list)
        for task in tasks:
            label = ("Unseen" if task["domain"]=="gimp" else "Seen") if kind=="seen" else task[kind]
            buckets[label].append(chosen[task["id"]])
        by[kind] = {label:m.performance(rows) for label,rows in sorted(buckets.items())}
    return m.performance(list(chosen.values())), by


def audit_actions(path, a, incomplete):
    requests, terminals = {}, {}
    for row in lines(path) if path.is_file() else ():
        phase, i = row["stage"], row["attempt"]
        if phase=="attempt":
            require(i == len(requests)+1 and
                    (a.get("decisions") is None or row["decision"] <= a["decisions"]), "Invalid environment request")
            requests[i] = row
        else:
            require(phase in ("returned","error") and i in requests and i not in terminals,
                    "Unmatched native environment result")
            require(requests[i]["action"]==row["action"], "Returned action differs from dispatched action")
            terminals[i] = row
    actions = [terminals[i]["action"] for i in sorted(terminals) if terminals[i]["stage"]=="returned"]
    repeated = sum(x==y for x,y in zip(actions,actions[1:]))
    tallies=dict(environment_attempts=len(requests),executed_actions=len(actions),repeated_actions=repeated)
    for k,observed in tallies.items():
        require(a.get(k)==observed or a.get(k) is None and k in incomplete, "Native action counts differ from receipts")
    return tallies


def summarize_mas(m, root, tasks, config, manifest_hash, meter):
    attempts = defaultdict(list)
    action = Counter()
    canonical_action = Counter()
    unknown, canonical_unknown = Counter(), Counter()
    endpoint = counts_by_port()
    chosen = {}
    ids = {}
    costs = {}
    start, end = [], []
    receipts = {}
    actual_sampling = Counter()
    metered_paths = []
    fields=("port","role","model","temperature","top_p","max_tokens","seed","enable_thinking")
    for t in tasks:
        tid = t["id"]
        paths = list((root/"attempts"/tid).glob("*/attempt.json"))
        require(bool(paths), f"Missing MAS task {tid}")
        attempts[tid] = sorted([(read(p),p.parent) for p in paths],key=lambda ap: ap[0]["attempt_number"])
    require({p.parent.parent.name for p in (root/"attempts").glob("*/*/attempt.json")}==set(attempts),
            "Additional task in native attempts directory")
    for offset in range(0,80,10):
        batch=offset//10+1
        checkpoint=root/"checkpoints"/f"batch_{batch:02d}.json"
        ck=read(checkpoint)
        batch_ids=[t["id"] for t in tasks[offset:offset+10]]
        require(ck["batch"]==batch and ck["task_ids"]==batch_ids, "Checkpoint task order mismatch")
        finals=ck["final_attempt_ids"]
        if isinstance(finals,dict):
            require(set(finals)==set(batch_ids), "Checkpoint ID mismatch")
            finals=[finals[tid] for tid in batch_ids]
        require(finals==[attempts[t][-1][0]["attempt_id"] for t in batch_ids], "Checkpoint final attempts differ")
        receipts[f"batch_{batch:02d}"]=sha(checkpoint)
        for task in tasks[offset:offset+10]:
            tid=task["id"]
            rows=attempts[tid]
            require(1<=len(rows)<=3 and [a["attempt_number"] for a,_ in rows]==list(range(1,len(rows)+1)),
                    "Invalid retry history")
            per_task=Counter()
            attempts_public=[]
            for idx,(a,folder) in enumerate(rows,1):
                ident=a["attempt_id"]
                require(ident==folder.name and ident not in ids and a["task_id"]==tid and
                        a["domain"]==task["domain"] and a["test_manifest_sha256"]==manifest_hash and
                        a["run_commit"]==config["run_commit"] and a["logical_batch"]==batch,
                        "Task, attempt or frozen run identity mismatch")
                ids[ident]=tid
                score=m.checked_score(a)
                last=idx==len(rows)
                require(score is None or last, "Task retried after native score")
                if last:
                    require((score is not None and a["status"]=="scored") or
                            (score is None and len(rows)==3 and a["status"]=="env_unrecoverable"),
                            "Missing terminal native score/disposition")
                else:
                    require(a["status"]=="unscored", "Unexpected retried attempt state")
                if a.get("native_result_dir") is not None:
                    result_file=m.local(folder,a["native_result_dir"])/"result.txt"
                    if result_file.exists():
                        require(float(result_file.read_text().strip())==score,"Native score receipt differs")
                    else:
                        require(score is None,"Missing native result.txt")
                else:
                    require(score is None,"Scored MAS attempt has no native result directory")
                recovered = a.get("progress_reconstructed",False)
                incomplete=set(a.get("incomplete_progress_fields",[]))
                require(not incomplete or recovered,"Missing progress has no recovery receipt")
                decisions=a.get("decisions")
                done=a.get("done_claimed")
                require((type(done) is bool or done is None and "done_claimed" in incomplete) and
                        (type(decisions) is int and 0<=decisions<=25 or decisions is None and "decisions" in incomplete),
                        "Invalid native budget/DONE receipt")
                act = audit_actions(folder/"environment_actions.jsonl", a, incomplete)
                require(act["environment_attempts"]<=30, "Native action budget exceeded")
                life = m.optional_rows(folder/"vm_lifecycle.jsonl")
                require(not any(r.get("attempt_id")!=ident for r in life), "VM owned by different attempt")
                vm_s=m.vm_seconds(life)
                require(score is None or vm_s>0 or recovered,"Scored MAS task lacks VM runtime")
                started, ended=a["started_unix"], a["ended_unix"]
                require(math.isfinite(started) and math.isfinite(ended) and ended>=started,"Invalid attempt clock")
                start.append(started)
                end.extend([ended,*(r["unix"] for r in life if r["event"]=="removed")])
                guard=a.get("meter_guard",{})
                dispatch_complete=(a.get("http_dispatch_count_complete",True) and guard.get("ok",True)
                                   and not (folder/"metering_incomplete.json").exists())
                path=folder/"native_http.jsonl"
                if path.is_file():
                    tally=tally_http(path,tid)
                    metered_paths.append(path)
                else:
                    proven_empty=(a.get("http_dispatch_count_complete") is True or a.get("native_policy_started") is False
                                  ) and not life and not decisions and not act["environment_attempts"]
                    require(recovered and not dispatch_complete or proven_empty,
                            "Missing HTTP instrumentation without recovery evidence")
                    tally=counts_by_port()
                sampling_counts=Counter()
                for s in m.optional_rows(folder/"native_sampling.jsonl"):
                    settings=tuple(s[k] for k in fields)
                    port=str(s["port"])
                    require(port in PORTS and s["enable_thinking"] is False, "Invalid native sampling receipt")
                    sampling_counts[port]+=1
                    actual_sampling[settings]+=1
                for port, c in tally.items():
                    require(not dispatch_complete or sampling_counts[port]==c["calls"],
                            "Sampling records differ from wire requests")
                    c["sampling_unmatched_count"]+=abs(sampling_counts[port]-c["calls"])
                    c["attempts_with_incomplete_dispatch"]+=int(not dispatch_complete)
                    if dispatch_complete and port in guard.get("http_calls",{}):
                        require(c["calls"]==guard["http_calls"][port],"HTTP count differs from per-episode guard")
                    endpoint[port].update(c)
                local=Counter(**act,decisions=decisions or 0,vm_seconds=vm_s,
                              false_done=int(done is True and score is not None and score<1),
                              unverified_done=int(done is True and score is None),
                              budget_exhausted=int(bool(a.get("budget_reason"))))
                unresolved=Counter({k:1 for k in (*act,"decisions") if k in incomplete})
                if "budget_reason" in incomplete and a.get("budget_reason") is None:
                    unresolved["budget_exhausted"]=1
                if done is not True and "done_claimed" in incomplete:
                    if score is None:
                        unresolved["unverified_done"]=1
                    elif score<1:
                        unresolved["false_done"]=1
                if "vm_seconds" in incomplete or recovered and score is not None and vm_s==0:
                    unresolved["vm_seconds"]=1
                unknown.update(unresolved)
                action.update(local)
                per_task.update(local)
                if last:
                    canonical_action.update(local)
                    canonical_unknown.update(unresolved)
                attempts_public.append({"number":idx,"status":a["status"],"native_score":score,
                                        "budget_reason":a.get("budget_reason"),
                                        "progress_reconstructed":recovered,"incomplete_progress_fields":sorted(incomplete),
                                        "http_dispatch_count_complete":bool(dispatch_complete),
                                        "error_fingerprint":(a.get("error_fingerprint") if
                                            re.fullmatch("[a-f0-9]{64}",str(a.get("error_fingerprint",""))) else None),
                                        "http_calls":{p:tally[p]["calls"] for p in PORTS}})
            chosen[tid]=rows[-1][0]
            costs[tid]={"domain":task["domain"],"attempts":len(rows),"metrics":dict(per_task),
                        "history":attempts_public,"native_score":chosen[tid]["native_score"]}
    perf,by=group_outcomes(m,tasks,chosen)
    transport=meter.summarize_native_http(metered_paths)
    for p, counts in endpoint.items():
        check=transport[p]
        require(counts["calls"]==check["http_calls"] and counts["missing_usage_calls"]==check["missing_usage_calls"]
                and counts["unfinished"]==check["unfinished_calls"] and counts["http_error"]==check["http_errors"]
                and counts["send_error"]==check["send_errors"] and
                all(counts["observed_"+k]==check["observed_"+k] for k in TOKENS),
                "Native SDK meter and raw HTTP recount differ")
    def behavior(counter,missing):
        repeat=m.rate(counter["repeated_actions"],counter["executed_actions"])
        if missing["repeated_actions"] or missing["executed_actions"]:
            repeat["rate"]=None
        bounds={k:dict(observed_lower_bound=v,attempts_with_incomplete_progress=missing[k],
                       exact_total=None if missing[k] else v) for k,v in counter.items()}
        return dict(counter,repeat_rate=repeat,measurement_bounds=bounds)
    return {"group":"Full MAS","status":"complete","run_commit":config["run_commit"],
            "test_manifest_sha256":manifest_hash,"task_count":len(chosen),"attempt_count":len(ids),
            "outcomes":perf,"breakdown":by,"all_attempt_behavior":behavior(action,unknown),
            "canonical_behavior":behavior(canonical_action,canonical_unknown),"wall_seconds":max(end)-min(start),
            "vm_minutes":action["vm_seconds"]/60,"http":{p:token_summary(c) for p,c in endpoint.items()},
            "interrupted_requests_count":sum(c["interrupted_requests_count"] for c in endpoint.values()),
            "modernbert":{"enabled":False,"model_seconds":0,"scored_steps":0,"mean_ms":None,"steady_mean_ms":None},
            "episode_limits":config["episode_limits"],"service_sampling":config["service_sampling"],
            "role_cap_policy":config.get("role_cap_policy",config.get("native_profile",{}).get("role_cap_policy")),
            "observed_sampling":[dict(zip(fields,settings),requests=n) for settings,n in
                                 sorted(actual_sampling.items(),key=lambda item:repr(item[0]))],
            "concurrency":config["concurrency"],"thread_profile":config["thread_profile"],
            "controller_commit":config["controller_commit"],"run_config_sha256":sha(root/"run_config.json"),
            "controller_sources_sha256":config.get("controller_sources_sha256"),
            "checkpoints_sha256":receipts,"tasks":costs}


def read_ab(m,root,group,tasks,manifest_hash):
    report=read(root/"report.json")
    require(report["status"]=="complete" and report["group"]==group and report["task_count"]==80 and
            report["test_manifest_sha256"]==manifest_hash and report["run_config_sha256"]==sha(root/"run_config.json"),
            f"{group} has no complete frozen 80-task report")
    source={a["id"]:a for a in report["task_results"]}
    require(len(report["task_results"])==80 and set(source)=={t["id"] for t in tasks},"Task set mismatch")
    chosen={t:{"status":"env_unrecoverable" if a["outcome"]=="env_unrecoverable" else "scored",
               "native_score":a["native_score"]} for t,a in source.items()}
    perf,by=group_outcomes(m,tasks,chosen)
    require(perf==report["outcomes"] and by==report["breakdown"] and
            sum(a["attempts"] for a in source.values())==report["attempt_count"],"A/B outcomes disagree")
    return report


def ab_row(report):
    all_=report["all_attempt_metrics"]
    s=all_["model_ms_scored_all"]
    http={}
    for p in PORTS:
        d=all_["http_"+p]
        http[p]={"calls":d["calls"],"interrupted_requests_count":None,
                 "transport_interrupted":d["interrupted"],"tokens_unknown_requests":d["tokens_unknown_requests"]}
        for k in TOKENS:
            http[p][k]={"observed_lower_bound":d[k],"exact_total":None if d["tokens_unknown_requests"] else d[k]}
    def behavior(data):
        return {"executed_actions":data["real_executed_actions"],"repeated_actions":data["repeat_rate"]["numerator"],
                "repeat_rate":data["repeat_rate"],"false_done":data["false_done"],"unverified_done":data["unverified_done"],
                "budget_exhausted":data["budget_exhausted"],"environment_attempts":data["environment_attempts"]}
    return {"group":report["group"],"run_commit":report["run_commit"],"task_count":80,"attempt_count":report["attempt_count"],
            "outcomes":report["outcomes"],"breakdown":report["breakdown"],"all_attempt_behavior":behavior(all_),
            "canonical_behavior":behavior(report["canonical_behavior"]),"http":http,"wall_seconds":report["wall_seconds"],
            "vm_minutes":all_["vm_minutes"],"modernbert":{"enabled":report["group"]=="B","model_seconds":all_["model_all_score_call_seconds"],
            "scored_steps":s["denominator"],"mean_ms":s["rate"],"steady_mean_ms":all_["model_ms_steady"]["rate"],
            "steady_steps":all_["model_ms_steady"]["denominator"]},
            "service_sampling":report["service_sampling"],"episode_limits":report["episode_limits"],
            "concurrency":report["concurrency"],"thread_profile":report["thread_profile"],
            "calibration_sha256":report["calibration_sha256"]}


def per_full(m,row):
    h=row["http"]; n=row["outcomes"]["full"]
    costs={"wall_seconds":row["wall_seconds"],"vm_minutes":row["vm_minutes"],
           "executed_actions":row["all_attempt_behavior"]["executed_actions"],
           "http_calls":sum(v["calls"] for v in h.values())}
    for p in PORTS:
        costs[p+"_http_calls"]=h[p]["calls"]
        for k in TOKENS:
            costs[p+"_"+k+"_lower_bound"]=h[p][k]["observed_lower_bound"]
    result={k:m.rate(value,n) for k,value in costs.items()}
    affected={p for p in PORTS if h[p].get("dispatch_count_complete") is False}
    bounds=row["all_attempt_behavior"].get("measurement_bounds",{})
    for key, item in result.items():
        if key.endswith("_lower_bound"):
            field="prompt_tokens" if "prompt_tokens" in key else "completion_tokens"
            lower=h[key[:4]][field]["exact_total"] is None
        elif key.endswith("http_calls"):
            lower=bool(affected) if key=="http_calls" else key[:4] in affected
        else:
            source={"vm_minutes":"vm_seconds","executed_actions":"executed_actions"}.get(key)
            lower=source in bounds and bounds[source]["exact_total"] is None
        item["lower_bound_only"]=lower
    return result


NOTES = {
    "success":"满分=1，部分分在 0 与 1 之间。总体分母固定为 80。连续得分对未评分给 0，另列仅有原生评分的均值。",
    "cost":"最终一次尝试决定每题成绩。全部尝试和重试计入成本，每次验证成功成本的分母为独立满分题数。",
    "tokens":"按端口对每个已观察的返回 token 字段求和，得到用量下界。存在缺值时精确总量为 null。",
    "imputation":"按端口、按字段，以正常完整返回请求的均值填充缺值。该情景估计对应计划中所称的估算上界，实际用量可能更高或更低。缺少正常返回样本时不作估计。",
    "interruptions":"1200 秒预算中断计数仅采用明确标识的在途请求。无终态、其他传输错误和缺用量另列。",
    "recovery":"中途恢复且记录不全的尝试按观察下界列示，独立标注缺证尝试数。总请求数未知时，不对总体 token 做均值插补。动作分子或分母可能遗漏时不报告精确重复率。",
    "repeat":"Full MAS 按连续相同的原生 env.step 命令计数，含原生内部等待；A/B 沿用学生动作语义等价口径。",
    "done":"报告中误 DONE 仅计声称完成且原生得分低于 1 的尝试。声称完成但没有原生分数的尝试单列。",
    "time":"墙钟从正式队列最早一次尝试启动到最后尝试或容器清理结束。VM 分钟逐实例累加实际 start 至 removed 的生命周期。",
}


def number(x):
    return "—" if x is None else f"{x:.4f}".rstrip("0").rstrip(".") if isinstance(x,float) else str(x)


def bounded(x,lower):
    return ("≥"+number(x)) if lower and x is not None else number(x)


def markdown(table):
    rows=table["groups"]
    out=["# OSWorld 官方 80 题 · Table 1","",f"三组使用相同的 80 道题，实验提交为 `{rows['A']['run_commit']}`。"
         f"Full MAS 调度代码提交为 `{rows['Full MAS']['controller_commit']}`。逐题原生分数见随附 JSON。","",
         "| 指标 | Full MAS | A | B |","|---|---:|---:|---:|"]
    def add(label,fn):
        out.append("| "+label+" | "+" | ".join(number(fn(rows[g])) for g in ARMS)+" |")
    for key,label in (("full","满分"),("partial","部分分"),("zero","零分"),("unscored","未评分"),
                      ("env_unrecoverable","环境不可恢复"),("scored","有原生分数")):
        add(label,lambda r:r["outcomes"][key])
    for key,label in (("binary_sr_all","Binary SR"),("continuous_sr_all_missing_as_zero","连续得分均值（80题）"),
                      ("continuous_sr_scored","连续得分均值（仅有评分）"),("partial_credit_rate_all","部分得分题占比")):
        add(label,lambda r:r["outcomes"][key]["rate"])
    add("正式尝试（含重试）",lambda r:r["attempt_count"])
    for key,label in (("false_done","误 DONE"),("unverified_done","无评分 DONE"),("budget_exhausted","耗尽预算"),
                      ("executed_actions","实际动作"),("repeated_actions","重复动作")):
        add(label+"（全部尝试）",lambda r:bounded(r["all_attempt_behavior"][key],
            r["all_attempt_behavior"].get("measurement_bounds",{}).get(key,{}).get("attempts_with_incomplete_progress",0)))
    add("重复率",lambda r:r["all_attempt_behavior"]["repeat_rate"]["rate"])
    for p in PORTS:
        add(p+" HTTP 请求",lambda r:bounded(r["http"][p]["calls"],r["http"][p].get("dispatch_count_complete") is False))
        for k in TOKENS:
            add(p+" "+k+" 下界",lambda r:r["http"][p][k]["observed_lower_bound"])
    for k,label in (("wall_seconds","墙钟秒"),("vm_minutes","VM 分钟")):
        add(label,lambda r:bounded(r[k],k=="vm_minutes" and
            r["all_attempt_behavior"].get("measurement_bounds",{}).get("vm_seconds",{}).get("attempts_with_incomplete_progress",0)))
    for k,label in (("model_seconds","ModernBERT 模型总秒数"),("mean_ms","ModernBERT 评分步均毫秒"),
                    ("steady_mean_ms","ModernBERT 稳态步均毫秒")):
        add(label,lambda r:r["modernbert"][k])
    for k in rows["Full MAS"]["cost_per_verified_full"]:
        add(k+" / 独立满分题",lambda r:bounded(r["cost_per_verified_full"][k]["rate"],
                                            r["cost_per_verified_full"][k]["lower_bound_only"]))
    out+=["","## Full MAS 用量缺失与插补","",
          "| 端口 | 1200 秒中断 | 缺完整用量 | 无结束记录 | 输入下界 | 输入均值插补总量 | 输出下界 | 输出均值插补总量 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p,h in rows["Full MAS"]["http"].items():
        values=[p,bounded(h["interrupted_requests_count"],not h["interruption_count_complete"]),
                h["missing_usage_calls"],h["unfinished"]]
        values += [h[k][f] for k in TOKENS for f in ("observed_lower_bound","mean_imputed_total")]
        out.append("| "+" | ".join(map(number,values))+" |")
    for key,title in (("domain","领域"),("macro_category","宏观分类"),("seen","Seen / Unseen")):
        out+=["","## "+title,"","| 分层 | n | 满分 MAS / A / B | 连续均值 MAS / A / B（缺失按零） |",
              "|---|---:|---|---|"]
        for label in rows["A"]["breakdown"][key]:
            vals=[rows[g]["breakdown"][key][label] for g in ARMS]
            out.append("| "+label+" | "+str(vals[0]["tasks"])+" | "+" / ".join(str(v["full"]) for v in vals)
                       +" | "+" / ".join(number(v["continuous_sr_all_missing_as_zero"]["rate"]) for v in vals)+" |")
    if "canary" in rows["B"]:
        gate=rows["B"]["canary"]
        coverage=gate["detector_scored_coverage"]
        out+=["","## B 组首批门禁","",f"前十题动作窗口评分覆盖为 {coverage['numerator']}/{coverage['denominator']}。"
              f"未通过项目为 {', '.join(gate['failed_checks']) or '无'}。"
              + ("后续批次按项目方单独放行执行。" if gate["continuation_recorded"] else "")]
    out+=["","## 统计口径","",*["- "+s for s in NOTES.values()],"",f"冻结清单 SHA-256 `{table['test_manifest_sha256']}`。"]
    return "\n".join(out)+"\n"


def build(m, root, manifest, meter, run_commit):
    fingerprint=sha(manifest)
    spec=read(manifest)
    tasks=spec["tasks"]
    ids=[t["id"] for t in tasks]
    require(fingerprint==MANIFEST_SHA and len(set(ids))==len(tasks)==80 and ids==spec["task_ids"],
            "Use the official frozen 80-task manifest")
    ab={k:read_ab(m,root/("group_"+k.lower()),k,tasks,fingerprint) for k in ("A","B")}
    m.comparison(ab["A"],ab["B"])
    folder=root/"full_mas"
    cfg=read(folder/"run_config.json")
    require(cfg["test_manifest_sha256"]==fingerprint and
            cfg["run_commit"]==ab["A"]["run_commit"]==ab["B"]["run_commit"]==run_commit and
            tuple(cfg["episode_limits"][k] for k in ("decisions","environment_attempts","seconds"))==(25,30,1200),
            "Wrong native evaluation contract")
    full=summarize_mas(m,folder,tasks,cfg,fingerprint,meter)
    rows={k:ab_row(r) for k,r in ab.items()}
    full["cost_per_verified_full"]=per_full(m,full)
    full["definitions"]=NOTES
    rows["Full MAS"]={k:v for k,v in full.items() if k not in ("tasks","checkpoints_sha256","definitions")}
    for k in ("A","B"):
        rows[k]["cost_per_verified_full"]=per_full(m,rows[k])
    b_canary=root/"group_b/canary.json"
    if b_canary.is_file():
        first=read(b_canary)
        require(first["run_commit"]==cfg["run_commit"] and first["test_manifest_sha256"]==fingerprint,
                "B first-ten evidence belongs to a different run")
        rows["B"]["canary"]={"passed":first["passed"], "failed_checks":[k for k,v in first["checks"].items() if not v],
                            "detector_scored_coverage":first["metrics"]["scored_coverage"],
                            "continuation_recorded":bool(ab["B"].get("canary_continuation")),
                            "sha256":sha(b_canary)}
    scores={k:{x["id"]:x["native_score"] for x in r["task_results"]} for k,r in ab.items()}
    table={"test_manifest_sha256":fingerprint,"groups":{k:rows[k] for k in ARMS},
           "definitions":NOTES,"group_report_sha256":{k:sha(root/("group_"+k.lower())/"report.json") for k in ab},
           "paired_scores":[{"task_id":tid,"Full MAS":full["tasks"][tid]["native_score"],
                             "A":scores["A"][tid],"B":scores["B"][tid]} for tid in ids]}
    return full,table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-root",type=Path,required=True)
    parser.add_argument("--checkout",type=Path,required=True)
    parser.add_argument("--run-commit",required=True)
    parser.add_argument("--meter-file",type=Path,help="Defaults to the previously verified m2_tools/native_http_meter.py")
    args=parser.parse_args()
    sys.path.insert(0,str(args.checkout.resolve()/"scripts"))
    import osworld_test_metrics as m
    root=args.paper_root.resolve()/"official_test"
    path=args.meter_file or root.parent/"m2_tools/native_http_meter.py"
    module=importlib.util.spec_from_file_location("full_mas_transport",path)
    meter=importlib.util.module_from_spec(module)
    module.loader.exec_module(meter)
    full,table=build(m,root,args.checkout/"manifests/osworld_v1/test_manifest.json",meter,args.run_commit)
    md=markdown(table)
    m.save(root/"full_mas/report.json",full)
    table["group_report_sha256"]["Full MAS"]=sha(root/"full_mas/report.json")
    m.save(root/"week1_table1_mas_a_b.json",table)
    m.save(root/"week1_table1_mas_a_b.md",md)


if __name__=="__main__":
    main()
