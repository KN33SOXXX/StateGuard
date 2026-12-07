# Clean 4C · 10 题防塌缩金丝雀

修复与运行提交为 `f928f8e49f60ec1f1841d3a910c253fe5fe792f9`。训练与评测均以同一修复树进行。10 题清单在重训前冻结。

同一 10 题上，PROBE 占比从 98.80% 降至 15.43%，满分从 1/10 变为 2/10。剩余整局 PROBE 出现在 `libreoffice_writer` 题 `8472fece-c7dd-4241-8d65-9b3cd1a0b568`，该题贡献了 Clean 4C 的 25/25 次 PROBE。另外七道按旧塌缩轨迹分层抽取的题中，7 题没有输出 PROBE，获得原生满分 0 题。

## 防塌缩门禁

| 门禁 | 结果 | 实测 |
|---|---|---|
| PROBE ≤20% 且非空控件下整局 25 次 PROBE 为 0 题 | 未通过 | 15.43%，1/10 题 |
| ACT ≥80% 且 schema 合法率 100% | 通过 | 83.33%，162/162 |
| 同题三组均有逐题行为与评分处置 | 通过 | 10 题 × 3 组 |
| 无缺分且教师 HTTP 为 0 | 通过 | 缺分 0，教师 HTTP 0 |

四项门禁未全部通过。另行核验原能力保留：Group A 原满分 3 题中，旧 4C 保留 1 题，Clean 4C 保留 2 题。

| 相同 10 题 | 满分率 | 首步 PROBE | 全部决策 | ACT | PROBE | FINISH | ABSTAIN | 合法返回 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean 4C | 2/10（20.00%） | 1/10 | 162 | 135（83.33%） | 25（15.43%） | 2 | 0 | 162/162 |
| Old 4C | 1/10（10.00%） | 9/10 | 250 | 3（1.20%） | 247（98.80%） | 0 | 0 | 250/250 |
| Group A | 3/10（30.00%） | 2/10 | 166 | 140（84.34%） | 25（15.06%） | 1 | 0 | 166/166 |

每题只取最终尝试；重试只适用于缺原生评分的题。三组各自的决策总数作行为比例分母。该子集富集旧失败题，旧 4C 在相同 10 题上的 PROBE 为 247/250（98.80%），全 80 题为 1,782/2,000（89.10%）。此处结论只适用于金丝雀。

## 10 题同题对照

下表每格依次为原生分数、首步模式、ACT/PROBE/FINISH 次数，其他返回另列 JSON。前三行为 Group A 的全部原满分题。其余七题来自旧 4C 连续 25 次 PROBE 的 45 道零分题，按预注册领域从可选 ID 中取字典序最小项，排除已选。

| 任务与领域 | Clean 4C | Old 4C | Group A |
|---|---|---|---|
| `8472fece-c7dd-4241-8d65-9b3cd1a0b568` · libreoffice_writer | 0 · PROBE · 0/25/0 | 0 · PROBE · 0/25/0 | 1 · ACT · 9/0/0 |
| `510f64c8-9bcc-4be1-8d30-638705850618` · multi_apps | 1 · ACT · 19/0/1 | 0 · ACT · 1/24/0 | 1 · ACT · 12/0/0 |
| `4127319a-8b79-4410-b58a-7a151e15f3d7` · os | 1 · ACT · 3/0/1 | 1 · PROBE · 2/23/0 | 1 · ACT · 4/0/1 |
| `23393935-50c7-4a86-aeea-2b78fd089c5c` · os | 0 · ACT · 23/0/0 | 0 · PROBE · 0/25/0 | 0 · PROBE · 9/16/0 |
| `37608790-6147-45d0-9f20-1137bb35703d` · libreoffice_calc | 0 · ACT · 14/0/0 | 0 · PROBE · 0/25/0 | 0 · ACT · 18/0/0 |
| `59f21cfb-0120-4326-b255-a5b827b38967` · vlc | 0 · ACT · 23/0/0 | 0 · PROBE · 0/25/0 | 0 · ACT · 16/0/0 |
| `72f83cdc-bf76-4531-9a1b-eb893a13f8aa` · gimp | 0 · ACT · 16/0/0 | 0 · PROBE · 0/25/0 | 0 · PROBE · 16/9/0 |
| `185f29bd-5da0-40a6-b69c-ba7f4e0324ef` · multi_apps | 0 · ACT · 11/0/0 | 0 · PROBE · 0/25/0 | 0 · ACT · 13/0/0 |
| `841b50aa-df53-47bd-a73a-22d3a9f73160` · libreoffice_impress | 0 · ACT · 8/0/0 | 0 · PROBE · 0/25/0 | 0 · ACT · 21/0/0 |
| `930fdb3b-11a8-46fe-9bac-577332e2640e` · vs_code | 0 · ACT · 18/0/0 | 0 · PROBE · 0/25/0 | 0 · ACT · 22/0/0 |

## 修复、回归与样本门禁

1. Offline 与 DAgger 的共享训练样本过滤器分别记账恢复性 WAIT、非空控件 PROBE 和合法终止证据。历史 5 条满分轨迹没有接受的终止动作。
2. 按数据量选择单卡梯度累积步数，保存解析后的训练配置、实际学习率、裁剪前后梯度、每步真实样本数和 warmup 零学习率步的回执。
3. 将空 type 编译无动作及渐进验证器 JSON 失败耗尽转为受控策略终止，回到原生 evaluator；关闭录像时保护已有 wall deadline。两个异常分支以实际原生循环源码和模拟 I/O 作回归，本轮没有新增 Full MAS 采集。

本次改动的源码和单测如下。

- `integrations/structagent/dagger.py`
- `integrations/structagent/overlay/lib_episode_budget.py`
- `scripts/full_mas_task.py`
- `scripts/stage4_offline_export.py`
- `scripts/stage4_offline_native.py`
- `scripts/stage4_supervision.py`
- `stateguard/dagger/data.py`
- `stateguard/dagger/export_filter.py`
- `stateguard/dagger/teacher.py`
- `stateguard/dagger/training.py`
- `tests/test_dagger_pipeline.py`
- `tests/test_stage4_dagger_export.py`
- `tests/test_stage4_offline.py`
- `tests/test_stage4_offline_recovery.py`
- `tests/test_stage4_training.py`

Python 3.10.22 全量 CPU pytest：478 项通过，0 项跳过，警告 1 条。

Python 3.11.15 全量 CPU pytest：478 项通过，0 项跳过，警告 1 条。

从旧 4C 五条满分轨迹重导，明确剔除 19 条恢复性 WAIT，保留 51 条 ACT、0 条 PROBE、0 条 FINISH。非空控件 PROBE 为 0。过滤全部口径见 JSON 的 export.disposition。

因果审计 51/51 通过，最长 6035/8192 tokens，prompt 掩码错误、教师字段泄漏、超长与图像占位截断均为 0。

## GPU 3 Fresh LoRA

| 同口径指标 | Old 4C | Clean 4C |
|---|---:|---:|
| 样本 | 70 | 51 |
| 有效 batch | 1 | 4 |
| 峰值学习率 | 1e-5 | 5e-06 |
| 调度 / warmup | linear / 0 | cosine / 3 步 |
| optimizer 步数 | 88 | 19 |
| 实际 epoch | 1.2571 | 1.4706 |
| loss 首→末 | 0.7618 → 0.5361 | 0.8398 → 0.8077 |
| 裁剪前范数 p50 | 4.0654 | 7.5031 |
| 裁剪前范数峰值 | 50.9733 | 13.9289 |
| 梯度裁剪比例 | 85/88（96.59%） | 19/19（100.00%） |

梯度与 loss 全部有限。裁剪前峰值变化 -37.044，裁剪比例变化 +3.41 个百分点。此次同时变更监督样本及训练超参，没有单因素消融。

适配器 SHA-256 为 `f04d963688510eddd53556daf2dff1c8a702b23e2a0c8953c73dcd1ef88b0b2d`。GPU 4 的原生 LoRA 重载与训练产物哈希一致。

## 评测与宿主机回收

评测限已登记的 10 题，双容器、每个 16 线程，停滞检测与教师关闭。每题 25 次决策、30 次环境尝试、1,200 秒，单次 burst 最多 5 个动作。实际尝试 10 次，学生 8114 调用 162 次，8110/8112 的评测调用均为 0。

8114 和 RPC 临时目录已释放，GPU 3–7 均为 0 MiB，原有 37 个运行／40 个总容器逐 ID 匹配。8110/8112 的监听地址与原进程身份相同，核验采用宿主机套接字清单。根盘剩余 7.11 GiB，可用内存 49.13 GiB。停在 10 题门禁。
