# 冻结停滞分类头的 OSWorld 数据溯源

冻结日期为 2026-12-03。**项目方两次直接确认，当前分类头在 PCA 拟合、分类器拟合、验证及模型或超参数选择中使用的 OSWorld 任务并集恰为 28 个 UUID。** 官方策略训练、阈值校准和测试三份清单均须排除表中全部 28 题。各任务在验证、早停或选参中的具体用途未逐项记录。附件中的 175 个窗口是候选数，最终通过筛选并投入训练的窗口数未知。

## 权重与训练清单的关联

1. 2026-12-03 首轮只读审计核对了 Git 发布文件、服务器下载清单和实际部署的分类头。三处 SHA-256 一致，发布文件只包含数值数组，首轮检索当时没有定位到原始拟合清单，工作按约定暂停。
2. 项目方交付《训练任务汇总(1).md》，并第一次直接确认其中 28 个训练任务 ID 用于生成下列 SHA-256 对应的分类头。附件整理日期为 2026-12-03，SHA-256 为 `62eeb16ae22c98870c35ddce86103b906c0ec002e2b38fbc528f9ba9a8512be0`。文件本身列出训练划分的候选窗口，并声明验证与测试未列入表内。
3. 同日，项目方第二次直接确认，上述 28 题之外没有其他 OSWorld 任务用于该头。由此冻结覆盖拟合、验证和选参的 OSWorld 任务并集。按任务 ID 整体排除，无需推断某一题是否同时参与过验证或选参。

附件注明的原始候选窗口文件为 `../local_frontier/review_v2.jsonl`，筛选条件为 `split = train`，池统计来自 `../local_frontier/corpus_v2_summary.json`。审计读到了附件各行并核对了 UUID 和领域；两个原始文件未随表提供，样本筛选和标注未独立复算。权重关联和任务范围的依据是上述两次项目方确认。

| 对象 | 固定位置及 SHA-256 |
| --- | --- |
| 分类头 | 上游 `Xiz233/StateGuard@8aa1e722a09651502b14ff8ac9accdbc82205ab3`，文件 `integrations/structagent/heads/modernbert_large__causal_actions_and_observed_controls__embedding.npz`。Git blob `dabd4331a83dec6376be41df0b315f52d72979d0`，70,405 字节。SHA-256 `74d06072aab2dcc6a907e9509e4c14003472a68c4168c0e7e68d2bea6e0b89f3`。 |
| 发布说明 | 同提交 `integrations/structagent/heads/manifest.json`，SHA-256 `8bf8bd904a24fdbc3e14e8a1d51079072891f11ce291998879726df71b2ff746`。分类头对 1,024 维编码进行 8 维 PCA 投影，再用逻辑回归得到分数。 |
| 服务器 A 部署 | 科研项目根目录下 `StructAgent-base26-stagnation60-20261123/assets/modernbert_large__causal_actions_and_observed_controls__embedding.npz`。字节数和 SHA-256 均与上游一致。同目录 `asset_manifest.json` 记录下载版本与校验结果，SHA-256 `2b7c12cd9724e260ad6e04ce7eaeb3306b846cc0ec0eca29757f1b6e418aaf16`。 |
| 编码器 | `answerdotai/ModernBERT-large@45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`，`model.safetensors` 的 SHA-256 为 `44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f`。 |

## 逐题排除依据

每行沿用项目方训练表的序号和候选窗口计数。28 个 UUID 均与 OSWorld 任务定义核对过，覆盖十个细粒度领域。机读清单 SHA-256 为 `4110dbdcd212878888408682f137dcd8c79b6dc7b979dd263943d5ddd9431daa`。[冻结排除清单](detector_train_exclude.json)

| 原表序号 | OSWorld 任务 ID | 领域 | 候选窗口 |
| ---: | --- | --- | ---: |
| 1 | `04d9aeaf-7bed-4024-bedb-e10e6f00eb7f` | `libreoffice_calc` | 8 |
| 2 | `0810415c-bde4-4443-9047-d5f70165a697` | `libreoffice_writer` | 9 |
| 3 | `0a211154-fda0-48d0-9274-eaac4ce5486d` | `libreoffice_impress` | 6 |
| 4 | `0ed39f63-6049-43d4-ba4d-5fa2fe04a951` | `vs_code` | 6 |
| 5 | `10a730d5-d414-4b40-b479-684bed1ae522` | `thunderbird` | 8 |
| 6 | `1d17d234-e39d-4ed7-b46f-4417922a4e7c` | `libreoffice_calc` | 5 |
| 7 | `1e8df695-bd1b-45b3-b557-e7d599cf7597` | `libreoffice_calc` | 1 |
| 8 | `215dfd39-f493-4bc3-a027-8a97d72c61bf` | `vlc` | 8 |
| 9 | `358aa0a7-6677-453f-ae35-e440f004c31e` | `libreoffice_impress` | 8 |
| 10 | `3680a5ee-6870-426a-a997-eba929a0d25c` | `multi_apps` | 2 |
| 11 | `368d9ba4-203c-40c1-9fa3-da2f1430ce63` | `chrome` | 7 |
| 12 | `4783cc41-c03c-4e1b-89b4-50658f642bd5` | `os` | 7 |
| 13 | `53ad5833-3455-407b-bbc6-45b4c79ab8fb` | `vs_code` | 2 |
| 14 | `6c4c23a1-42a4-43cc-9db1-2f86ff3738cc` | `chrome` | 7 |
| 15 | `7b1e1ff9-bb85-49be-b01d-d6424be18cd0` | `thunderbird` | 7 |
| 16 | `7c4cc09e-7a92-40dd-8338-b2286535c4ed` | `vs_code` | 7 |
| 17 | `7ff48d5b-2df2-49da-b500-a5150ffc7f18` | `multi_apps` | 7 |
| 18 | `a1af9f1c-50d5-4bc3-a51e-4d9b425ff638` | `thunderbird` | 8 |
| 19 | `a669ef01-ded5-4099-9ea9-25e99b569840` | `libreoffice_impress` | 4 |
| 20 | `b21acd93-60fd-4127-8a43-2f5178f4a830` | `libreoffice_writer` | 8 |
| 21 | `bb8ccc78-479f-4a2f-a71e-d565e439436b` | `libreoffice_writer` | 6 |
| 22 | `da46d875-6b82-4681-9284-653b0c7ae241` | `chrome` | 9 |
| 23 | `ee9a3c83-f437-4879-8918-be5efbb9fac7` | `multi_apps` | 1 |
| 24 | `f3977615-2b45-4ac5-8bba-80c17dbe2a37` | `vlc` | 9 |
| 25 | `f4aec372-4fb0-4df5-a52b-79e0e2a5d6ce` | `gimp` | 7 |
| 26 | `f9be0997-4b7c-45c5-b05c-4612b44a6118` | `os` | 3 |
| 27 | `fba2c100-79e8-42df-ae74-b592418d54f4` | `vlc` | 6 |
| 28 | `fbb548ca-c2a6-4601-9204-e39a2efc507b` | `gimp` | 9 |
| **合计** | **28 个不同任务** | **10 个领域** | **175** |

## 与历史实验的交集

| 历史清单 | 任务数 | 与 28 题重叠 | 历史清单 SHA-256 |
| --- | ---: | ---: | --- |
| main60 | 60 | 28 | `711bdb76854802cb848216dcbdbcf4bb9c1a75c6245cb1a36bd5d16c6f820065` |
| Step B.2 对照 | 12 | 0 | `8d7150734fd85a1487f55ba2624ac70f22c2c3ce3208df4cfb0d72fd3081c81c` |
| Step B.3 影子校准 | 7 | 0 | `e2377eca98e4245251e2dc17f15d474d91b715c1ad6660117a80c793b3379d1b` |

历史 main60 运行使用了已拟合的分类头，本轮运行期间冻结权重。按任务身份复核，其中 28 题已有分类头训练暴露。B.2 的 12 题满足与本分类头排除清单无交集这一条件。`gimp` 有 2 道分类头训练题，`libreoffice_calc` 有 3 道。后续对其中一个应用的留出声明，只能涵盖协议实际隔离的策略训练和阈值校准阶段。
