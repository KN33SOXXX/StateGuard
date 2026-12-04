# Group B vs Group A on 80 OSWorld tasks

Run commit `83a479f0fb55ec960fc6966080975fd267c77b82`.

VM latency probe commit `759136eea3079c3c31725ef7a2e4d202a42d66ef`. Original receipt SHA-256 `79b1b345d59852db37ed7686cbc24d180ec4407a22f6ab24012703310c68f7cf`.

| Metric | A | B |
|---|---:|---:|
| full | 3 | 3 |
| partial | 0 | 0 |
| zero | 76 | 76 |
| unscored | 0 | 0 |
| env_unrecoverable | 1 | 1 |
| binary_sr_all | 3 / 80 (0.0375) | 3 / 80 (0.0375) |
| partial_credit_rate_all | 0 / 80 (0) | 0 / 80 (0) |
| continuous_sr_all_missing_as_zero | 3 / 80 (0.0375) | 3 / 80 (0.0375) |
| continuous_sr_scored | 3 / 79 (0.038) | 3 / 79 (0.038) |
| false_done | 0 | 1 |
| budget_exhausted | 78 | 77 |
| Canonical repeat_rate | 826 / 2088 (0.3956) | 810 / 2150 (0.3767) |
| Canonical burst_truncated_rate | 82 / 1335 (0.0614) | 150 / 1407 (0.1066) |
| Canonical k3_recovery | 0 / 0 (—) | 49 / 452 (0.1084) |
| Canonical wait_false_interrupt_rate | 0 / 0 (—) | 0 / 0 (—) |
| Canonical scroll_false_interrupt_rate | 0 / 0 (—) | 0 / 0 (—) |
| Canonical emitted_controller_alerts | 0 | 460 |
| Canonical undelivered_controller_alerts | 0 | 8 |
| Canonical model_ms_steady | 0 / 0 (—) | 1920097.4125 / 2053 (935.2642) |
| All attempts real_executed_actions | 2094 | 2157 |
| All attempts vm_minutes | 361.7292 | 421.934 |
| All attempts model_ms_steady | 0 / 0 (—) | 1921685.7477 / 2056 (934.6721) |
| All attempts k3_recovery | 0 / 0 (—) | 49 / 453 (0.1082) |
| All attempts wait_false_interrupt_rate | 0 / 0 (—) | 0 / 0 (—) |
| All attempts scroll_false_interrupt_rate | 0 / 0 (—) | 0 / 0 (—) |
| wall_seconds | 12686.4306 | 61146.423 |
| 8110 calls | 1498 | 1547 |
| 8110 prompt_tokens | 7090789 | 7482551 |
| 8110 completion_tokens | 55898 | 65961 |
| 8110 interrupted | 0 | 0 |
| 8110 missing_terminal | 0 | 0 |
| 8110 tokens_unknown_requests | 0 | 0 |
| 8112 calls | 0 | 0 |
| 8112 prompt_tokens | 0 | 0 |
| 8112 completion_tokens | 0 | 0 |
| 8112 interrupted | 0 | 0 |
| 8112 missing_terminal | 0 | 0 |
| 8112 tokens_unknown_requests | 0 | 0 |
| Canonical emitted_by_source burst_guard | 18 | 17 |
| Canonical emitted_by_source consecutive_probe | 0 | 48 |
| Canonical emitted_by_source model | 0 | 299 |
| Canonical emitted_by_source model+rule | 0 | 69 |
| Canonical emitted_by_source rule | 0 | 44 |
| Canonical delivered_by_source burst_guard | 18 | 17 |
| Canonical delivered_by_source consecutive_probe | 0 | 46 |
| Canonical delivered_by_source model | 0 | 297 |
| Canonical delivered_by_source model+rule | 0 | 66 |
| Canonical delivered_by_source rule | 0 | 43 |
| Cost per verified full, executed_actions | 2094 / 3 (698) | 2157 / 3 (719) |
| Cost per verified full, http_calls | 1498 / 3 (499.3333) | 1547 / 3 (515.6667) |
| Cost per verified full, returned_completion_tokens | 55898 / 3 (18632.6667) | 65961 / 3 (21987) |
| Cost per verified full, returned_prompt_tokens | 7090789 / 3 (2363596.3333) | 7482551 / 3 (2494183.6667) |
| Cost per verified full, vm_minutes | 361.7292 / 3 (120.5764) | 421.934 / 3 (140.6447) |

## domain

| Stratum | n | Full A | Full B | Mean score A (missing=0) | Mean score B (missing=0) |
|---|---:|---:|---:|---:|---:|
| chrome | 4 | 0 | 0 | 0 | 0 |
| gimp | 8 | 0 | 1 | 0 | 0.125 |
| libreoffice_calc | 9 | 0 | 0 | 0 | 0 |
| libreoffice_impress | 9 | 0 | 0 | 0 | 0 |
| libreoffice_writer | 10 | 1 | 0 | 0.1 | 0 |
| multi_apps | 9 | 1 | 1 | 0.1111 | 0.1111 |
| os | 9 | 1 | 1 | 0.1111 | 0.1111 |
| thunderbird | 6 | 0 | 0 | 0 | 0 |
| vlc | 7 | 0 | 0 | 0 | 0 |
| vs_code | 9 | 0 | 0 | 0 | 0 |

## macro_category

| Stratum | n | Full A | Full B | Mean score A (missing=0) | Mean score B (missing=0) |
|---|---:|---:|---:|---:|---:|
| Daily | 17 | 0 | 0 | 0 | 0 |
| Multi-Apps | 9 | 1 | 1 | 0.1111 | 0.1111 |
| OS | 9 | 1 | 1 | 0.1111 | 0.1111 |
| Office | 28 | 1 | 0 | 0.0357 | 0 |
| Prof. | 17 | 0 | 1 | 0 | 0.0588 |

## seen

| Stratum | n | Full A | Full B | Mean score A (missing=0) | Mean score B (missing=0) |
|---|---:|---:|---:|---:|---:|
| Seen | 72 | 3 | 2 | 0.0417 | 0.0278 |
| Unseen | 8 | 0 | 1 | 0 | 0.125 |

## Counting rules

- Group A stops for terminal native image contract errors on at least two distinct first-attempt tasks in its first ten. A rejected frame followed by successful reobservation is not a terminal error.
- Independent final attempt per task. Full=1, partial in (0,1), zero=0, and missing outcomes are exclusive. Full/all and continuous/all (missing=0) are shown with observed-score conditional estimates.
- All attempts including retries. Known tokens from returned HTTP responses, unknown requests disclosed separately. VM-minutes sum verified container start-to-removal intervals. End-to-end activity wall clock spans first attempt start to final completion or VM removal.
- Adjacent actually executed primitives within one attempt; frozen native semantic equivalence, including two-pixel tolerance. Denominator includes the first action.
- Emissions use next_alert, not raw trigger flags. Delivery requires the same source_window_id in a subsequent student input and consumption journal. Repeated deliveries of one alert after a schema failure count once for k=3; each call counts for post-alert schema.
- From the first delivered decision, examine at most three actually executed actions, skipping failed and PROBE steps. The window must contain both a switch from the pre-alert pattern and observed progress; they may occur on different actions. An initial PROBE guard with no action history uses PROBE as the pre-alert pattern. Short follow-ups remain in the denominator.
- Only emitted controller interruption on the protected action counts. Supported wait uses a scoped public checkpoint. Valid scroll is the second or later same-direction consecutive real scroll with new content on both steps. No protected steps gives a null rate.
- Deterministic burst_guard feedback is distinct from model/rule/controller alerts, even when handed to the same student. Burst length truncation divides by executed student ACT decisions with a recorded burst.
- CPU model times are monotonic wall time inside score(). Steady-state omits the first successful scored call per fresh attempt worker. Overall CPU model and controller times retain startup. PROBEs are alert opportunities but never model scoring calls.

Group B continued after explicit authorization following first-ten detector scoring coverage of 257/274 (93.80%), below the 95% gate. The original canary remains failed.
