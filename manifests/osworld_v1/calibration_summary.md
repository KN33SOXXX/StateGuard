# Official S0 shadow calibration

Calibration manifest SHA-256 `afe685d5f2248ca1f565bb5936896e9b03e56de78302a0ed329b77cc638a23af`. Controller `post-action-policy-v3-active`. 15 of 15 tasks have a canonical scored attempt. Teacher HTTP calls across attempts: 0. Threshold decision: passed.

| Domain | Action windows | Scored | Unavailable fraction | CPU ms / scored action | No-effect AUROC | Cap clips | Early stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 354 | 1.000 | 0.000 | 7809.119 | 0.821 | 21 | 2 |
| chrome | 48 | 1.000 | 0.000 | 8684.956 | 1.000 | 0 | 0 |
| gimp | 0 | — | — | — | — | 0 | 0 |
| libreoffice_calc | 25 | 1.000 | 0.000 | 7629.274 | — | 6 | 0 |
| libreoffice_impress | 50 | 1.000 | 0.000 | 7032.974 | — | 3 | 2 |
| libreoffice_writer | 49 | 1.000 | 0.000 | 7589.977 | 0.504 | 2 | 0 |
| multi_apps | 50 | 1.000 | 0.000 | 8299.052 | 0.440 | 5 | 0 |
| os | 20 | 1.000 | 0.000 | 10880.726 | — | 0 | 0 |
| thunderbird | 41 | 1.000 | 0.000 | 6500.010 | 0.722 | 0 | 0 |
| vlc | 46 | 1.000 | 0.000 | 5750.134 | 0.937 | 3 | 0 |
| vs_code | 25 | 1.000 | 0.000 | 10787.483 | 0.733 | 2 | 0 |

| Threshold | Alerts (model / rule / both / PROBE) | Sustained stalls caught / total | Added verified model stalls | Evidence FPR | Sensitivity range | Scroll FP / exposure | Wait FP / exposure |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| rules only | 8 (0 / 8 / 0 / 0) | 5 / 18 | 0 | 0.000 | 0.000–0.000 | 0 / 0 | 0 / 6 |
| 0.56 | 78 (71 / 0 / 7 / 0) | 13 / 18 | 8 | 0.188 | 0.129–0.276 | 0 / 0 | 0 / 6 |
| 0.57 | 77 (70 / 0 / 7 / 0) | 13 / 18 | 8 | 0.182 | 0.124–0.270 | 0 / 0 | 0 / 6 |
| 0.58 | 73 (67 / 0 / 6 / 0) | 11 / 18 | 7 | 0.170 | 0.115–0.251 | 0 / 0 | 0 / 6 |
| 0.59 | 72 (66 / 0 / 6 / 0) | 11 / 18 | 7 | 0.164 | 0.111–0.246 | 0 / 0 | 0 / 6 |
| 0.6 | 70 (64 / 0 / 6 / 0) | 11 / 18 | 7 | 0.158 | 0.107–0.236 | 0 / 0 | 0 / 6 |
| 0.61 | 68 (63 / 0 / 5 / 0) | 12 / 18 | 7 | 0.152 | 0.102–0.231 | 0 / 0 | 0 / 6 |
| 0.62 | 59 (53 / 0 / 6 / 0) | 12 / 18 | 7 | 0.103 | 0.069–0.173 | 0 / 0 | 0 / 6 |
| 0.63 | 52 (46 / 0 / 6 / 0) | 12 / 18 | 7 | 0.079 | 0.052–0.141 | 0 / 0 | 1 / 6 |
| 0.64 | 48 (42 / 1 / 5 / 0) | 12 / 18 | 7 | 0.067 | 0.044–0.130 | 0 / 0 | 0 / 6 |
| 0.65 | 40 (34 / 1 / 5 / 0) | 11 / 18 | 6 | 0.030 | 0.020–0.086 | 0 / 0 | 0 / 6 |
| 0.66 | 39 (32 / 2 / 5 / 0) | 10 / 18 | 5 | 0.024 | 0.016–0.085 | 0 / 0 | 0 / 6 |
| 0.67 | 37 (30 / 5 / 2 / 0) | 10 / 18 | 5 | 0.018 | 0.012–0.074 | 0 / 0 | 0 / 6 |
| 0.68 | 34 (26 / 6 / 2 / 0) | 9 / 18 | 4 | 0.012 | 0.008–0.063 | 0 / 0 | 0 / 6 |
| 0.69 | 30 (22 / 6 / 2 / 0) | 9 / 18 | 4 | 0.006 | 0.004–0.052 | 0 / 0 | 0 / 6 |
| 0.7 | 25 (18 / 6 / 1 / 0) | 10 / 18 | 5 | 0.006 | 0.004–0.035 | 0 / 0 | 0 / 6 |
| 0.71 | 19 (12 / 6 / 1 / 0) | 7 / 18 | 2 | 0.006 | 0.004–0.024 | 0 / 0 | 0 / 6 |
| 0.72 | 13 (5 / 6 / 2 / 0) | 5 / 18 | 0 | 0.000 | 0.000–0.018 | 0 / 0 | 0 / 6 |
| 0.73 | 9 (1 / 7 / 1 / 0) | 5 / 18 | 0 | 0.000 | 0.000–0.000 | 0 / 0 | 0 / 6 |
| 0.74 | 9 (1 / 7 / 1 / 0) | 5 / 18 | 0 | 0.000 | 0.000–0.000 | 0 / 0 | 0 / 6 |
| 0.75 | 9 (1 / 7 / 1 / 0) | 5 / 18 | 0 | 0.000 | 0.000–0.000 | 0 / 0 | 0 / 6 |

Selected threshold **0.65**. Selection applied the prespecified eligibility criteria and ranking.

FPR uses verified negative windows. Sensitivity lets unverified windows take either label. A dash denotes an empty denominator. Protected exposures count observed evidence-supported navigation and waits. The replay uses fixed shadow trajectories and measures window alerts, not task completion under intervention.

## Evidence and interpretation

All 15 calibration episodes received a native OSWorld score of 0 at budget stop. The detector scored all 354 post-action windows. Six additional PROBE windows enter the alert replay. S0 used 219 student inference calls and zero teacher calls.

A single AI-assisted reviewer assessed all 273 automatically indeterminate windows from task instructions and logged before/after GUI evidence, blinded to probabilities, alerts and thresholds. The review resolved 29 as no effect and 148 as local effects or supported waits. It retained 96 as indeterminate. The automatic-only and reviewed sweeps independently selected 0.65.

At 0.65 the verified-window false-positive rate was 5/165 (3.03%). Ten alerts occurred on indeterminate windows. Treating their labels as arbitrary gives a sensitivity range of 1.99% to 8.57%. Supported waits had zero alerts in six exposures. No supported scroll occurred in these episodes, so the scroll-specific rate is unmeasured. Separate synthetic conformance checks exercised native scroll and wait protection with a forced score of 1.0. Both suppressed the alert. These checks are excluded from the replay table.

The candidate sweep and the data needed to read these rates by application are in the [machine-readable verification](calibration_verification.json).
