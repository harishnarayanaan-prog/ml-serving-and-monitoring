# Pre-Registered Drift-Detection & Rollout Evaluation Protocol

> **Disclosure:** All results in this evaluation use **synthetic data and synthetic drift written by the author; shows the behaviour of the detectors, not real-world drift.**

## 1. Pre-Registered Manifests (Recorded Before Final Run)

- **DEV Manifest:** 220 streams (9 drift types × 4 magnitudes [0.5, 1.0, 2.0, 3.0] × 5 seeds + 40 no-drift controls), seeds `1000..1179` and `5000..5039`.
  - SHA-256: `73503ed7dbe1ff386717efcd183744313f0f21f5737ef9273a8eb49b5c380efd`
- **Locked TEST Manifest:** 412 streams from a separate generator module (`modelserve.eval_data_test`) with independent seeds `100000..100351` and `200000..200059`, including two drift types not present in DEV (`bimodal_shift` and `seasonal_wave`).
  - SHA-256: `9a3e2fec5d5126f7fe5e49adfa950b1a21c19d7d164b962e9a769427146c5f3f`

## 2. Fixed DEV Tuning Grid & Selection Rule

- Candidate grid for `(window_size, psi_threshold, alpha)`:
  1. `(50, 0.20, 0.05)`
  2. `(100, 0.20, 0.05)`
  3. `(100, 0.25, 0.01)`
  4. `(150, 0.20, 0.05)`
- Selection rule: among grid points with combined no-drift false-alarm rate $\le 50$ per 1,000 windows on DEV, choose the point maximizing total combined detection rate across DEV drift streams.
- Freeze the selected `(window_size, psi_threshold, alpha)` and evaluate locked TEST **once**.

## 3. Detectors Compared

1. **PSI only:** alerts if any numeric feature has $\text{PSI} \ge \text{psi\_threshold}$.
2. **KS / Chi-Square + BH:** two-sample KS on numeric features and Pearson chi-square on categorical features, controlled across all 8 features using Benjamini-Hochberg at level $\alpha$.
3. **Combined:** alerts if PSI breaches, BH rejects, or any numeric feature missing rate $\ge 0.15$.

## 4. Canary & Rollback Simulation

- Simulate 100 candidate deployments (50 good with 1% transient error rate and ~8 ms latency; 50 bad: 25 with 25% error rate, 25 with ~65 ms latency).
- Auto-rollback thresholds: `max_error_rate = 0.05`, `max_p95_latency_ms = 40.0`, `min_samples = 20`.
- Report correct decision rate, wrongly blocked good candidates, and wrongly accepted bad candidates with Wilson 95% confidence intervals.

## 5. Results

> **Disclosure:** All results below use **synthetic data and synthetic drift written by the author; shows the behaviour of the detectors, not real-world drift.**

### DEV Grid Selection
| `window_size` | `psi_threshold` | `alpha` | PSI-only FA / 1k | BH-only FA / 1k | Combined FA / 1k |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.20 | 0.05 | 986.4 | 65.9 | 986.4 |
| 100 | 0.20 | 0.05 | 377.8 | 52.8 | 394.4 |
| 100 | 0.25 | 0.01 | 113.9 | 8.3 | 116.7 |
| 150 | 0.20 | 0.05 | 28.6 | 71.4 | 92.9 |

Selected operating point: `window_size = 100`, `psi_threshold = 0.20`, `alpha = 0.05`.

### Locked TEST Results (412 streams, evaluated once)
- **No-drift false-alarm rate (540 windows):**
  - `psi_only`: **359.3** per 1,000 windows
  - `bh_only`: **68.5** per 1,000 windows
  - `combined`: **377.8** per 1,000 windows
- **Drift without accuracy drop (< 0.03 accuracy loss):** **261 / 352** (**74.15%**, Wilson 95% CI `[0.6933, 0.7844]`). This confirms that input drift alerts are not performance alerts.
- **Key detector behaviour on locked TEST:**
  - `psi_only` at `0.20` with `window_size=100` over-fires on normal sampling variance across 6 numeric features (359.3/1k FA), inflating apparent detection on `concept_drift` (75%–100%).
  - `bh_only` (KS/chi-square + BH) controls false alarms much better (68.5/1k FA) and achieves 100% detection (`[0.6756, 1.0000]`) on `abrupt`, `covariate_mean`, `covariate_variance`, `gradual`, `categorical_freq`, and `unit_change` across all magnitudes 0.5–3.0, plus 100% on `bimodal_shift` at mag >= 1.0 (12.5% `[0.0224, 0.4709]` at mag 0.5) and `seasonal_wave` at mag >= 2.0 (37.5% at mag 0.5–1.0).
  - `bh_only` has low power on `missing_spike` (12.5%–50.0% because KS ignores NaNs, whereas `combined` detects 100% via the missing-rate rule) and on `concept_drift` (25.0%–62.5% because $P(X)$ is unchanged).

### Canary & Rollback Simulation (100 candidates: 50 good, 50 bad)
- **Correct decisions:** **100 / 100** (**100.0%**, Wilson 95% CI `[0.9630, 1.0000]`)
- **Wrongly blocked good candidates:** **0 / 50** (**0.0%**, Wilson 95% CI `[0.0000, 0.0713]`)
- **Wrongly accepted bad candidates:** **0 / 50** (**0.0%**, Wilson 95% CI `[0.0000, 0.0713]`)

