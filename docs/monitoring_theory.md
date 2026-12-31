# Monitoring Theory: Formulas, Assumptions, and Limits

## 1. Population Stability Index (PSI)

For a feature partitioned into $B$ bins defined by **reference quantiles** (so each reference bin has expected proportion $e_i \approx 1/B$), let $a_i$ be the observed proportion in the live window:

$$\text{PSI} = \sum_{i=1}^{B} (a_i - e_i) \ln\left(\frac{a_i}{e_i}\right)$$

- **Empty bins:** When $a_i = 0$ or $e_i = 0$, $\ln(a_i/e_i)$ is undefined. `modelserve` applies small-constant smoothing ($\epsilon = 10^{-6}$) to zero-count bins and renormalizes proportions to sum to 1.0.
- **Cut-offs are conventions, not laws:** The commonly cited thresholds $\text{PSI} < 0.1$ (no significant shift), $0.1 \le \text{PSI} < 0.25$ (moderate shift), and $\text{PSI} \ge 0.25$ (major shift) are rules of thumb, not statistical theorems. Sensitivity depends heavily on bin count $B$ and sample size $N$.

## 2. Two-Sample Distributional Tests & Multiple Testing

- **Numeric features (Two-Sample Kolmogorov-Smirnov):** Measures $D_{n,m} = \sup_x |F_{1,n}(x) - F_{2,m}(x)|$. Non-parametric and sensitive to location, scale, and shape shifts (including bimodal splits where the mean is unchanged), but assumes continuous i.i.d. observations.
- **Categorical features (Pearson Chi-Square):** Compares observed category counts in the live window against reference proportions scaled to the window size.
- **Multiple-testing control:** Testing $m = 8$ features simultaneously at $\alpha = 0.05$ inflates the family-wise false-alarm probability to $1 - (1 - 0.05)^8 \approx 33.7\%$ under the global null.
  - **Bonferroni:** Rejects $H_i$ if $p_i \le \alpha / m$ (controls FWER, conservative).
  - **Benjamini-Hochberg (BH):** Sorts $p_{(1)} \le \dots \le p_{(m)}$ and rejects up to the largest $k$ with $p_{(k)} \le \frac{k}{m}\alpha$ (controls False Discovery Rate, higher power).
- **Window size vs. power:** Larger windows increase statistical power to detect subtle shifts and reduce false-alarm variance, at the cost of higher detection delay (time to fill the window).

## 3. Why Drift Detection Is Not Performance Monitoring

- **Drift without accuracy loss:** A covariate shift in a low-weight feature or along a direction parallel to the decision boundary can trigger PSI/KS alerts while model accuracy remains unchanged.
- **Accuracy loss without feature drift:** **Concept drift** ($P(Y \mid X)$ changes while $P(X)$ stays constant) and **label shift** ($P(Y)$ changes) can degrade model accuracy or calibration without triggering input-feature drift detectors.

## 4. Delayed Labels

Ground-truth labels arrive after predictions are served. `modelserve` assigns a unique `prediction_id` to every served prediction and stores `(pred, prob, timestamp)` in a bounded lookup table. `POST /api/feedback` joins arriving ground-truth labels by `prediction_id` so performance metrics (accuracy, precision, recall, F1) are computed strictly on labeled predictions.
