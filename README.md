# Business A/B Testing & Experimentation Studio

An interactive **Experimentation & Causal Inference Studio** built with `scipy.stats`, `numpy`, `pandas`, `plotly`, and `streamlit` to evaluate product/pricing experiments with statistical rigor and automated **Simpson's Paradox** detection.

---

## Business Problem Statement
Product and growth teams frequently ship winning-looking experiments based on aggregate conversion lifts—only to discover later that a traffic-mix imbalance (e.g., more Desktop users in `Variant_B`) masked a severe regression on Mobile. This studio automates hypothesis testing, power analysis, and segment-level reversal checks before rollout.

## Key KPIs Solved
- **Conversion Rate Lift (%)** & **Absolute Lift (pp)**
- **Net Profit per Visitor Lift ($ and %)**
- **Exact p-value, 95% Confidence Interval & Achieved Statistical Power**
- **Device / Segment Reversal Flag (`Simpson's Paradox`)**
- **Automated Executive Verdict (`SHIP` / `HOLD` / `KILL`)**

---

## Statistical Formulas Used (`stats_engine.py`)

### 1. Conversion Rate — Two-Proportion Z-Test
$$Z = \frac{\hat{p}_B - \hat{p}_A}{\sqrt{\hat{p}_{\text{pool}}(1 - \hat{p}_{\text{pool}})\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}}, \quad \hat{p}_{\text{pool}} = \frac{x_A + x_B}{n_A + n_B}$$
- Unpooled 95% Confidence Interval: $(\hat{p}_B - \hat{p}_A) \pm z_{1-\alpha/2}\sqrt{\frac{\hat{p}_A(1-\hat{p}_A)}{n_A} + \frac{\hat{p}_B(1-\hat{p}_B)}{n_B}}$

### 2. Net Profit per Visitor — Welch's T-Test
$$t = \frac{\bar{X}_B - \bar{X}_A}{\sqrt{\frac{s_A^2}{n_A} + \frac{s_B^2}{n_B}}}$$
- Uses Welch–Satterthwaite degrees of freedom (`scipy.stats.ttest_ind(..., equal_var=False)`) and exact $t$-distribution confidence intervals.

### 3. Simpson's Paradox & Rollout Decision Logic
- **`KILL`**: Statistically significant negative lift ($p < \alpha$) on Conversion Rate or Net Profit/Visitor.
- **`HOLD`**: Segment reversal detected (e.g., `Variant_B` wins overall but loses on `Mobile`) or underpowered/non-significant results.
- **`SHIP`**: Statistically significant positive lift with achieved power $\ge 80\%$ and consistent direction across all device segments.

---

## Project Structure
- `app.py` — Dark-themed Streamlit Experimentation Studio with Plotly sampling distributions, 95% CI forest plot, and segment breakdown
- `stats_engine.py` — 10,000-visitor synthetic experiment generator + `scipy.stats` hypothesis & power engine
- `ab_experiment_data.csv` — Default 10,000-visitor e-commerce experiment dataset

## Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py --server.port 8510
```
