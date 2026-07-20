# Outlier Treatment & Feature Scaling — Techniques Compared (Auto MPG Dataset)

A practical walkthrough of **outlier detection and treatment** (IQR and 3-sigma methods, trimming vs capping) and **feature scaling** (Standardization, Normalization, Min-Max) on the classic Auto MPG dataset — **398 cars × 9 features** spanning model years 1970–82.

## Objective

Outliers and unscaled features quietly sabotage models: a single extreme value drags regression coefficients, and distance-based algorithms treat a 5,140-lb weight and a 46.6-mpg reading as if they were on the same scale. This project demonstrates how to *detect* outliers statistically (not just eyeball them), the trade-off between *removing* and *adjusting* them, and what each scaling transform actually does to the data.

## Dataset

| Property | Detail |
|---|---|
| Records | 398 cars × 9 columns (Auto MPG, model years 1970–82) |
| Key stats | mpg: mean 23.51, std 7.82, range 9.0–46.6 · weight: 1,613–5,140 lbs · displacement: 68–455 |
| Feature scales | Wildly mixed — weight in thousands, acceleration in tens, origin as 1–3 codes: exactly why scaling matters |

## Part 1 — Outlier Detection & Treatment

### IQR Method (distribution-free)
- Q1 = 17.5, Q3 = 29.0 → **IQR = 11.5**
- Fences at Q1 − 1.5×IQR and Q3 + 1.5×IQR → **[0.25, 46.25]**
- Result: **exactly 1 upper outlier** (a 1980 4-cylinder at 46.6 mpg) and **0 lower outliers**

### Two treatments, one trade-off
| | Trimming | Capping (Winsorizing) |
|---|---|---|
| Action | Drop the outlier row (398 → 397) | Replace with the fence value via `np.where` |
| Keeps sample size | No | **Yes** |
| When to prefer | Data errors, tiny outlier counts | Legitimate extreme values, small datasets |

### Gaussian / 3-Sigma Method (assumes normality)
- mpg: mean 23.51 ± 3 × 7.82 → limits **[0.07, 46.96]** — slightly wider than IQR, so the 46.6 car survives this test: **the two methods can disagree**, which is itself the lesson
- Applied to acceleration too: mean 15.57 ± 3 × 2.76 → **[7.30, 23.84]**, with two-sided capping via nested `np.where`

## Part 2 — Feature Scaling

| Transform | Result | Use when |
|---|---|---|
| **StandardScaler** | Mean ≈ 0, std = 1 (verified: post-scale means ~1e-17) | Linear models, PCA, anything assuming centred data |
| **Normalizer** | Each *row* scaled to unit norm | Text/TF-IDF vectors, direction-over-magnitude problems |
| **MinMaxScaler** | Bounded [0, 1] — or any custom range (demo: [−5, +5]) | Neural networks, bounded-input algorithms |

Non-numeric (`name`) and object-typed (`horsepower`) columns were dropped before scaling — scalers require clean numeric input.

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` (StandardScaler, Normalizer, MinMaxScaler) · `seaborn` / `matplotlib`

## Repository Structure

```
├── Outlier_Treatment_and_Scaling.ipynb   # Full techniques notebook
├── mpg.csv                               # Auto MPG dataset (398 cars)
└── README.md
```

## How to Run

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
jupyter notebook Outlier_Treatment_and_Scaling.ipynb
```

---

*Author: Kailas Wadje — MSc Data Science & AI, University of Liverpool*
