# 📏 Outlier Treatment & Feature Scaling — A Comparative Techniques Study

A practical comparison of how to **detect and treat outliers** and how to **scale features** — demonstrating why these two preprocessing steps interact, and how the wrong combination quietly sabotages distance-based and gradient-based models.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-Scalers-F7931E?logo=scikitlearn&logoColor=white)
![Statistics](https://img.shields.io/badge/Methods-IQR%20%7C%20Z--Score-purple)
![Focus](https://img.shields.io/badge/Focus-Data%20Quality-brightgreen)

---

## 📌 Why This Matters

Two silent model-killers live in raw numeric data:

1. **Outliers** — a handful of extreme values can drag means, inflate variance, and dominate loss functions
2. **Unscaled features** — when "salary" ranges to 100,000 and "age" to 100, distance-based models effectively ignore age

Worse, the two interact: **outliers corrupt the very statistics that standard scalers rely on**. This project demonstrates both problems and their fixes side by side.

---

## 🔬 Part 1 — Outlier Detection & Treatment

### Detection methods compared

| Method | How it flags outliers | Character |
|---|---|---|
| **IQR method** | Outside Q1 − 1.5×IQR or Q3 + 1.5×IQR | Robust, non-parametric |
| **Z-Score** | \|z\| > 3 standard deviations | Assumes ~normal distribution |
| **Visual** | Boxplots, scatter plots, histograms | Human-in-the-loop sanity check |

### Treatment strategies compared

- **Removal (trimming)** — delete flagged rows; clean but loses data
- **Capping (winsorisation)** — clip values to the IQR fences; keeps rows, tames extremes
- **Transformation** — log/sqrt transforms to compress heavy tails
- **Keep them** — sometimes outliers ARE the signal (fraud, rare events)

Each strategy is applied to the same columns, with before/after boxplots and summary statistics.

---

## 🔬 Part 2 — Feature Scaling

### Scalers compared

| Scaler | Formula | Output range | Outlier-sensitive? |
|---|---|---|---|
| **StandardScaler** | (x − μ) / σ | Unbounded, mean 0 | ✅ Yes — μ and σ are outlier-driven |
| **MinMaxScaler** | (x − min) / (max − min) | [0, 1] | ✅ Extremely — one outlier squashes everything |
| **RobustScaler** | (x − median) / IQR | Unbounded | ❌ Resistant — uses robust statistics |

### The interaction demonstrated
The notebook scales the **same feature with and without outliers present**, showing how a single extreme value crushes MinMax-scaled data into a narrow band — and how RobustScaler shrugs it off.

---

## 💡 Key Takeaways

- **Order matters:** treat (or account for) outliers before choosing a scaler, or pick a scaler robust to them
- **IQR + capping** is a strong default combination for skewed business data
- **MinMaxScaler is fragile** — one bad data point can compress all remaining variation
- **Not every extreme value is an error** — domain judgement decides whether outliers are noise or the most important rows in the dataset
- Scaling is mandatory for KNN, K-Means, SVM, PCA, and neural networks; tree-based models don't care

---

## 🧰 Tech Stack

- **Python 3**
- **Pandas / NumPy** — data manipulation, IQR/Z-score computation
- **scikit-learn** — `StandardScaler`, `MinMaxScaler`, `RobustScaler`
- **Matplotlib / Seaborn** — boxplots, distribution before/after visuals
- **SciPy** — z-score utilities
- **Jupyter Notebook**

---

## 📂 Repository Structure

```
├── notebook.ipynb        # Outlier + scaling comparative study
├── README.md             # This documentation
└── data/                 # Dataset (or loading instructions)
```

---

## 🗺️ Quick Decision Guide

| Situation | Suggested combo |
|---|---|
| Skewed business data (income, prices) | IQR detection + capping + RobustScaler |
| Roughly normal data, few outliers | Z-score detection + StandardScaler |
| Bounded inputs needed (neural nets) | Treat outliers first, then MinMaxScaler |
| Outliers ARE the target (fraud) | Keep them — flag, don't delete |

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/Kailaswadje/Outlier-Treatment-and-Feature-Scaling-A-Comparative-Techniques-Study.git
cd Outlier-Treatment-and-Feature-Scaling-A-Comparative-Techniques-Study

# Install dependencies
pip install pandas numpy scipy scikit-learn matplotlib seaborn jupyter

# Launch
jupyter notebook
```

---

## 🔮 Possible Extensions

- [ ] Add Isolation Forest and LOF for multivariate outlier detection
- [ ] Benchmark KNN classifier accuracy under each scaler choice
- [ ] Add PowerTransformer / QuantileTransformer to the comparison
- [ ] Automate an outlier report generator for any numeric dataframe

---

## 👤 Author

**Kailas Wadje**
MSc Data Science & AI, University of Liverpool

- GitHub: [@Kailaswadje](https://github.com/Kailaswadje)
- LinkedIn: [linkedin.com/in/kwadaje](https://www.linkedin.com/in/kwadaje/)

---

⭐ If this saved your model from an outlier ambush, give it a star!
