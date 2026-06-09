# Titanic Survival Prediction — Capstone

> ML / DL / NLP Applications · Tuwaiq Academy · Class **1/1** · by **Khaled Waleed Althobaiti**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![F1](https://img.shields.io/badge/Best%20F1-0.803-2C7BB6)](report.md)
[![ROC-AUC](https://img.shields.io/badge/Best%20ROC--AUC-0.881-D7191C)](report.md)

End-to-end machine-learning pipeline on the classic Titanic dataset: data cleaning,
feature engineering, four classical models, a soft-vote ensemble, and a small Keras
neural network — all cross-validated, lightly tuned, and compared with full diagnostics
(ROC, Precision-Recall, calibration, permutation importance, learning curve).

![Model leaderboard](images/hero_leaderboard.png)

---

## TL;DR — Headline result

| Rank | Model | F1 | ROC-AUC | Notes |
|---|---|---|---|---|
| 🥇 | **Logistic Regression** | **0.803** | **0.881** | Best F1 *and* best AUC — best-calibrated too |
| 🥈 | Voting (soft) | 0.794 | 0.869 | LR + RF + KNN + GB averaged |
| 🥉 | Random Forest (tuned) | 0.774 | 0.834 | `max_depth=12` from GridSearchCV |
| 4 | **Neural Net @ t=0.32** | 0.769 | 0.857 | **Recall champion (0.870)** — threshold tuned on validation |
| 5 | Gradient Boosting | 0.765 | 0.830 | `HistGradientBoostingClassifier` |
| 6 | Neural Net (default t=0.5) | 0.758 | 0.857 | |
| 7 | KNN (k=5) | 0.746 | 0.861 | |
| — | Dummy baseline | 0.000 | — | "predict everyone died" floor |

Full discussion in [**`report.md`**](report.md).

---

## What the data looks like

Three quick exploratory views — Sex, Class, and Age tell most of the story:

![Exploratory plots](images/exploratory_plots.png)

> Women survived ~74% of the time vs ~19% for men. First-class passengers survived ~63% vs ~24% for third class. The "children first" bump is visible in the orange Age curve near 0–10.

---

## Step 1 — Classical models

Trained four classical models (LogReg, RF, KNN, Gradient Boosting), all wrapped in
`Pipeline(StandardScaler → clf)` so the scaler is re-fit on every CV fold — no leakage.

### Confusion matrices (default baseline run)

![Confusion matrices](images/confusion_matrices.png)

### ROC & Precision-Recall curves (tuned + ensemble)

![ROC and PR curves](images/roc_pr_curves.png)

> Logistic Regression leads on both ROC-AUC (0.881) and Average Precision (0.845).
> The PR curve is the more honest view under our 38/62 class imbalance.

### Calibration — is the predicted probability *meaningful*?

![Calibration](images/calibration_curve.png)

> Logistic Regression sits on the diagonal (well-calibrated). Tree-based models are
> over-confident at the extremes — common behaviour for Random Forest and KNN.

### Permutation importance — what features actually matter?

![Permutation importance](images/permutation_importance.png)

> `Title_Mr`, `Sex`, `Fare`, `Age`, and `Pclass` carry the signal. Permutation
> importance is **model-agnostic** and avoids the high-cardinality bias of tree
> impurity importance.

### Learning curve — would more data help?

![Learning curve](images/learning_curve.png)

> Train and validation F1 have converged. **More rows of the same kind won't help** —
> the next gain has to come from richer features or a different problem framing.

---

## Step 2 — Neural Network

A deliberately small Keras feed-forward net (1,025 parameters) — Titanic has only
~890 rows and ~14 features after encoding, so anything larger would just memorise.

```
Input(14)
  → Dense(32, relu) → Dropout(0.3)
  → Dense(16, relu) → Dropout(0.2)
  → Dense(1, sigmoid)
```

Training stopped automatically after **16 epochs** (`EarlyStopping(patience=10)`).

![NN training curves](images/nn_training_curves.png)

> Loss and accuracy curves stay close — Dropout + EarlyStopping kept training
> and validation aligned.

### Threshold tuning (1.1 pp F1 for free)

Default `0.5` is just a convention. I swept thresholds on a **validation slice
carved out of the training set** (never the test set):

| Threshold | F1 | Precision | Recall |
|---|---|---|---|
| 0.50 (default) | 0.758 | 0.794 | 0.725 |
| **0.32 (val-optimal)** | **0.769** | 0.690 | **0.870** |

→ +1.1 pp F1, +14.5 pp recall, at the cost of precision. If missing a survivor is
the costly error in your application, this is the model to ship.

---

## Step 3 — Winning model deep-dive

### Confusion matrix on the test set

![Winner confusion matrix](images/winner_confusion_matrix.png)

> 100 deaths and 53 survivors correctly identified out of 179. The model is
> slightly cautious — it would rather miss a survivor (16 false negatives) than
> raise a false alarm (10 false positives).

### What is the model *actually* using?

![Logistic Regression coefficients](images/logreg_coefficients.png)

> All `Title_*` dummies are *relative to `Title_Master`* (dropped during one-hot
> encoding). Master mostly tagged child boys — so the model has reconstructed
> "women and children first": `Sex` (female=1) is the only large positive, and
> anything other than a child-boy gets a negative shift.

### Would Jack and Rose have survived?

The model is finally **usable**, not just a number on a leaderboard:

| Passenger | Pclass | Sex | Age | P(survived) | Predicted |
|---|---|---|---|---|---|
| Dawson, Mr. Jack | 3 | male | 20 | **0.091** | Died |
| DeWitt Bukater, Miss. Rose | 1 | female | 17 | **0.950** | Survived |
| Hockley, Mr. Caledon | 1 | male | 30 | 0.437 | Died |
| Andrews, Master. Tommy | 2 | male | 4 | 0.758 | Survived |
| Smith, Mrs. Margaret | 2 | female | 45 | 0.799 | Survived |

> Even Cal Hockley's wealth (1st class, fare £100) can't fully overcome
> `Title_Mr` + `Sex=male`. The young 2nd-class boy survives because the model
> has learned `Title=Master` is a strong positive signal.

---

## Repo layout

```
capstone_KhaledAlthobaiti/
├── notebook.ipynb           # Full pipeline, runs top-to-bottom (57 cells)
├── report.md                # 6-section written report
├── requirements.txt         # Pinned Python deps
├── SUBMISSION_CHECKLIST.md  # Rubric → evidence trace
├── build_notebook_v3.py     # Regenerates notebook.ipynb from source
├── extract_images.py        # Pulls plots out of notebook into images/
├── make_hero_image.py       # Renders the leaderboard banner
├── data/
│   └── titanic.csv          # Raw dataset (891 rows)
├── images/                  # 9 PNGs embedded in this README
└── README.md                # You are here
```

---

## Reproducing the results

```bash
# 1. Clone
git clone https://github.com/khaled2017w/capstone-ml.git
cd capstone-ml

# 2. Install deps in a fresh venv
python -m venv .venv
# Windows: .venv\Scripts\activate     |     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3a. Open and re-run interactively
python -m jupyter notebook notebook.ipynb

# 3b. ...or re-run headless
python -m jupyter nbconvert --to notebook --execute notebook.ipynb \
    --output notebook.ipynb --ExecutePreprocessor.timeout=600
```

All random seeds (`numpy`, `random`, `tensorflow`) are pinned to **42**, so every
number in [`report.md`](report.md) and on this page is reproducible bit-for-bit
(within Keras's documented floating-point variance on CPU).

---

## Key takeaways

- **More complex ≠ better.** A 1,025-parameter neural net landed behind a plain
  Logistic Regression on a clean 891-row tabular dataset. Capacity must match the data.
- **Feature engineering > model choice.** Extracting `Title` from `Name` and building
  `FamilySize` / `IsAlone` moved F1 more than any model swap.
- **F1 > accuracy under imbalance.** A "predict everyone died" baseline already scores
  61.5% accuracy. F1 + ROC-AUC + PR-AUC together give the honest picture.
- **Pipelines stop data leakage automatically.** Wrapping `StandardScaler` inside the
  `Pipeline` means the scaler is re-fit on each CV training fold, never on validation.
- **Threshold tuning is almost free.** Sweeping thresholds on a *validation* slice
  (not the test set) bought the NN 1.1 pp of F1 and turned it into the recall champion.

---

## License

[MIT](LICENSE) — Copyright © 2026 Khaled Waleed Althobaiti.
