# Capstone Project Report — Titanic Survival Prediction

**Student:** Khaled Waleed Althobaiti
**Class:** 1/1
**Course:** Machine Learning, Deep Learning & NLP Applications
**Bootcamp:** Tuwaiq Academy

---

## 1. Introduction

I chose the **Titanic dataset** because it is small enough to iterate on
quickly but rich enough to show every step of a real machine-learning
pipeline: data cleaning, feature engineering, training and tuning several
classical models, comparing them with a small neural network, and finally
ensembling. The task is binary classification — given a passenger's details,
predict whether they survived the disaster (1) or not (0).

I picked Titanic over the IMDb and Fake News datasets because tabular data
is easier to explain in plain language, and because I wanted my conclusions
about *when neural networks help* to be clear rather than buried under text
pre-processing.

## 2. Dataset Description

The dataset has **891 rows and 12 columns**. Each row is one passenger.

| Column | Meaning |
|---|---|
| `Survived` | Target. 1 = survived, 0 = did not. |
| `Pclass` | Ticket class (1st / 2nd / 3rd). |
| `Sex` | "male" or "female". |
| `Age` | Age in years (177 missing). |
| `SibSp`, `Parch` | Family members aboard. |
| `Fare` | Ticket price. |
| `Embarked` | Port of departure (S / C / Q). |
| `Name`, `Ticket`, `Cabin`, `PassengerId` | Dropped or used for feature engineering. |

**Class balance.** **38.4% survived** vs **61.6% died** — slightly imbalanced.
Because of this I report not just accuracy but precision, recall, F1 and
ROC-AUC, and I treat **F1 as the primary single-number metric**.

**Cleaning summary.**
- Dropped `PassengerId`, `Ticket`, `Cabin` (no predictive value or 77% missing).
- Extracted `Title` from `Name` (Mr / Miss / Mrs / Master / Rare) before dropping `Name`.
- Built `FamilySize = SibSp + Parch + 1` and `IsAlone = (FamilySize == 1)`.
- Filled missing `Age` and `Fare` with the median, `Embarked` with the mode.
- Encoded `Sex` as 0/1, one-hot encoded `Embarked` and `Title` (`drop_first=True`).
- Scaled all features with `StandardScaler` **fit only on the training set** — `transform` on the test set — to avoid data leakage.

Final feature matrix: **15 columns** after encoding (1 target + 14 features).

## 3. Models Used

In **Step 1** I trained four classic models on an 80/20 stratified
train/test split, all with `random_state=42`:

| Model | Why I picked it |
|---|---|
| **Logistic Regression** | Linear baseline. Fast, well-calibrated, hard to beat on cleanly-engineered tabular data. |
| **Random Forest** | Handles non-linear interactions (e.g. *female × class*) with zero manual work. |
| **KNN (k=5)** | Different family of model — useful sanity check on whether nearest-neighbour reasoning matches the data geometry. |
| **Gradient Boosting** (`HistGradientBoostingClassifier`) | Modern boosted-tree workhorse. Usually wins on tabular data of this size. |

I also fit a **`DummyClassifier(strategy='most_frequent')`** as a floor
("predict everyone died") — every real model has to clear this floor by
a large margin.

### Tuning and ensembling
- 5-fold **stratified cross-validation** so the F1 ranking is not at the mercy of one random split.
- `GridSearchCV` over `KNN.n_neighbors` and `RandomForest.max_depth`, wrapped in a `Pipeline` so the scaler is re-fit on each CV fold (no leakage). Best: `k=5`, `max_depth=12`.
- A **soft-vote `VotingClassifier`** averaging the four tuned models' probabilities.

## 4. Neural Network

For **Step 2** I built a small feed-forward Keras network — intentionally
small because Titanic has only ~890 rows:

```
Input(14)
  -> Dense(32, relu) -> Dropout(0.3)
  -> Dense(16, relu) -> Dropout(0.2)
  -> Dense(1, sigmoid)
```

Total trainable parameters: **1,025**.

I trained for up to 80 epochs with batch size 16 and
`validation_split=0.2`, with **`EarlyStopping(patience=10,
restore_best_weights=True)`** on validation loss — the run stopped after
**16 epochs**, the moment validation loss stopped improving. The loss
and accuracy curves confirm Dropout + EarlyStopping kept training and
validation lines close.

### Threshold tuning
The default `0.5` cut-off is a convention, not a law. I carved a fresh
20% validation slice **out of the training set** (never the test set),
refit the same network on the remaining train data, swept thresholds
in `[0.1, 0.9]`, and picked the threshold with the highest validation F1
— **0.32** — then re-scored on the held-out test set.

### Improvement experiment — heavier Dropout
The brief asks for one ablation. I rebuilt the same network with
**Dropout = 0.5 in both hidden layers** and compared F1.

## 5. Results & Comparison

All numbers below are on the held-out test set (179 rows), sorted by F1.

| # | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| 1 | **Logistic Regression** | 0.855 | 0.841 | 0.768 | **0.803** | **0.881** |
| 2 | Voting (soft) | 0.849 | 0.839 | 0.754 | 0.794 | 0.869 |
| 3 | Random Forest (tuned, depth=12) | 0.827 | 0.779 | 0.768 | 0.774 | 0.834 |
| 4 | Neural Network @t=0.32 | 0.799 | 0.690 | 0.870 | 0.769 | 0.857 |
| 5 | Gradient Boosting | 0.821 | 0.776 | 0.754 | 0.765 | 0.830 |
| 6 | Neural Network (default t=0.5) | 0.821 | 0.794 | 0.725 | 0.758 | 0.857 |
| 7 | KNN (k=5) | 0.810 | 0.769 | 0.725 | 0.746 | 0.861 |
| — | Baseline (Dummy) | 0.615 | 0.000 | 0.000 | 0.000 | — |

### Cross-validated F1 (5-fold)
| Model | F1 mean | F1 std |
|---|---|---|
| Gradient Boosting | 0.775 | 0.033 |
| Logistic Regression | 0.771 | 0.017 |
| KNN (k=5) | 0.764 | 0.029 |
| Random Forest | 0.759 | 0.018 |

Logistic Regression and Gradient Boosting tie on the CV mean; Logistic
Regression has noticeably **lower variance** (`std=0.017`) — i.e. it's
more reliable across folds. That matches my test-set result, where
Logistic Regression took #1.

### What jumps out

- **Logistic Regression won.** F1 = 0.803, ROC-AUC = 0.881 — the best on
  both metrics. On a small, well-engineered tabular dataset this is the
  expected outcome: the signal in Titanic is largely linear once
  `Sex`, `Pclass`, `Title`, `Fare`, and `Age` are encoded properly.
- **The neural network is competitive only after threshold tuning.** At
  the default 0.5 it lands sixth (F1 0.758); at the validation-optimal
  threshold 0.32 it climbs to fourth (F1 0.769), trading precision for
  much higher recall (0.725 → 0.870). If the business cost of missing a
  survivor were high, this would be the model to ship.
- **Soft-vote ensemble is a small win.** F1 0.794 — second place, ahead
  of any single tree-based model, with very stable predictions.
- **Heavier Dropout did not help.** Original NN F1 = 0.758, Dropout-0.5
  NN F1 = 0.766 — within noise on a 179-row test set. Dropout is already
  doing its job at 0.3 / 0.2; pushing it higher mostly makes the model
  slower to learn without changing the bias-variance balance much on
  data this small.

### Winning-model deep-dive

The leaderboard picked Logistic Regression. Looking inside it:

- **Confusion matrix on the test set (179 rows).** TN = 100, TP = 53, FP = 10, FN = 16. The model is slightly more cautious on the positive class (recall 0.768 < precision 0.841) — it would rather miss a survivor than wrongly flag a non-survivor.
- **Coefficient interpretation.** `Sex` (female=1) is the only strongly *positive* feature; `Title_Mr` and `Pclass` are the two largest negatives. The `Title_*` dummies are encoded *relative to `Title_Master`* (dropped during one-hot encoding), and Master mostly tags young boys — so the model has reconstructed "women and children first" exactly: female adds survival probability, anything other than a child-boy subtracts it.
- **Sanity check with movie-style passengers.** Jack (3rd class male, age 20) → P(survival)=0.091, predicted Died. Rose (1st class female, age 17) → 0.950, predicted Survived. Cal Hockley (1st class male, age 30) → 0.437, predicted Died — even his wealth can't overcome `Title_Mr` and `Sex=male`. A young 2nd-class boy → 0.758, Survived — "children first" working as expected.

### What the diagnostics say

- **Permutation importance** (model-agnostic, computed on the tuned
  Random Forest) ranks features as: `Title_Mr` (0.090) > `Sex` (0.072) >
  `Fare` (0.060) > `Age` (0.056) > `Pclass` (0.054). The "Mr." title and
  raw sex together encode almost everything the model needs — `Title_Mr`
  alone causes a 9-percentage-point drop in F1 when shuffled.
- **Learning curve** (Gradient Boosting) flattens before 891 rows are
  used. **More data of the same kind will not help** — the next gain
  would come from richer features (e.g. cabin deck letter from `Cabin`)
  or a different problem framing.
- **Calibration**: Logistic Regression is the best-calibrated model
  (predicted probabilities track empirical frequencies); KNN and the
  trees are noticeably over-confident at the extremes.

## 6. What I Learned

- **More complex is not automatically better.** A neural network landed
  *behind* a plain Logistic Regression on this dataset. Model capacity
  must match the size and shape of the data — Titanic is too small and
  too linear for a network to shine.
- **Feature engineering > model choice.** Extracting `Title` from `Name`
  and building `FamilySize` / `IsAlone` moved the F1 needle more than
  any swap between Logistic Regression, Random Forest and Gradient
  Boosting.
- **F1 > accuracy under imbalance.** A "predict everyone died" baseline
  already scores 61.5% accuracy. Without F1 (and ROC-AUC / PR-curve) it
  would be impossible to tell whether a model is genuinely useful.
- **Cross-validation prevents over-confidence.** A one-shot 80/20 split
  put Logistic Regression first by 0.029 F1 over Random Forest — that
  felt big. Cross-validation showed the gap was much smaller and that
  variance across folds is the right measure of "reliable".
- **Pipelines stop data leakage automatically.** Wrapping the scaler in a
  `Pipeline` inside `GridSearchCV` means the scaler is re-fit on each CV
  training fold, never on the validation fold. This is the only safe way
  to tune.
- **Threshold tuning is almost free.** Choosing 0.32 instead of 0.5 on a
  *validation* slice (not the test set) bought the neural network 1.1 pp
  of F1 and bumped recall from 0.725 to 0.870 — at the cost of precision.
  Which trade-off you want depends on the application.
- **Permutation importance is more honest than impurity.** Tree impurity
  importance is biased toward high-cardinality columns; permutation
  importance directly measures *how much F1 drops when this column is
  shuffled* and produced a much cleaner ranking.
- **EarlyStopping is the cheapest regulariser.** The NN stopped on its
  own after 16 epochs — no manual epoch tuning needed.

---

*All code lives in `notebook.ipynb`. The raw dataset is in `data/titanic.csv`.
Pinned package versions are in `requirements.txt`. The notebook is designed
to run top-to-bottom with `Restart & Run All` and reproduce every number in
this report (with a fixed `random_state=42`).*
