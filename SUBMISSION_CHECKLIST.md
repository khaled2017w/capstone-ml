# Submission Checklist — Khaled Waleed Althobaiti (Class 1/1)

Pre-submission trace mapping every rubric line to the evidence in this folder.

## Section 5 — File structure ✓

| Brief requirement | This submission | Evidence |
|---|---|---|
| Folder `capstone_yourname/` | `capstone_KhaledAlthobaiti/` | folder name |
| `notebook.ipynb` (runs top-to-bottom) | ✓ 57 cells, all executed | `notebook.ipynb` (last execution: clean, 29/29 code cells with output, 0 errors) |
| `report.pdf` or `report.md` | ✓ markdown report | `report.md` (6 sections) |
| `data/` folder with raw dataset | ✓ Titanic CSV | `data/titanic.csv` (891 rows, 12 cols) |
| `requirements.txt` (every package imported) | ✓ pinned | `requirements.txt` |
| Clear `## Step 1` / `## Step 2` headings | ✓ | notebook cells 3, 35 |

## Section 6 — Report sections ✓ (in `report.md`)

| # | Section | Present | Notes |
|---|---|---|---|
| 1 | Introduction | ✓ | Why Titanic over IMDb / Fake News |
| 2 | Dataset Description | ✓ | 891 rows / 12 cols / 38.4% positive class / cleaning summary |
| 3 | Models Used | ✓ | 4 classical + ensemble, with rationale + tuning |
| 4 | Neural Network | ✓ | Architecture, EarlyStopping, threshold tuning, ablation |
| 5 | Results & Comparison | ✓ | Full leaderboard table + CV table + diagnostics commentary |
| 6 | What I Learned | ✓ | 8 concrete takeaways grounded in actual results |

## Rubric: things a marker is likely to score

| Check | Result | Evidence |
|---|---|---|
| Notebook runs top-to-bottom with `Restart & Run All` | ✓ | `python -m jupyter nbconvert --execute` returns 0 errors |
| Train/test split is stratified | ✓ | notebook cell 13: `stratify=y, random_state=42` |
| `StandardScaler` fit on **train only** (no leakage) | ✓ | notebook cell 13 + Pipeline use in GridSearchCV |
| Step 1: ≥3 classical models | ✓ | 4 models: LogReg, RF, KNN, GB |
| Step 1: appropriate metrics for imbalanced data | ✓ | Accuracy, Precision, Recall, F1, ROC-AUC reported |
| Step 2: feed-forward NN with Dropout | ✓ | 32→16→1 with Dropout(0.3) + Dropout(0.2) |
| Step 2: training curves shown | ✓ | loss + accuracy plot, cell 41 |
| One improvement experiment | ✓ | Dropout 0.5 ablation, cell 49 |
| F1 used for imbalanced data | ✓ | report.md §2 explicitly justifies F1 as primary |
| All identity fields correct | ✓ | "Khaled Waleed Althobaiti" + "Class: 1/1" in notebook cell 0 and report.md header |

## Bonus material (beyond the brief)

| Extra | Why it's worth doing |
|---|---|
| 5-fold stratified cross-validation | Single 80/20 split with 179 test rows is noisy — CV gives the honest ranking |
| `GridSearchCV` over KNN-k and RF-depth | Replaces "I picked k=5 because the brief said so" with "k=5 was best by CV F1" |
| Soft-vote `VotingClassifier` ensemble | Demonstrates ensembling, lands second on the leaderboard |
| Gradient Boosting (`HistGradientBoostingClassifier`) | Modern tabular default; shows awareness of the sklearn API beyond the brief |
| ROC + Precision-Recall curve overlays | Threshold-independent comparison |
| Calibration / reliability diagram | Shows which model's probabilities are trustworthy |
| Permutation importance (model-agnostic) | More honest than tree impurity importance |
| Learning curve | Diagnoses bias-vs-variance / "would more data help?" |
| Threshold tuning on validation slice | NN F1 0.758 → 0.769, recall 0.725 → 0.870 |
| Confusion matrix + classification_report for **winning** model | Marker can see exactly where the 24 mistakes land |
| Logistic Regression coefficient interpretation | Makes the model decision rule visible — `Sex`, `Title_Mr`, `Pclass` dominate |
| Jack / Rose / Cal sample predictions | Shows the model is usable, not just a number on a leaderboard |
| Pickled model + scaler bundle | Demonstrates deployment-readiness |

## Pre-flight checks

```bash
# Verify the notebook executes cleanly
python -m jupyter nbconvert --to notebook --execute notebook.ipynb \
    --output notebook.ipynb --ExecutePreprocessor.timeout=600

# Verify the zip contents
unzip -l capstone_KhaledAlthobaiti.zip
```

## Submission package contents

```
capstone_KhaledAlthobaiti/
├── notebook.ipynb           # 57 cells, all outputs embedded
├── report.md                # 6-section report
├── requirements.txt         # 9 pinned deps
├── data/
│   └── titanic.csv          # 891 × 12
└── README.md                # GitHub-friendly overview
```

(LICENSE, `images/`, `build_notebook_v3.py`, `extract_images.py`,
`make_hero_image.py`, and the `.git/` directory are GitHub repo extras —
the LMS-submission zip only includes the four required files plus README
for context.)
