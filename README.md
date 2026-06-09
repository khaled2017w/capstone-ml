# Capstone — Titanic Survival Prediction

**Student:** Khaled Waleed Althobaiti
**Course:** Machine Learning, Deep Learning & NLP Applications — Tuwaiq Academy

End-to-end ML pipeline on the classic Titanic dataset: data cleaning, feature
engineering, four classical models (Logistic Regression, Random Forest, KNN,
Gradient Boosting), a soft-vote ensemble, and a small Keras neural network —
all cross-validated, lightly tuned, and compared with full diagnostics
(ROC, Precision-Recall, calibration, permutation importance, learning curve).

## Headline result

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.855** | **0.841** | 0.768 | **0.803** | **0.881** |
| Voting (soft) | 0.849 | 0.839 | 0.754 | 0.794 | 0.869 |
| Neural Network @t=0.32 | 0.799 | 0.690 | **0.870** | 0.769 | 0.857 |

Logistic Regression wins on F1 and ROC-AUC. The neural network is the
**recall champion** once its decision threshold is tuned on a validation
slice — useful if missing a survivor is the costly error.

Full table, diagnostics and discussion in [`report.md`](report.md).

## Repo layout

```
capstone_KhaledAlthobaiti/
├── notebook.ipynb        # Full pipeline, runs top-to-bottom
├── report.md             # 6-section written report
├── requirements.txt      # Pinned Python deps
├── build_notebook_v3.py  # Regenerates notebook.ipynb from source
├── data/
│   └── titanic.csv       # Raw dataset (891 rows)
└── README.md             # You are here
```

## Reproducing the results

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     |     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Option A — open the notebook and Restart & Run All
python -m jupyter notebook notebook.ipynb

# Option B — execute headless
python -m jupyter nbconvert --to notebook --execute notebook.ipynb \
    --output notebook.ipynb --ExecutePreprocessor.timeout=600
```

All `random_state` / seeds are fixed to `42` (NumPy, Python `random`,
TensorFlow), so headline numbers are reproducible.

## Tech stack

- Python 3.13
- scikit-learn 1.8
- TensorFlow / Keras 2.21
- pandas 3, NumPy, matplotlib, seaborn

## License

MIT — see [LICENSE](LICENSE).
