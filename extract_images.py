"""Pull every matplotlib figure out of the executed notebook and save as PNG."""
import base64
import nbformat
from pathlib import Path

NB = 'notebook.ipynb'
OUT = Path('images')
OUT.mkdir(exist_ok=True)

# Order matters — these names map to the cells in order of appearance.
NAMES = [
    'exploratory_plots',     # cell with sns barplots for Sex, Pclass, Age
    'confusion_matrices',    # 4-panel confusion matrices for baseline models
    'roc_pr_curves',         # ROC + PR overlay
    'calibration_curve',     # reliability diagram
    'permutation_importance',# horizontal bar of feature importance
    'learning_curve',        # GBoost learning curve
    'nn_training_curves',    # loss + accuracy curves
    'winner_confusion_matrix',  # confusion matrix for Logistic Regression
    'logreg_coefficients',   # bar chart of LogReg coefficients
]

def iter_pngs(nb):
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        for out in cell.get('outputs', []):
            data = out.get('data', {})
            if 'image/png' in data:
                yield data['image/png']

nb = nbformat.read(NB, as_version=4)
pngs = list(iter_pngs(nb))
print(f'Found {len(pngs)} PNG outputs')

for i, b64 in enumerate(pngs):
    name = NAMES[i] if i < len(NAMES) else f'figure_{i+1}'
    path = OUT / f'{name}.png'
    path.write_bytes(base64.b64decode(b64))
    print(f'  -> {path}  ({path.stat().st_size//1024} KB)')

print('Done.')
