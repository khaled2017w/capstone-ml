"""Render a hero leaderboard image for the README."""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

results = [
    ('Logistic Regression', 0.803, 0.881),
    ('Voting (soft)',       0.794, 0.869),
    ('Random Forest',       0.774, 0.834),
    ('NN @ t=0.32',         0.769, 0.857),
    ('Gradient Boosting',   0.765, 0.830),
    ('Neural Network',      0.758, 0.857),
    ('KNN (k=5)',           0.746, 0.861),
]

names = [r[0] for r in results]
f1    = [r[1] for r in results]
auc   = [r[2] for r in results]

fig, ax = plt.subplots(figsize=(11, 5.5))
y = np.arange(len(names))
h = 0.38

b1 = ax.barh(y - h/2, f1, h, color='#2C7BB6', label='F1', edgecolor='white')
b2 = ax.barh(y + h/2, auc, h, color='#D7191C', label='ROC-AUC', edgecolor='white', alpha=0.85)

for bars, vals in [(b1, f1), (b2, auc)]:
    for bar, v in zip(bars, vals):
        ax.text(v + 0.005, bar.get_y() + bar.get_height()/2,
                f'{v:.3f}', va='center', fontsize=9, color='#333')

ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=11)
ax.invert_yaxis()
ax.set_xlim(0.7, 0.95)
ax.set_xlabel('Score', fontsize=11)
ax.set_title('Titanic Survival — Model Leaderboard (held-out test set, n=179)',
             fontsize=13, weight='bold', pad=12)
ax.legend(loc='lower right', fontsize=10, frameon=True)
ax.grid(axis='x', alpha=0.25)
ax.spines[['top', 'right']].set_visible(False)
ax.set_facecolor('#FAFAFA')

plt.tight_layout()
Path('images').mkdir(exist_ok=True)
plt.savefig('images/hero_leaderboard.png', dpi=140, bbox_inches='tight', facecolor='white')
print('Wrote images/hero_leaderboard.png')
