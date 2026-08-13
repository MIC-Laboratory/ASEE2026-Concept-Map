
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict
from math import log
import os

# Ensure output folder exists
output_dir = "output/entry_label_uncertainty"
os.makedirs(output_dir, exist_ok=True)



# ------------- 1.  CONSTANTS --------------------------------------------------
NUM_TRIALS      = 10         # adjust if you have more / fewer CSV files
NUM_CATEGORIES  = 4
ALPHA           = 0          # Laplace smoothing (0 → none)

category_map = {             # whatever labels you actually have
    "Category 0": 0,
    "Category 1": 1,
    "Category 2": 2,
    "Category 3": 3
}

# ------------- 2.  SMALL HELPERS ---------------------------------------------
def prob(counts, alpha=ALPHA):
    """Counts → smoothed relative frequencies"""
    smoothed = np.asarray(counts) + alpha
    return smoothed / smoothed.sum()

def entropy(p):
    """Shannon entropy"""
    p = np.asarray(p)
    p = p[p > 0]
    return -(p * np.log(p)).sum()

# ------------- 3.  READ & COUNT ENTRIES --------------------------------------
pair_counts = defaultdict(lambda: [0] * NUM_CATEGORIES)

for i in range(NUM_TRIALS):
    df = pd.read_csv(f"data/ChatGPT_definition_similarity_classification_Trial{i}.csv")
    df["Category Code"] = df["Label"].map(category_map)

    for _, r in df.iterrows():
        t1, t2      = r["Term 1"], r["Term 2"]
        cat         = r["Category Code"]
        key         = tuple(sorted([t1, t2]))          # unordered pair
        pair_counts[key][cat] += 1

# ------------- 4.  ENTROPY MATRIX -------------------------------------------
terms = sorted({t for pair in pair_counts for t in pair})
M     = len(terms)

entropy_mat = pd.DataFrame(np.nan, index=terms, columns=terms)

for (t1, t2), counts in pair_counts.items():
    h = entropy(prob(counts))
    entropy_mat.loc[t1, t2] = h
    entropy_mat.loc[t2, t1] = h       # symmetry

# Max actually present (for colour scale)
vmax_val = entropy_mat.max().max()

plt.figure(figsize=(15, 12))
ax = sns.heatmap(entropy_mat,
                 cmap='YlOrRd',
                 vmin=0,
                 vmax=vmax_val,
                 linewidths=.5,
                 linecolor='gray',
                 square=False,
                 cbar_kws={'label': 'Entropy (Uncertainty)'},
                 mask=entropy_mat.isna())

plt.title("Entropy_of_Classification_by_ChatGPT_Across_10_Trials", fontsize=18, pad=20)
plt.xlabel("Term (earlier in sort order)", fontsize=14)
plt.ylabel("Term (later in sort order)",  fontsize=14)
plt.xticks(rotation=90)
plt.yticks(rotation=0)

# Add max entropy label on the color bar
cb = ax.collections[0].colorbar
cb.ax.text(1.1, 1.0, f'Max: {vmax_val:.2f}', ha='left', va='center', transform=cb.ax.transAxes, fontsize=12)

plt.tight_layout()

# Save to PNG
plt.savefig(os.path.join(output_dir, "Entropy_of_Classification_by_ChatGPT_Across_10_Trials.png"), dpi=300)
#plt.close()

plt.show()