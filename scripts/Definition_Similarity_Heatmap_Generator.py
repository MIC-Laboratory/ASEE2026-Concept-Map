

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.cm as cm
import os

# Ensure output folder exists
output_dir = "output/definition_similarity_heatmaps"
os.makedirs(output_dir, exist_ok=True)

# Define category mapping
category_map = {
    "Category 0": 0,
    "Category 1": 1,
    "Category 2": 2,
    "Category 3": 3
}

# Discrete YlOrRd colormap with 4 colors
base_cmap = cm.get_cmap('YlOrRd', 4)
colors = base_cmap(np.linspace(0, 1, 4))
cmap = ListedColormap(colors)
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
norm = BoundaryNorm(bounds, cmap.N)

# Prepare composite figure
fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(30, 12))
axes = axes.flatten()

# Loop through trial files
for i in range(10):
    filename = f"data/ChatGPT_definition_similarity_classification_Trial{i}.csv"
    df = pd.read_csv(filename)
    df["Category Code"] = df["Label"].map(category_map)

    # Create symmetric matrix
    terms = sorted(set(df['Term 1']).union(df['Term 2']))
    matrix = pd.DataFrame(np.nan, index=terms, columns=terms)

    for _, row in df.iterrows():
        t1 = row['Term 1']
        t2 = row['Term 2']
        code = row['Category Code']
        matrix.loc[t1, t2] = code
        matrix.loc[t2, t1] = code

    # ---- Individual Plot (saved as PNG) ----
    fig_single, ax_single = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix, annot=False, fmt=".0f",
                cmap=cmap, norm=norm,
                cbar=True, ax=ax_single, square=True,
                cbar_kws={'label': 'Similarity Category'})

    ax_single.set_title(f"Definition Similarity - Trial {i}")
    ax_single.set_xlabel("Term 2")
    ax_single.set_ylabel("Term 1")
    ax_single.tick_params(axis='x', rotation=90)
    ax_single.tick_params(axis='y', rotation=0)

    output_path = os.path.join(output_dir, f"similarity_heatmap_trial_{i}.png")
    fig_single.tight_layout()
    fig_single.savefig(output_path, dpi=300)
    plt.close(fig_single)

    # ---- Add to composite figure ----
    sns.heatmap(matrix, annot=False, fmt=".0f",
                cmap=cmap, norm=norm,
                cbar=False, ax=axes[i], square=True)

    axes[i].set_title(f"Trial {i}")
    axes[i].set_xlabel("Term 2")
    axes[i].set_ylabel("Term 1")
    axes[i].tick_params(axis='x', rotation=90)
    axes[i].tick_params(axis='y', rotation=0)

# Add shared colorbar to composite figure
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
sns.heatmap(matrix, cmap=cmap, norm=norm,
            cbar=True, cbar_ax=cbar_ax,
            cbar_kws={'label': 'Similarity Category'},
            xticklabels=False, yticklabels=False)

cbar = cbar_ax.collections[0].colorbar
cbar.set_ticks([3, 2, 1, 0])
cbar.set_ticklabels(["Category 3", "Category 2", "Category 1", "Category 0"])
cbar.ax.invert_yaxis()  # Show Category 3 on top

# Add main title BEFORE layout
fig.suptitle("Definition Similarity Classification by ChatGPT Across 10 Trials", fontsize=18, y=1.05)

# Adjust layout after title
fig.tight_layout(rect=[0, 0, 0.9, 0.96])  # leave space at top for title

# Save final grid figure — INCLUDE title by using bbox_inches='tight'
composite_path = os.path.join(output_dir, "Definition_Similarity_Classification_by_ChatGPT_Across_10_Trials.png")
fig.savefig(composite_path, dpi=300, bbox_inches='tight')
plt.show()