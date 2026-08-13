import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from dynamicTreeCut import cutreeHybrid
from dotenv import load_dotenv
import os
import openai
import pandas as pd
import matplotlib.cm as cm
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree

import datetime

# --- Load environment variables ---
load_dotenv()
openai.api_key = os.getenv('OPENAI_API_KEY')

# --- Load Excel ---
file_path = 'humanDefinititions_Nov.xlsx'

df = pd.read_excel(file_path)

terms = df['Term'].tolist()
texts = df['Definition'].tolist()

# --- Get OpenAI embeddings ---
response = openai.embeddings.create(
    input=texts,
    model="text-embedding-3-large"
)
embeddings = np.array([record.embedding for record in response.data])

vector = embeddings
cos_dist_matrix = pdist(vector, metric='cosine')

# Compute hierarchical clustering with average linkage
Z = linkage(cos_dist_matrix, method='average')  # method='average', 'single', or 'complete'
# for i in range(1,11):
t = 0.66
# Threshold for clustering
labels = fcluster(Z, t, criterion='distance')
n_clusters = labels.max()
rows = int(np.ceil(np.sqrt(n_clusters)))
cols = int(np.ceil(n_clusters / rows))

n_samples = embeddings.shape[0]
n_clusters = len(np.unique(labels))
cos_dist_square = squareform(cos_dist_matrix)  # (n_samples, n_samples)
# --- Create global node labels ---
# global_node_ids = [f"N{i}" for i in range(n_samples)]
terms = [f"N{i+1}({term})" for i,term in enumerate(terms)]  # Include term in label
global_node_ids = terms





# greenTree = [4, 30, 5, 51, 10, 47, 44, 34, 8] 
# #communicative competence, nonverbal cues, conflict manage, 
# #theory, empathy, social aware, self-si, perception power, culture






# --- Parse hierarchical tree
def extract_subtree(root, members_set, tree, member_to_node, G, internal_label_gen):
    """Recursively build binary tree for cluster."""
    # If leaf
    if root.is_leaf():
        G.add_node(global_node_ids[root.id])
        member_to_node[root.id] = global_node_ids[root.id]
        return global_node_ids[root.id]
    # Otherwise
    # Get left and right children
    lchild = extract_subtree(root.left, members_set, tree, member_to_node, G, internal_label_gen)
    rchild = extract_subtree(root.right, members_set, tree, member_to_node, G, internal_label_gen)
    # If at least one child is in the cluster
    nodes_included = []
    if (root.left.count > 0 and (set(get_leaves(root.left)) & members_set)):
        nodes_included.append(lchild)
    if (root.right.count > 0 and (set(get_leaves(root.right)) & members_set)):
        nodes_included.append(rchild)
    if len(nodes_included) == 2:
        # Create a new internal node to be parent of both
        internal_id = next(internal_label_gen)
        G.add_node(internal_id)
        for child in nodes_included:
            G.add_edge(internal_id, child)
        return internal_id
    elif len(nodes_included) == 1:
        # Only one child, propagate upwards
        return nodes_included[0]
    else:  # No child in this subtree
        return None

def get_leaves(node):
    """Get all sample indices under this node."""
    if node.is_leaf():
        return [node.id]
    return get_leaves(node.left) + get_leaves(node.right)

def internal_gen():  # Internal node ID generator
    i = 0
    while True:
        yield f"I{i}"
        i += 1



# Force large figure size for high-resolution, big subplots
fig, axes = plt.subplots(rows, cols, figsize=(cols * 8, rows * 7.2))  # 8x7.2 inches per subplot

# If axes is 2D, flatten it for iteration:
if isinstance(axes, np.ndarray):
    axes = axes.flatten()
else:
    axes = [axes]  # make a list

legend_data = []
from scipy.cluster.hierarchy import to_tree
root_node = to_tree(Z, rd=True)[0]

for i, cluster_id in enumerate(sorted(np.unique(labels))):
    ax = axes[i]
    cluster_idxs = np.where(labels == cluster_id)[0]
    n_points = len(cluster_idxs)
    
    # setGreen = set(greenTree)
    # setCluster = set(cluster_idxs)
    # intersection = setGreen & setCluster
    # union = setGreen | setCluster
    # jaccardSim = len(intersection)/len(union)
    # matching = len(intersection)
    # mismatch = len(union) - len(intersection)


    if n_points == 0:
        ax.axis("off")
        continue
    members_set = set(cluster_idxs.tolist())
    G = nx.DiGraph()
    member_to_node = {}
    intgen = internal_gen()
    # Build binary tree for this cluster
    subtree_root = extract_subtree(root_node, members_set, Z, member_to_node, G, intgen)
    # Prune unused nodes (only keep reachable from subtree_root)
    if subtree_root is not None:
        nodes_in_tree = nx.descendants(G, subtree_root) | {subtree_root}
        Gpruned = G.subgraph(nodes_in_tree).copy()
    else:
        Gpruned = nx.DiGraph()
    # Color/code: global node IDs (leaves) = blue, internal (I*) = orange
    color_map = ["#99ccff" if n.startswith("N") else "#ffcc99" for n in Gpruned.nodes()]
    # Node labels


    node_labels = {n: n for n in Gpruned.nodes()}
    
    grey = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

    green = [4, 30, 5, 51, 10, 47, 44, 34, 8] 
    #communicative competence, nonverbal cues, conflict manage, 
    #theory, empathy, social aware, self-si, perception power, culture

    yellow = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    blue = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]

    humanSet = {"Grey":grey,"Green":green,"Yellow":yellow,"Blue":blue}

    timeStamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    detailed_filename = f"JaccardSim_report_{timeStamp}.txt"
    summary_filename = f"JaccardSim_highScore_{timeStamp}.txt"

# detailed report on each human/computer cluster pairing Jaccard score
    with open(detailed_filename,"a") as f:

        print("Cluster: ", cluster_id,"\nItems in Cluster: ", cluster_idxs, file=f)
        print("\n", file=f)


# highest stats
        highColor = None
        highScore = -1
        highMatch = None
        highMisMatch = None

        for color, element in humanSet.items():

            setelement = set(element)
            setCluster = set(cluster_idxs)
            intersection = setelement & setCluster
            union = setelement | setCluster
            jaccardSim = len(intersection)/len(union)
            matching = len(intersection)
            mismatch = len(union) - len(intersection)

            print("Items in Cluster: ", cluster_idxs, file=f)
            print("Items in", color,"Cluster:", element, file=f)
            print("Matching items: ", matching,"\nUnmatched Items: ",mismatch, file=f)
            print("Jaccard Similarity with", color,"Cluster: {:.5f}".format(jaccardSim), file=f)
            print("\n", file=f)

            if jaccardSim > highScore:
                highScore = jaccardSim
                highColor = color
                highMatch = matching
                highMisMatch = mismatch

        print("="*60, file=f)

    with open(summary_filename, "a") as summary:
        summary.write(f"Cluster: {cluster_id}\n")
        summary.write(f"Best Match: {highColor}\n")
        summary.write(f"Matching items: {highMatch}\n")
        summary.write(f"Unmatched items: {highMisMatch}\n")
        summary.write("Jaccard Similarity: {:.5f}\n".format(highScore))
        summary.write("="*40 + "\n\n")

    # print("Cluster: ", cluster_id,"\nItems in Cluster: ", cluster_idxs)
    # print("Items in Green Tree:", green)
    # print("Matching items: ", matching,"\nUnmatched Items: ",mismatch)
    # print("Jaccard Similarity with Green Tree: {:.5f}".format(jaccardSim))
    # print("\n")
    


print("Jaccard Complete")