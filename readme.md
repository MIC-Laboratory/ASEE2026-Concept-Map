<!-- Improved compatibility of back to top link: See: https://github.com/othneildrew/Best-README-Template/pull/73 -->

<div align="center">
  <h3 align="center">AI-Driven Platform for Analyzing Neurodiverse Terminology</h3>
  <p align="center">
    Comprehensive analysis platform for clustering, classifying, and visualizing terminology definitions using OpenAI embeddings and ChatGPT classification.
    <br />
  </p>
</div>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#features">Features</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#project-structure">Project Structure</a>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#outputs">Outputs</a></li>
  </ol>
</details>

## About The Project

This project provides a comprehensive suite of tools for analyzing terminology definitions from neurodiversity research. It combines multiple analysis approaches:

1. **Hierarchical Clustering with Embeddings**: Uses OpenAI embeddings to cluster terms based on semantic similarity
2. **ChatGPT Classification**: Leverages ChatGPT to classify pairwise similarity between term definitions
3. **Uncertainty Analysis**: Measures classification consistency across multiple trials
4. **Visualization**: Generates dendrograms, cluster trees, heatmaps, and uncertainty matrices

### Features

* **Multi-Modal Analysis**: Combines embedding-based clustering with LLM classification
* **Robust Classification**: Runs 10 trials of ChatGPT classification for reliability analysis
* **Comprehensive Visualization**: 
  - Dendrograms with cluster cuts
  - Binary tree representations of clusters
  - Similarity heatmaps for each trial
  - Uncertainty/entropy analysis
* **Automated Processing**: Batch processing with threading for efficient API usage
* **Structured Output**: Exports results in multiple formats (CSV, PNG)

### Built With

* ![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
* ![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
* ![SciPy](https://img.shields.io/badge/SciPy-%230C55A5.svg?style=for-the-badge&logo=scipy&logoColor=%white)
* ![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)
* ![NetworkX](https://img.shields.io/badge/NetworkX-00A3E0?style=for-the-badge&logo=networkx&logoColor=white)
* ![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
* ![Seaborn](https://img.shields.io/badge/seaborn-3670A0?style=for-the-badge&logo=seaborn&logoColor=white)
* ![TQDM](https://img.shields.io/badge/TQDM-FF6F6F?style=for-the-badge&logo=tqdm&logoColor=white)
* ![python-dotenv](https://img.shields.io/badge/python--dotenv-9AAE3B?style=for-the-badge&logo=dotenv&logoColor=white)
* ![ChatGPT](https://img.shields.io/badge/chatGPT-74aa9c?style=for-the-badge&logo=openai&logoColor=white)

## Project Structure

```
├── cluster_dendrogram_embedding_tree_visualizer.py  # Main clustering script
├── Definition_Similarity_Classifier_ChatGPT.py      # ChatGPT classification script
├── Definition_Similarity_Heatmap_Generator.py       # Heatmap visualization
├── ChatGPT_Label_Uncertainty_Visualization.py       # Uncertainty analysis
├── Human_Definition.xlsx                            # Input data file
├── data/                                           # Classification results
│   ├── ChatGPT_definition_similarity_classification_Trial0.csv
│   ├── ChatGPT_definition_similarity_classification_Trial1.csv
│   └── ... (Trials 2-9)
├── output/                                         # Generated visualizations
│   ├── definition_similarity_heatmaps/
│   │   ├── similarity_heatmap_trial_0.png
│   │   ├── similarity_heatmap_trial_1.png
│   │   ├── ... (Trials 2-9)
│   │   └── Definition_Similarity_Classification_by_ChatGPT_Across_10_Trials.png
│   └── entry_label_uncertainty/
│       └── Entropy_of_Classification_by_ChatGPT_Across_10_Trials.png
├── Dendrogram.png                                  # Main dendrogram visualization
├── Tree.png                                        # Cluster tree visualization
└── readme.md
```

## Getting Started

### Prerequisites

* Python 3.8+
* OpenAI API Key (for embeddings and ChatGPT)
* `Human_Definition.xlsx` Excel file with columns: **Term** and **Definition**

### Installation

1. Clone the repository
```sh
git clone git@github.com:MIC-Laboratory/AI-Driven-Platform-for-Guiding-Neurodiverse-Teamwork.git
cd AI-Driven-Platform-for-Guiding-Neurodiverse-Teamwork
```

2. Install dependencies
```sh
pip install numpy scipy matplotlib pandas python-dotenv networkx openai seaborn tqdm pydantic
```

3. Set up your OpenAI API Key
* Create a `.env` file in the project root:
```
OPENAI_API_KEY=sk-...
```

4. Add your Excel file
* Place `Human_Definition.xlsx` in the root directory
* Ensure columns are named "Term" and "Definition"

## Usage

### 1. Hierarchical Clustering Analysis
Run the main clustering script to generate dendrograms and cluster trees:
```sh
python cluster_dendrogram_embedding_tree_visualizer.py
```

**Outputs:**
- `Dendrogram.png`: Hierarchical clustering dendrogram
- `Tree.png`: Binary tree representations of each cluster
- `global_dendrogram_node_legend.csv`: Node mapping legend

### 2. ChatGPT Classification
Run the classification script to analyze pairwise similarities:
```sh
python Definition_Similarity_Classifier_ChatGPT.py
```

**Outputs:**
- `data/ChatGPT_definition_similarity_classification_Trial{i}.csv` (10 files)
- Classification categories:
  - Category 0: No Semantic Overlap
  - Category 1: Related Domain, Distinct Concepts  
  - Category 2: Partial Semantic Overlap
  - Category 3: Full Semantic Overlap

### 3. Heatmap Generation
Generate similarity heatmaps from classification results:
```sh
python Definition_Similarity_Heatmap_Generator.py
```

**Outputs:**
- `output/definition_similarity_heatmaps/similarity_heatmap_trial_{i}.png` (10 files)
- `output/definition_similarity_heatmaps/Definition_Similarity_Classification_by_ChatGPT_Across_10_Trials.png`

### 4. Uncertainty Analysis
Analyze classification consistency across trials:
```sh
python ChatGPT_Label_Uncertainty_Visualization.py
```

**Outputs:**
- `output/entry_label_uncertainty/Entropy_of_Classification_by_ChatGPT_Across_10_Trials.png`: Uncertainty heatmap

## Outputs

### Visualizations

**Dendrogram of Term Definitions**
![Dendrogram screenshot](Dendrogram.png)
This plot visualizes the hierarchical clustering of all terms based on their definition embeddings. Each colored branch represents a separate cluster, determined by cutting the dendrogram at the red dashed line.

**Cluster Subtrees Visualization**
![Tree screenshot](Tree.png)
For each cluster identified in the dendrogram, this figure shows the internal binary tree representing the relationships among terms in that cluster.

**Similarity Heatmaps**
Located in `output/definition_similarity_heatmaps/`:
- Individual trial heatmaps: `similarity_heatmap_trial_{i}.png` (10 files)
- Composite heatmap: `Definition_Similarity_Classification_by_ChatGPT_Across_10_Trials.png`

These heatmaps show ChatGPT classification results across 10 trials, with color coding for similarity categories.

![Composite Heatmap screenshot](output/definition_similarity_heatmaps/Definition_Similarity_Classification_by_ChatGPT_Across_10_Trials.png)

**Uncertainty Analysis**
Located in `output/entry_label_uncertainty/`:
- `Entropy_of_Classification_by_ChatGPT_Across_10_Trials.png`: Entropy-based visualization showing classification consistency across trials, highlighting areas where ChatGPT shows uncertainty in classification.

![Uncertainty Analysis screenshot](output/entry_label_uncertainty/Entropy_of_Classification_by_ChatGPT_Across_10_Trials.png)

