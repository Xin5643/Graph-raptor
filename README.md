# Graph-RAPTOR: Enhanced Recursive Abstractive Processing with Graph Clustering

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**Graph-RAPTOR** is an optimized implementation of the [RAPTOR](https://github.com/parthsarthi03/raptor) framework (ICLR 2024). It enhances the original recursive tree structure by introducing **Leiden Graph Clustering** and **Semantic Splitting** mechanisms, replacing the original Gaussian Mixture Models (GMM) approach to achieve higher structural coherence and retrieval accuracy for long-context QA tasks.

> **Acknowledgement**: This project is strictly built upon the codebase of the original RAPTOR: [parthsarthi03/raptor](https://github.com/parthsarthi03/raptor). We acknowledge and thank the original authors for their pioneering work.

## 🚀 Key Features & Improvements

Compared to the original RAPTOR, this repository introduces the following architectural changes:

* **Graph-based Clustering (Leiden Algorithm)**:
    * Replaced GMM (soft probabilistic clustering) with the **Leiden algorithm** for community detection.
    * Constructs a K-Nearest Neighbors (KNN) graph from text embeddings and optimizes modularity to find natural semantic boundaries.
    * **Benefit**: Reduces "toxic summarization" caused by incoherent clusters and captures local-to-global context more effectively.

* **Adaptive Clustering Resolution**:
    * Introduced `K_STEP` and `K_NEIGHBORS` parameters to dynamically adjust the granularity of clusters at different tree layers.
    * Allows higher layers to capture broader semantic topics automatically.

* **Semantic Splitting**:
    * Added a pre-processing stage that splits text based on semantic similarity (cosine distance of sentence embeddings) rather than hard fixed token counts.
    * **Benefit**: Ensures leaf nodes are semantically complete units, preventing context fragmentation at the bottom layer.

* **Model Integration**:
    * Native support for **DeepSeek** (via SiliconFlow API) for Summarization and QA.
    * Optimized for **BGE-M3** embeddings.

## 🛠️ Architecture Comparison

| Feature | Original RAPTOR | **Graph-RAPTOR (Ours)** |
| :--- | :--- | :--- |
| **Clustering Algorithm** | Gaussian Mixture Models (GMM) with BIC | **Leiden Community Detection** on KNN Graph |
| **Dimensionality Reduction** | UMAP | UMAP (Optimized for graph construction) |
| **Text Splitting** | Fixed Token Chunking (e.g., 100 tokens) | **Semantic Splitting** (Threshold-based) or Fixed |
| **Cluster Assignment** | Probabilistic (Soft) | **Modularity Optimization** (Hard/Overlap) |

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/Xin5643/Graph-raptor.git](https://github.com/Xin5643/Graph-raptor.git)
    cd Graph-RAPTOR
    ```

2.  **Install requirements:**
    ```bash
    pip install -r requirements.txt
    ```
    *Key dependencies include: `leidenalg`, `igraph`, `umap-learn`, `openai`, `tenacity`, `tiktoken`.*

3.  **Set Environment Variables:**
    Create a `.env` file in the root directory:
    ```env
    # Required for Embeddings and LLM (DeepSeek via SiliconFlow)
    SILICONFLOW_API_KEY=sk-your-key-here
    
    # Optional: If using OpenAI models directly
    OPENAI_API_KEY=sk-your-key-here
    ```

## 📚 Datasets

This project supports benchmarking on two primary long-context QA datasets.

### 1. Qasper (Academic Papers)
* **Full Name**: Quality Assurance for Scientific Papers
* **Source**: [AllenAI Qasper on HuggingFace](https://huggingface.co/datasets/allenai/qasper)
* **Automatic Download**: The `scripts/preprocess_qasper.py` script will attempt to automatically download the dataset using the HuggingFace `datasets` library.
* **Manual Download**: If you encounter network issues, download `qasper-dev-v0.3.json` manually and place it in the `data/` directory.

### 2. QuALITY (Long Stories & Articles)
* **Full Name**: Question Answering with Long Input Texts, Yes!
* **Official Website**: [QuALITY GitHub Repository](https://github.com/nyu-mll/quality)
* **Preprocessing**: Ensure you have the raw data or use the `datasets` library. The logic is similar to Qasper but handles multiple-choice questions differently (see `preprocess_quality.py` if included in your scripts).

## 🚀 Usage

We provide a complete experimental pipeline for the **Qasper** dataset (academic papers QA) as a demonstration.

### Step 1: Data Preprocessing
Convert raw data (e.g., HuggingFace dataset) into the format required by RAPTOR (corpus text + QA pairs).
```bash
python scripts/preprocess_qasper.py
```

### Step 2: Build the Graph-RAPTOR Tree
This step performs semantic splitting, embedding generation, Leiden graph clustering, and recursive summarization to construct the hierarchical tree structure.

**Configuration (`scripts/build_qasper_tree_semantic.py`):**
You can adjust the clustering and splitting parameters directly in the script:

```python
# Key Parameters Configuration
K_NEIGHBORS = 15        # Base K for KNN graph construction
K_STEP = 5              # Increase K by this amount per layer (Adaptive Resolution)
MAX_CLUSTER_SIZE = 100  # Maximum nodes per cluster before forced splitting
USE_SEMANTIC_SPLIT = True
SEMANTIC_SPLIT_THRESHOLD = 0.7 # Cosine distance threshold for splitting text
```

**Run Construction:**
```bash
python scripts/build_qasper_tree_semantic.py
```
*The constructed tree will be saved to `saved_trees/` (e.g., `qasper_dev_图聚类_..._semantic_0.7.pkl`).*

### Step 3: Evaluation (QA & Retrieval)
Load the constructed tree, perform retrieval for test questions from the Qasper dataset, and generate answers using the configured LLM (DeepSeek).

```bash
python scripts/evaluate_qasper.py
```
*Results will be saved to `experiments_output/` in CSV format. The output includes:*
* `model_prediction`: The answer generated by the LLM.
* `layers_used`: Statistics on which tree layers were accessed during retrieval (validating the hierarchical structure).

### Step 4: Scoring (LLM-as-a-Judge)
Automatically grade the generated answers on a 1-5 scale using a strong LLM judge to verify semantic accuracy and completeness against the ground truth.

```bash
python scripts/score_results_llm.py
```
*The script will generate a new CSV file with an added `llm_score` column and print the average performance score.*

## 📂 Project Structure

* **`raptor/`**: Core library code.
    * `cluster_utils.py`: **[Modified]** Implements Leiden clustering logic, UMAP dimensionality reduction, and KNN graph construction.
    * `cluster_tree_builder.py`: **[Modified]** Implements adaptive tree construction logic, recursion handling, and deadlock prevention.
    * `tree_builder.py`: **[Modified]** Implements semantic splitting, caching mechanisms for embeddings, and node creation logic.
    * `RetrievalAugmentation.py`: Main entry point for the pipeline, orchestrating the builder and retriever.
    * `tree_retriever.py`: Handles the retrieval logic, including tree traversal and collapsed tree retrieval strategies.
    * `EmbeddingModels.py` / `SummarizationModels.py`: Custom model wrappers for DeepSeek/SiliconFlow APIs.
* **`scripts/`**: Experiment scripts for the Qasper dataset.
    * `build_qasper_tree_semantic.py`: Main script for constructing trees with Semantic Splitting and Leiden Clustering.
    * `run_qasper_baseline_standalone_final.py`: Standalone script for reproducing the GMM baseline (for comparison).
    * `evaluate_qasper.py`: QA evaluation script.
    * `score_results_llm.py`: LLM-based scoring script.
* **`data/`**: Directory for input corpus (`.txt`) and QA pairs (`.jsonl`).

## 📜 Citation

If you use this code or the original RAPTOR framework, please cite the original paper:

```bibtex
@inproceedings{sarthi2024raptor,
    title={RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval},
    author={Parth Sarthi and Salman Abdullah and Aditi Tuli and Shubh Khanna and Anna Goldie and Christopher D. Manning},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2024}
}
```

## 📄 License

This project is licensed under the MIT License. This is a derivative work based on [RAPTOR](https://github.com/parthsarthi03/raptor).


