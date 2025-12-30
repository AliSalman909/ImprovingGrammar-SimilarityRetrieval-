"""
CASE SIMILARITY - BONUS FEATURES
Optional Bonus (+10 Marks)

This script adds:
1. Embedding visualization using PCA and t-SNE
2. Retrieval accuracy evaluation using manually annotated similar cases
3. A simple command-line interface (CLI) for running bonus experiments

Usage:
    python case_similarity_bonus.py

Requirements:
    pip install matplotlib scikit-learn
"""

import os
import json
import numpy as np

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from legal_nlp_pipeline import LanguageModel
from case_similarity_system import CaseSimilarityRetrieval  # existing system :contentReference[oaicite:0]{index=0}


# ============================================================================
# UTILITY: LOAD OR BUILD RETRIEVAL SYSTEM
# ============================================================================

def load_retrieval_system(
    model_file: str = "trained_model.pkl",
    cases_json: str = "legal_cases_clean.json",
    embeddings_file: str = "case_embeddings.pkl"
) -> CaseSimilarityRetrieval:
    """
    Load the trained language model and similarity retrieval system.
    If embeddings are already saved, load them; otherwise compute from JSON.
    """
    print("=" * 70)
    print("BONUS MODULE: INITIALIZING RETRIEVAL SYSTEM")
    print("=" * 70)

    if not os.path.exists(model_file):
        raise FileNotFoundError(
            f"Model file '{model_file}' not found. "
            f"Please train the model first (see main script)."
        )

    print(f"\n📂 Loading model from: {model_file}")
    model = LanguageModel()
    model.load_model(model_file)

    print(f"✅ Model loaded. Embedding dim = {model.embedding_dim}")

    # Initialize retrieval system
    retrieval_system = CaseSimilarityRetrieval(model)
    print("\n📦 Checking for precomputed embeddings...")

    if os.path.exists(embeddings_file):
        print(f"   Found '{embeddings_file}', loading embeddings...")
        retrieval_system.load_embeddings(embeddings_file)
    else:
        print(f"   No embeddings file found. Computing from '{cases_json}'...")
        if not os.path.exists(cases_json):
            raise FileNotFoundError(
                f"Cases JSON '{cases_json}' not found. "
                f"Make sure your legal cases file is present."
            )

        retrieval_system.load_cases(cases_json, case_id_field="case_id")
        retrieval_system.save_embeddings(embeddings_file)

    print(f"\n✅ Retrieval system ready with {len(retrieval_system.case_embeddings)} cases.\n")
    return retrieval_system


# ============================================================================
# BONUS 1: VISUALIZE CASE EMBEDDINGS (PCA & t-SNE)
# ============================================================================

def visualize_embeddings_pca(
    retrieval_system: CaseSimilarityRetrieval,
    max_cases: int = 200,
    output_file: str = "embeddings_pca.png"
):
    """
    Visualize case embeddings using PCA (2D).
    """
    print("=" * 70)
    print("BONUS 1: PCA VISUALIZATION OF CASE EMBEDDINGS")
    print("=" * 70)

    case_ids = list(retrieval_system.case_embeddings.keys())[:max_cases]

    if not case_ids:
        print("⚠️ No embeddings available to visualize.")
        return

    X = np.vstack([retrieval_system.case_embeddings[cid] for cid in case_ids])

    print(f"\n📊 Running PCA on {len(case_ids)} case embeddings...")
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.7)

    # Annotate a subset to keep it readable
    for i, cid in enumerate(case_ids[:50]):  # annotate first 50 only
        plt.annotate(cid, (X_2d[i, 0], X_2d[i, 1]), fontsize=6, alpha=0.7)

    plt.title("Case Embeddings (PCA 2D Projection)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"\n✅ PCA plot saved as: {output_file}")
    print("   You can include this figure in your report to show clustering behaviour.")


def visualize_embeddings_tsne(
    retrieval_system: CaseSimilarityRetrieval,
    max_cases: int = 200,
    output_file: str = "embeddings_tsne.png"
):
    """
    Visualize case embeddings using t-SNE (2D).
    Note: t-SNE is slower than PCA.
    """
    print("=" * 70)
    print("BONUS 1: t-SNE VISUALIZATION OF CASE EMBEDDINGS")
    print("=" * 70)

    case_ids = list(retrieval_system.case_embeddings.keys())[:max_cases]

    if not case_ids:
        print("⚠️ No embeddings available to visualize.")
        return

    X = np.vstack([retrieval_system.case_embeddings[cid] for cid in case_ids])

    print(f"\n📊 Running t-SNE on {len(case_ids)} case embeddings (this may take a bit)...")
    tsne = TSNE(n_components=2, random_state=42, init="pca", perplexity=30)
    X_2d = tsne.fit_transform(X)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.7)

    for i, cid in enumerate(case_ids[:50]):  # annotate first 50 only
        plt.annotate(cid, (X_2d[i, 0], X_2d[i, 1]), fontsize=6, alpha=0.7)

    plt.title("Case Embeddings (t-SNE 2D Projection)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"\n✅ t-SNE plot saved as: {output_file}")
    print("   You can use this plot to show how similar cases form clusters.")


# ============================================================================
# BONUS 2: EVALUATE RETRIEVAL ACCURACY WITH ANNOTATED GROUND TRUTH
# ============================================================================

def evaluate_retrieval_accuracy(
    retrieval_system: CaseSimilarityRetrieval,
    ground_truth_file: str = "ground_truth_similar_cases.json",
    k_values = (1, 3, 5)
):
    """
    Evaluate retrieval quality using manually annotated similar cases.

    Expected JSON format (example):
    {
        "C001": ["C005", "C010", "C012"],
        "C010": ["C002", "C003"],
        ...
    }

    For each query case:
      - We compute Top-K retrieved cases from the system
      - Compare them with the ground truth set
      - Compute Precision@K and Recall@K
    """
    print("=" * 70)
    print("BONUS 2: EVALUATING RETRIEVAL ACCURACY")
    print("=" * 70)

    if not os.path.exists(ground_truth_file):
        print(f"\n⚠️ Ground truth file '{ground_truth_file}' not found.")
        print("   Please create it with manually annotated similar cases.")
        return

    with open(ground_truth_file, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    if not ground_truth:
        print("⚠️ Ground truth file is empty.")
        return

    # Prepare containers for metrics
    metrics = {
        k: {"precision": [], "recall": []}
        for k in k_values
    }

    num_evaluated = 0

    for query_case, true_similars in ground_truth.items():
        if query_case not in retrieval_system.case_embeddings:
            print(f"   ⚠️ Skipping {query_case}: not found in embeddings")
            continue

        true_set = set(true_similars)
        if not true_set:
            continue

        num_evaluated += 1

        for k in k_values:
            retrieved = [
                cid
                for cid, _ in retrieval_system.find_similar_cases(query_case, top_k=k)
            ]

            if not retrieved:
                continue

            hit_count = sum(1 for cid in retrieved if cid in true_set)
            precision_k = hit_count / len(retrieved)
            recall_k = hit_count / len(true_set)

            metrics[k]["precision"].append(precision_k)
            metrics[k]["recall"].append(recall_k)

    if num_evaluated == 0:
        print("⚠️ No overlapping queries between ground truth and system embeddings.")
        return

    print(f"\n✅ Evaluated {num_evaluated} query cases against ground truth.\n")

    print(f"{'K':<5} {'Precision@K':<15} {'Recall@K':<15}")
    print("-" * 40)
    for k in k_values:
        p_list = metrics[k]["precision"]
        r_list = metrics[k]["recall"]
        if p_list and r_list:
            mean_p = np.mean(p_list)
            mean_r = np.mean(r_list)
            print(f"{k:<5} {mean_p:<15.4f} {mean_r:<15.4f}")
        else:
            print(f"{k:<5} {'N/A':<15} {'N/A':<15}")

    print("\nYou can mention these scores in your report as retrieval performance metrics.")


# ============================================================================
# BONUS 3: SIMPLE COMMAND-LINE INTERFACE FOR BONUS TASKS
# ============================================================================

def bonus_cli():
    """
    Simple command-line interface to run bonus features.
    """
    retrieval_system = load_retrieval_system()

    while True:
        print("\n" + "=" * 70)
        print("BONUS MENU - CASE SIMILARITY SYSTEM")
        print("=" * 70)
        print("1. Visualize embeddings with PCA")
        print("2. Visualize embeddings with t-SNE")
        print("3. Evaluate retrieval accuracy (using ground_truth_similar_cases.json)")
        print("4. Query a case and see Top-K similar cases")
        print("5. Exit")
        print("=" * 70)
        choice = input("Enter your choice (1–5): ").strip()

        if choice == "1":
            visualize_embeddings_pca(retrieval_system)
        elif choice == "2":
            visualize_embeddings_tsne(retrieval_system)
        elif choice == "3":
            evaluate_retrieval_accuracy(retrieval_system)
        elif choice == "4":
            query_id = input("\nEnter case ID to query: ").strip()
            if query_id in retrieval_system.case_embeddings:
                top_k = 5
                similar = retrieval_system.find_similar_cases(query_id, top_k=top_k)
                print(f"\nTop-{top_k} similar cases for {query_id}:")
                for rank, (cid, score) in enumerate(similar, 1):
                    print(f"  {rank}. {cid} (similarity: {score:.4f})")
            else:
                print(f"⚠️ Case '{query_id}' not found in embeddings.")
        elif choice == "5":
            print("\nExiting bonus module. Goodbye!")
            break
        else:
            print("⚠️ Invalid choice. Please enter a number between 1 and 5.")



if __name__ == "__main__":
    bonus_cli()
