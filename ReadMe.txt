
## 📌 Project Overview

This project is an extension of **Assignment 2**, focusing on two advanced NLP tasks applied to **legal judgments**:

1. **Grammar Correction & Linguistic Refinement** of abstractive summaries
2. **Semantic Legal Case Similarity Retrieval** using document embeddings

An **optional bonus module** is also implemented, providing **embedding visualization (PCA & t-SNE)** and **retrieval evaluation**.

The system emphasizes:

* Rule-based NLP explainability
* Semantic understanding using embeddings
* Clear outputs suitable for legal text analysis

---

## 🧩 Part 1 — Grammar Correction & Summary Refinement

### 🎯 Objective

Improve grammatical accuracy, coherence, and readability of abstractive summaries generated in Assignment 2 **without altering legal meaning**.

---

### ⚙️ Implementation Details

**Main Script**

```
refineMAIN.py
```

**Core Logic**

```
grammar_correction.py
```

#### Key Techniques Used

* Custom **rule-based POS tagger**
* Subject–verb agreement correction
* Article correction (`a` / `an`)
* Tense consistency
* Redundant word removal
* Capitalization and punctuation fixes
* Legal-aware article insertion (e.g., *The court*, *The appellant*)

---

### 🔁 Processing Pipeline

```
Abstractive Summary
        ↓
Remove redundant words
        ↓
Fix spacing & punctuation
        ↓
POS-based grammar correction
        ↓
Subject–verb & tense correction
        ↓
Refined, grammatically correct summary
```

---

### 📂 Inputs & Outputs

**Input**

```
asummary.csv     (from Assignment 2)
```

**Outputs**

```
refined_summaries.csv
RefinementReport.txt
```

The CSV output follows the required comparison format:

| Case No. | Original Abstractive Summary | Corrected Summary |
| -------- | ---------------------------- | ----------------- |

---

### 📊 Results Summary

* **100% summaries corrected**
* Improved readability and professionalism
* Legal semantics fully preserved
* Fully explainable, rule-based corrections

---

## 🔍 Part 2 — Legal Case Similarity Retrieval

### 🎯 Objective

Retrieve **Top-K semantically similar legal cases** using **document embeddings** learned in Assignment 2.

---

### ⚙️ Implementation Details

**Core Retrieval System**

```
case_similarity_system.py
```

**Execution Script**

```
caseSimilarityMAIN.py
```

---

### 🧠 Methodology

#### Document Embeddings

* Each case is split into sentences
* Sentence embeddings are generated using the trained language model
* Sentence embeddings are **averaged** to form a document embedding

#### Similarity Measure

* **Cosine Similarity**
* Values range from `0 → unrelated` to `1 → highly similar`

---

### 🔢 Retrieval Flow

```
Query Case
     ↓
Compute document embedding
     ↓
Compare with all case embeddings
     ↓
Rank by cosine similarity
     ↓
Return Top-K similar cases
```

---

### 📂 Inputs & Outputs

**Input**

```
legal_cases_clean.json
trained_model.pkl
```

**Outputs**

```
similarity_results.txt
similarity_results.csv
similarity_analysis.txt
case_embeddings.pkl
```

---

### 📊 Example Output (CSV)

| Query Case    | Similar Case  | Similarity Score | Rank |
| ------------- | ------------- | ---------------- | ---- |
| Judgement_101 | Judgement_230 | 0.9843           | 2    |

---

### 🧠 Interpretation

* Retrieved cases share **similar legal themes, procedures, and verdict structures**
* Embeddings capture **semantic meaning**, not just keywords
* Works well for long, complex legal documents

---

## 🎁 Bonus Task — Embedding Visualization & Evaluation

**Script**

```
Visualizer.py
```

### ✔ Bonus Features Implemented

1. **Embedding Visualization**

   * PCA (2D projection)
   * t-SNE (semantic clustering)

2. **Retrieval Evaluation**

   * Precision@K
   * Recall@K
   * Ground-truth comparison (optional JSON)

3. **Reusable CLI Utility**

   * Loads saved embeddings for fast experimentation

---

### 📈 Visualization Outputs

```
embeddings_pca.png
embeddings_tsne.png
```

These plots clearly show **semantic clustering of similar legal cases**, supporting the retrieval results.

---

## 🗂️ Project Structure

```
Assignment-3/
│
├── grammar_correction.py
├── refineMAIN.py
│
├── case_similarity_system.py
├── caseSimilarityMAIN.py
│
├── Visualizer.py          # Bonus task
├── cleanjson.py
│
├── refined_summaries.csv
├── RefinementReport.txt
│
├── similarity_results.csv
├── similarity_results.txt
├── similarity_analysis.txt
│
├── Report.pdf
└── README.md
```

---

## ▶️ How to Run

### Grammar Correction

```bash
python refineMAIN.py
```

### Case Similarity Retrieval

```bash
python caseSimilarityMAIN.py
```

### Bonus Visualization

```bash
python Visualizer.py
```

---

## 🧪 Technologies Used

* Python
* NumPy / Pandas
* Rule-based NLP
* Custom POS tagging
* Cosine similarity
* Scikit-learn (PCA, t-SNE)
* Matplotlib

---
