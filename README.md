# NLP Assignment 2 — i23-2512

**Course:** Natural Language Processing  
**Student ID:** i23-2512  
**Repository:** [i23-2512-NLP-Assignment2](https://github.com/MUsman054/i23-2512-NLP-Assignment2)

---

## Overview

This assignment covers the full NLP pipeline on an **Urdu news corpus**:

| Part | Topic |
|------|-------|
| 1 | TF-IDF & PPMI Weighted Representations |
| 2 | Skip-gram Word2Vec Embeddings |
| 3 | Dataset Preparation (POS & NER tagging) |
| 4 | BiLSTM Sequence Labeler |
| 5 | BiLSTM Evaluation & Ablation Study |
| 6 | Classification Dataset Preparation |
| 7 | Transformer Encoder Classifier & Evaluation |

---

## Repository Structure

```
i23-2512-NLP-Assignment2/
├── data/
│   ├── ner_train.conll         # NER training data (CoNLL format)
│   ├── ner_test.conll          # NER test data
│   ├── pos_train.conll         # POS training data
│   └── pos_test.conll          # POS test data
├── embeddings/
│   ├── embeddings_w2v.npy      # Trained Skip-gram Word2Vec (d=100)
│   ├── ppmi_matrix.npy         # PPMI co-occurrence matrix (5000×5000)
│   ├── tfidf_matrix.npy        # TF-IDF document-term matrix
│   └── word2idx.json           # Vocabulary mapping (word → index)
├── models/
│   ├── bilstm_ner.pt           # Trained BiLSTM model for NER
│   ├── bilstm_pos.pt           # Trained BiLSTM model for POS tagging
│   └── transformer_cls.pt      # Trained Transformer classifier
├── i23-2512_Assignment2_DS-B.ipynb   # Main Jupyter Notebook (all parts)
├── Report.pdf                  # Assignment report
└── README.md                   # This file
```

---

## How to Reproduce

### Prerequisites

```bash
pip install numpy pandas torch torchvision scikit-learn matplotlib gensim
pip install pytorch-crf
```

> **Note:** If `torchcrf` conflicts, run:  
> `pip uninstall -y torchcrf && pip install pytorch-crf`

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/MUsman054/i23-2512-NLP-Assignment2.git
   cd i23-2512-NLP-Assignment2
   ```

2. **Prepare corpus** — Place `cleaned.txt` (Urdu news corpus) and `raw.txt` in the root directory (not included due to size).

3. **Open the notebook**
   ```bash
   jupyter notebook i23-2512_Assignment2_DS-B.ipynb
   ```

4. **Run all cells in order** — Each part builds on the previous.

---

## Part-by-Part Reproduction

### Part 1 — TF-IDF & PPMI Representations
- Builds vocabulary (top 10,000 words)
- Computes TF-IDF matrix → saved as `embeddings/tfidf_matrix.npy`
- Builds PPMI co-occurrence matrix (window k=5) → saved as `embeddings/ppmi_matrix.npy`
- t-SNE visualization of top-200 tokens

### Part 2 — Skip-gram Word2Vec
- Implements Skip-gram with Negative Sampling from scratch (PyTorch)
- Trains with `d=100` → embeddings saved as `embeddings/embeddings_w2v.npy`
- Evaluates via nearest-neighbors, analogy tests, and 4-condition MRR comparison

### Part 3 — Dataset Preparation
- Extracts 500 Urdu sentences (stratified across politics, crime, sports topics)
- Rule-based POS tagger + NER tagger (BIO scheme) using gazetteers and lexicons
- Saves train/val/test splits as JSON (`part2_train.json`, `part2_val.json`, `part2_test.json`)

### Part 4 — BiLSTM Sequence Labeler
- Implements BiLSTM + CRF (manual implementation) for joint POS and NER tagging
- Trains two variants: **frozen** and **trainable** pre-trained embeddings
- Saves models to `models/bilstm_pos.pt` and `models/bilstm_ner.pt`

### Part 5 — BiLSTM Evaluation
- Token-level accuracy, Macro F1, confusion matrix for POS
- Entity-level F1 for NER (CRF vs no-CRF comparison)
- Ablation study (no backward pass, no dropout, random embeddings, softmax vs CRF)

### Part 6 — Classification Dataset
- Prepares topic classification dataset from tagged sentences
- Builds DataLoaders with 70/15/15 split

### Part 7 — Transformer Encoder Classifier
- Implements Transformer from scratch: Sinusoidal PE, Scaled Dot-Product Attention, Multi-Head Attention, Feed-Forward, Pre-LN Encoder Block
- Trains on topic classification task
- Evaluates with accuracy/F1 and attention heatmap visualization
- Saved as `models/transformer_cls.pt`

---

## Hardware

- Experiments run on CPU (CUDA auto-detected if available)
- Recommended: GPU for faster BiLSTM/Transformer training

---

## Contact

**Email:** i232512@isb.nu.edu.pk
