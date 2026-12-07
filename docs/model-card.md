# Model card — Book DNA

## Summary

| | |
|---|---|
| **Model** | `mlp_1layer_128_lr1e-3` (`BookDNA`) |
| **Task** | Multi-label genre-level characteristic prediction from a book plot summary |
| **Secondary use** | 128-d learned representation for content-based similarity |
| **Encoder** | `sentence-transformers/all-MiniLM-L6-v2`, frozen, 384-d |
| **Architecture** | `384 → Linear → ReLU → Dropout(0.3) → 128 → Linear → 8` |
| **Parameters** | 50,312 |
| **Labels** | fantasy, science_fiction, romance, mystery_crime, horror, historical, dystopian, adventure |
| **Decision threshold** | 0.58 (global, tuned on validation macro-F1) |
| **Training data** | CMU Book Summary Dataset; 610 train / 121 val / 126 test books |
| **Checkpoint** | `models/artifacts/book_dna.pt` |
| **Exported** | 2026-12-07 |
| **License** | Code: see repository. Dataset text: CC BY-SA |

## Intended use

**Primary use**

- A portfolio/demo application that shows a complete, reproducible PyTorch pipeline: data preparation, frozen text embeddings, multi-label training, baseline comparison, evaluation, export, serving, and UI.
- Content-based exploration: given a book description, predict genre-level characteristics and retrieve catalogue books with similar descriptions or learned representations.

**Plausible secondary uses**

- Prototype tagging for a small, English-language fiction catalogue.
- Teaching multi-label classification, threshold selection, and representation learning.
- Comparing semantic versus learned representations for retrieval.

**Out of scope**

- Production recommendation or ranking. There is no user data, no collaborative filtering, and no online evaluation.
- Content moderation, author profiling, or any high-stakes decision.
- Literary judgement or claims that a book "is" a genre. The output is a noisy signal derived from Freebase metadata.
- Non-English text, poetry, nonfiction, or books whose descriptions fall outside the plot-summary distribution.
- Any use that treats similarity scores as probabilities or quality ratings.

## Training data

The source is the **CMU Book Summary Dataset**: 16,559 English Wikipedia plot summaries with Freebase metadata, released under a Creative Commons Attribution-ShareAlike license.

The pipeline keeps **13,345** rows that pass parsing and quality filters (at least 100 words, no disambiguation pages, valid genre metadata), de-duplicates by title/author, and samples a catalogue of **857 books**:

| Property | Value |
|---|---:|
| Catalogue books | 857 |
| Books with at least one label | 767 |
| Books with no mapped label (hard negatives) | 90 |
| Curated featured titles | 121 |
| Average labels per book | 1.407 |
| Train / validation / test | 610 / 121 / 126 |
| Description words (median / p90 / max) | 187 / 207 / 231 |
| Encoder input truncation | 1,200 characters |

Labels are generated mechanically from explicit Freebase genre lists in `ml/config.py`. No labels were hand-corrected. The curated featured list changes *which* books appear in the catalogue, not their labels.

Label counts:

| Label | Books |
|---|---:|
| Science fiction | 249 |
| Fantasy | 235 |
| Mystery & crime | 146 |
| Historical | 142 |
| Horror | 121 |
| Romance | 114 |
| Adventure | 105 |
| Dystopian | 94 |

The source labels are noisy. See [`label-audit.md`](label-audit.md) for the manual audit and concrete failures.

## Training procedure

- Input: L2-normalised 384-d MiniLM embedding of the first 1,200 characters of the plot summary.
- Loss: `BCEWithLogitsLoss` with per-label positive weights `clip(negatives / positives, 1, 10)`.
- Optimiser: Adam, `lr=1e-3`, `weight_decay=1e-4`.
- Batch size: 32.
- Early stopping: validation macro-F1, patience 25, max 150 epochs.
- Best epoch: 15. Training stopped at epoch 40.
- Training runtime: 1.16 s on CPU for the deployed run (data loading excluded).
- Seed: 42. PyTorch deterministic algorithms enabled in warn-only mode.
- One global threshold: 0.58, selected by scanning validation thresholds from 0.05 to 0.95 in 0.01 steps and maximising macro-F1.

The model outputs eight logits; the API applies sigmoid and thresholds them. The penultimate 128-d activation is L2-normalised and used as the learned DNA vector.

## Evaluation

The test split is used only after configuration selection. Hyperparameters and the threshold are selected on validation. The test set has 126 books and 179 true labels.

### Overall test metrics (threshold 0.58)

| Metric | Value |
|---|---:|
| Micro precision | 0.5097 |
| Micro recall | 0.5866 |
| Micro F1 | 0.5455 |
| Macro precision | 0.4951 |
| Macro recall | 0.5849 |
| **Macro F1** | **0.5289** |
| Weighted F1 | 0.5522 |
| Exact-match label sets | 0.2063 |
| Hamming loss | 0.1736 |
| Macro average precision (threshold-free) | 0.5718 |
| Predicted positive labels | 206 |

Validation metrics at the same threshold: macro-F1 **0.5485**, micro-F1 **0.5685**, mAP **0.5644**, exact match **0.2479**.

### Per-label test metrics

| Label | Support | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| Fantasy | 35 | 0.654 | 0.486 | 0.557 | 0.530 |
| Science fiction | 37 | 0.714 | 0.676 | **0.694** | 0.791 |
| Romance | 17 | 0.522 | 0.706 | 0.600 | 0.670 |
| Mystery & crime | 22 | 0.433 | 0.591 | 0.500 | 0.548 |
| Horror | 18 | 0.478 | 0.611 | 0.537 | 0.714 |
| Historical | 21 | 0.462 | 0.571 | 0.511 | 0.500 |
| Dystopian | 14 | 0.348 | 0.571 | 0.432 | 0.405 |
| Adventure | 15 | 0.350 | 0.467 | **0.400** | 0.417 |

Science fiction is the strongest class. Dystopian and adventure are the weakest: small support, overlapping genres, and coarse source labels all contribute. High recall with lower precision is expected from the 0.58 threshold and capped positive weights.

### Baseline comparison

| Model | Val macro-F1 | Test macro-F1 | Test micro-F1 | Test mAP | Test threshold |
|---|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 0.548 | 0.525 | 0.540 | 0.548 | 0.41 |
| Embedding + logistic regression | **0.551** | **0.558** | **0.575** | **0.590** | 0.55 |
| **Deployed MLP** | 0.548 | 0.529 | 0.545 | 0.572 | 0.58 |
| MLP 256→128, lr 1e-3 | 0.531 | 0.530 | 0.537 | 0.569 | 0.57 |
| MLP 256→128, lr 3e-4 | 0.540 | 0.530 | 0.543 | 0.566 | 0.56 |
| MLP 512→256, lr 1e-3 | 0.548 | 0.529 | 0.546 | 0.579 | 0.55 |

The embedding logistic-regression baseline is the best model on validation and test. The MLP was deployed because:

1. its 128-d penultimate layer is the representation used by the DNA similarity mode;
2. the project's purpose is to demonstrate a complete PyTorch training/export/serving path;
3. the difference is small (0.529 vs 0.558 test macro-F1) and is reported openly rather than hidden.

This is not a claim that the neural model is superior. A production system with accuracy as the only goal would start with the simpler baseline.

### Retrieval proxy

For every labelled test book, retrieve the top-5 catalogue neighbours and check whether each shares at least one dataset label. This is a proxy metric, not ground truth: genre labels are coarse, so a good recommendation can legitimately share no label.

| Representation | Top-5 label agreement | Top-5 mean Jaccard | Top-5 label coverage |
|---|---:|---:|---:|
| Semantic (MiniLM) | 0.560 | 0.368 | 0.908 |
| Learned DNA (128-d) | 0.554 | 0.359 | 0.759 |
| Hybrid 50/50 | 0.603 | 0.409 | 0.890 |
| **Hybrid 75/25 (deployed)** | **0.586** | **0.393** | 0.890 |
| Hybrid with centred DNA | 0.610 | 0.413 | 0.866 |

The deployed 75/25 blend improves agreement over either individual space. A 50/50 blend and a centred-DNA variant score slightly higher, but both changes are within noise on 126 test books and the deployed weighting was fixed before this comparison. They remain documented alternatives rather than being retrofitted after seeing test results.

### Uncertainty

The test set is small (126 books). A difference of a few points in macro-F1 is well within sampling noise. No confidence intervals or bootstrap estimates are reported yet; this is a known gap. Treat the ranking of near-tied models as inconclusive.

## Failure modes

- **Label noise.** *Alice Adams* receives `fantasy` because the source lists "Fantasy". *The Hunger Games* receives `historical` through "Alternate history". *Wuthering Heights* receives `horror` through "Gothic fiction". *The Unknown Ajax* receives `mystery_crime` through a "Mystery" tag. The model can learn and reproduce these errors.
- **Genre conflation.** Gothic fiction maps to horror; alternate history maps to historical. Both are defensible taxonomy choices but surprising to readers.
- **Truncation.** Only the first 1,200 characters are encoded. A crucial twist or late-book genre signal may be missing.
- **Rare labels.** Dystopian and adventure have the lowest F1. Their support is small and they overlap with science fiction and fantasy.
- **Threshold sensitivity.** A single global threshold favours recall for some labels and precision for others. Per-label thresholds were not used because the validation set is small.
- **Out-of-domain text.** Contemporary blurbs, non-fiction, poetry, and non-English text are outside the training distribution.
- **Similarity is not quality.** A high cosine score means "similar representation", not "good recommendation". The system does not model diversity, novelty, or reader taste.
- **Scores are not calibrated.** Sigmoid outputs and cosine scores should not be read as probabilities of correctness.

## Fairness, bias, and ethics

- The catalogue is built from English Wikipedia and Freebase metadata. It skews toward older, Western, traditionally published literary canon.
- Genre labels reflect a particular metadata source, not an authoritative or inclusive taxonomy. Underrepresented genres and non-Western traditions are likely under-served.
- No author demographics are available, so subgroup performance cannot be measured. Do not use this model for decisions about people or manuscripts.
- The API stores no user text and makes no third-party inference calls. The only external download is the public MiniLM encoder weights, cached locally.
- The dataset text is CC BY-SA; any redistribution of descriptions must preserve attribution and share-alike terms.
- The model is small and CPU-only: training the deployed run took about one second, and the full experiment matrix about twelve seconds. Environmental cost is negligible at this scale.

## Reproducibility

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt

python -m ml.prepare_data
python -m ml.embed
python -m ml.experiments
python -m pytest -q
```

The committed `models/artifacts/book_dna.pt`, `books.json`, embeddings, labels, and metadata are the exact bundle used by the API. `data/raw/` and `data/processed/` are git-ignored but regenerated by the commands above. Random seeds are fixed in `ml/config.py` (`SEED = 42`).

## Citation and attribution

- Dataset: CMU Book Summary Dataset, David Bamman, Carnegie Mellon University. <http://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz>
- Encoder: `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face / Sentence Transformers).
- This model card follows the spirit of the Model Cards for Model Reporting format (Mitchell et al., 2019), without claiming external validation.
