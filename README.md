# Dysarthria Severity Classification using Deep Learning

Cross-dataset dysarthria speech detection and severity classification benchmarked across **UA Speech** and **TORGO** datasets using MFCC and spectral audio features.

## Key Engineering Insight
Evaluated **Leave-One-Speaker-Out (LOSO)** cross-speaker generalization against standard random splits to expose speaker-leakage inflation:
- **Hybrid CNN + LSTM / CNN-BiLSTM-Attention:** **64% LOSO accuracy** (strongest cross-speaker generalization) vs. a misleadingly high **99% random-split accuracy**.
- Benchmarked **ANN**, **1D/2D CNN**, and **CNN+LSTM** architectures under identical preprocessing pipelines.

## Repository Structure
- `dataset_uaspeech.py` — UA Speech dataset loader and speaker-disjoint split handling
- `dataset_torgo.py` — TORGO dataset loader for cross-dataset validation
- `feature_extraction.py` — MFCC & spectral feature extraction pipeline
- `train_cross_dataset.py` — Model training and LOSO evaluation script

## Tech Stack
`Python` · `Deep Learning (ANN, CNN, LSTM)` · `Audio Signal Processing (MFCC)`
