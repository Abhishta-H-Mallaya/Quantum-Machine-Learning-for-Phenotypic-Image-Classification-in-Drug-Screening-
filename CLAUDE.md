# CLAUDE.md

## Project
Hybrid quantum-classical classification of drug mechanism of action (MoA)
on BBBC021 fluorescence microscopy images. Qiskit circuits extract Pauli
expectation features; a PyTorch classifier trains on them fused with
classical image descriptors.

## Ground rules
- Never write a result number (accuracy, std, range) into a README,
  notebook text or paper unless it comes from the CSVs in `results/`
  or from output you actually ran.
- Be precise about what is trained: variational circuit parameters are
  detached from autograd and fixed per run. Only the classical fusion
  network trains. Do not describe the circuits as "trained" or imply
  gradient-trained quantum parameters.
- Always state the evaluation scope: 240 samples, 4 compounds,
  image-level validation. Do not claim generalisation to new compounds.

## Repo conventions
- No datasets, pickles, Excel metadata, checkpoints or executed notebook
  outputs in git (see .gitignore).
- No machine-specific paths. Data root comes from the BBBC021_DATA_ROOT
  environment variable; fall back to the current working directory.
- Clear notebook outputs before committing.
- Expected data folders: OUTPUT_40111, OUTPUT_40115, OUTPUT_40119, each
  with metadata_with_encoded.xlsx and its *_encoded.pkl files.

## Experiments
- RX/RY and RZ notebooks: 3 seeds x 5 stratified folds (15 runs each),
  early stopping, per-epoch resumable checkpoints.
- Per-fold accuracies go to results/rxry_all_accuracies.csv and
  results/rz_all_accuracies.csv.
- Keep seeds and fold splits identical across RX/RY and RZ so the
  comparison is fair.

## Commands
- Install: python -m pip install -r requirements.txt
- Run: open rxry_multiseed_hybrid_quantum.ipynb or
  rz_multiseed_hybrid_quantum.ipynb in Jupyter and run all cells.
