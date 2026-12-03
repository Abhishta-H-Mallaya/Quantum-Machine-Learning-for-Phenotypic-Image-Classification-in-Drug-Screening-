# Quantum-Classical Phenotypic Image Classification for Drug Screening

This project explores classification of drug mechanisms of action (MoA) from BBBC021 fluorescence microscopy images. It includes image/channel encoding, classical transfer-learning experiments, and Qiskit-based quantum feature extraction combined with a trainable PyTorch classifier.

## Hybrid quantum-classical experiments

The notebooks [`rxry_multiseed_hybrid_quantum.ipynb`](rxry_multiseed_hybrid_quantum.ipynb) and [`rz_multiseed_hybrid_quantum.ipynb`](rz_multiseed_hybrid_quantum.ipynb) compare RX/RY and RZ circuit measurement features. Each recorded experiment uses 3 random seeds and 5 stratified folds (15 runs), early stopping, per-epoch resumable checkpoints, and accuracy/confusion-matrix summaries.

| Circuit measurements | Mean accuracy across 15 seed-fold runs | Standard deviation across runs | Run range |
| --- | ---: | ---: | ---: |
| RX/RY | 80.97% | 5.73 percentage points | 68.75–87.50% |
| RZ | 73.06% | 6.12 percentage points | 60.42–83.33% |

Per-fold results are in [`results/rxry_all_accuracies.csv`](results/rxry_all_accuracies.csv) and [`results/rz_all_accuracies.csv`](results/rz_all_accuracies.csv). These are the recorded **image-level validation results**, not independent test-set results. The notebooks now report compound overlap in each fold because image-level stratification can place images from the same compound in both training and validation.

The current encoded subset contains 240 samples from only four distinct compounds (one per MoA class). That is not enough compound diversity for a meaningful five-fold compound-held-out evaluation across all classes. Expand the dataset to include more compounds per class before claiming performance on unseen compounds.

### What is trained

The experiments encode DAPI, tubulin, and actin channels into quantum circuits, apply randomly initialized variational circuit layers, measure Pauli expectation features with Qiskit Aer, and fuse those features with classical image descriptors. The circuit parameters are detached from PyTorch's automatic differentiation; therefore, the recorded runs train the classical fusion network, while the variational circuit parameters remain fixed for each run. These results do **not** demonstrate gradient-trained quantum parameters.

## Run the training notebooks

1. Install Python dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Generate or obtain the encoded data folders. Each folder must contain `metadata_with_encoded.xlsx` and its referenced `*_encoded.pkl` files. The expected folder names are `OUTPUT_40111`, `OUTPUT_40115`, and `OUTPUT_40119`.
3. Set `BBBC021_DATA_ROOT` to the directory containing those three folders. For example, in PowerShell:

   ```powershell
   $env:BBBC021_DATA_ROOT = "C:\path\to\encoded-data"
   ```

   If unset, the notebooks look for the three folders in the current working directory.
4. Open either notebook in Jupyter and run its cells. Checkpoints and generated accuracy CSV files are written alongside the notebook.

The full microscopy images, generated pickle files, Excel metadata, checkpoints, and notebook execution outputs are intentionally not committed. See [`.gitignore`](.gitignore).

## Existing experiments

- [`train_qca_vit.py`](train_qca_vit.py) and [`training_qca_resnet.py`](training_qca_resnet.py): classical transfer-learning training pipelines.
- [`week10_set_1.ipynb`](week10_set_1.ipynb): image cropping and circuit-based encoding prototype.

## Dataset

The project uses the BBBC021 image set. See the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC021) for dataset details and usage terms.
