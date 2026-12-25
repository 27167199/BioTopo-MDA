# BioTopo-MDA

Reference implementation of **BioTopo-MDA** (decoupled topological,
collaborative and biological fusion for miRNA–drug association prediction),
the model used for all runs in the accompanying manuscript. Release `v1.0.0`;
Python package `biotopo_mda`; datasets MiDrug, MDR and MDS.

## Quick start

Tested with Python 3.8, PyTorch 1.13.1+cu117, PyTorch Geometric 2.6.1,
NumPy 1.24.4, SciPy 1.10.1 and scikit-learn 1.3.2 (see `requirements.txt`).

```bash
pip install -r requirements.txt

# one run
python run.py --dataset MiDrug --fold 0 --seed 42 --device cuda:0
python run.py --dataset MDR --fold 3 --seed 42 --device cuda:1

# the 13 manuscript runs (MiDrug seeds 42/43/44; MDR/MDS folds 0-4, seed 42)
python launch.py

# optional release check (hashes + model forward pass)
python verify_release.py --device cpu
```

`run.py` writes `{tag}_predictions.npz`, `{tag}_curves.json`, `{tag}.pt` and
`{tag}.json` to `results/` (default tag `BioTopo-MDA`). `launch.py` resumes
completed jobs and records failures in `failures.json`.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── run.py                 # one training/evaluation run
├── launch.py              # fixed 13-job launcher (2 GPUs)
├── verify_release.py      # bundled-data and forward-pass check
├── biotopo_mda/           # model package
│   ├── __init__.py
│   ├── config.py          # fixed configuration
│   ├── data.py            # frozen data loading and graph construction
│   ├── encoder.py         # two-layer heterogeneous graph encoder
│   ├── pair_channels.py   # SP-RNCN pools and MC-EASE scores
│   ├── normalize.py       # pair-channel normalisation
│   ├── losses.py          # training objectives
│   ├── biobridge.py       # BioBridge features and prior-operator loading
│   ├── model.py           # fusion head and residual calibration
│   ├── adapter.py         # data/model assembly and training helpers
│   ├── engine.py          # training loop, metrics and checkpoint selection
│   └── mechanisms.py, ortho.py, ot.py, pretraining.py  # optional helpers
└── data/
    ├── MiDrug_graph.pt
    ├── MiDrug_fold0.npz
    ├── MDR_graph.pt
    ├── MDR_fold0.npz ... MDR_fold4.npz
    ├── MDS_graph.pt
    ├── MDS_fold0.npz ... MDS_fold4.npz
    ├── SHA256SUMS
    └── biobridge/
        ├── biobridge_ops_MiDrug.npz
        ├── biobridge_ops_MDR.npz
        └── biobridge_ops_MDS.npz
```

`results/`, `logs/`, `failures.json` and `__pycache__/` are generated at run
time. `SOURCE_PROVENANCE.json` records the source snapshot and per-file hashes.

## Model

BioTopo-MDA combines a two-layer heterogeneous graph encoder with three
complementary modules. The encoder follows the two-layer `GeneralConv`
architecture (hidden width 256, relation-mean aggregation, leaky ReLU 0.1).
The three modules are:

- **SP-RNCN**: pools intermediate-node states along query-excluded simple paths
  in four channels (`co`, `knn`, `dknn`), each projected from 256 to 64
  dimensions (256 path features total).
- **MC-EASE**: masked-cell EASE collaborative scores on both sides for
  `lambda = 10` and `50`, followed by batch normalization and a two-layer MLP
  producing 256 collaborative features.
- **BioBridge**: a 16-dimensional query-excluded biological prior
  representation (4 direct mechanistic gene/pathway summaries plus 12
  zero-diagonal biological kernel-diffusion features), standardized on training
  pairs and passed through a zero-initialized residual head.

The topological fusion head takes 1024 features (`endpoint 512 | path 256 |
EASE 256`) through `1024 -> 512 -> 256 -> 1`. The BioBridge residual head
contributes an additional calibrated logit:
`sigmoid(topological_logit + biobridge_logit)`. Training uses RMSprop
(`alpha = 0.99`), BCE loss, full-batch updates and 300 epochs; the main network
uses learning rate `1e-4` and the BioBridge residual head uses `3e-3`. The
checkpoint is selected by validation AUC and the test set is scored once.

## Data and protocol

| Dataset | Split | Graph |
|---|---|---|
| MiDrug | released train/valid/test, seeds 42/43/44 | released features + lncRNA auxiliary relations |
| MDR | outer 5-fold, seed 42; 10% of training for validation | 80-d 2+3-mer miRNA, ChemBERTa-zinc 768-d drug, cosine kNN(10) |
| MDS | same as MDR | same as MDS |

The raw data are too large to include in this repository; to request the raw data, please contact yancheng01@hnucm.edu.cn.

## Expected results

Mean +/- sample SD over the fixed runs:

| Dataset | Runs | AUC | AP (AUPR) |
|---|---|---|---|
| MiDrug | 3 seeds | 0.9577 +/- 0.0006 | 0.9211 +/- 0.0014 |
| MDR | 5 folds | 0.9417 +/- 0.0063 | 0.9362 +/- 0.0096 |
| MDS | 5 folds | 0.9453 +/- 0.0070 | 0.9436 +/- 0.0064 |

GPU sparse operators are not fully deterministic; repeated runs vary by about
`1e-4` in AUC. Test data are never used for selection.
