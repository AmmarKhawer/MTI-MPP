# MTI: Selective Prediction via Margin Trajectory Instability

Code for the manuscript **"Selective Prediction via Margin Trajectory Instability for Molecular Property Prediction"** (Khawer, Qureshi, Wang), currently in preparation.

**Margin Trajectory Instability (MTI)** is a post-hoc, label-free reliability score for selective prediction. It ranks test molecules by how much their signed decision margin moves across fine-tuning checkpoints relative to the final checkpoint. Low-MTI molecules are retained, and the rest are abstained on. MTI never changes the classifier's prediction. It only decides which predictions to keep.

> **Naming note:** in the notebooks, MTI appears as **Soft-SPTD** (also spelled *Soft-STPD*). It is the continuous, margin-based counterpart of *Hard-SPTD* (Selective Prediction via Training Dynamics, Rabanser et al.), which counts discrete checkpoint label disagreements. The weighting exponent ρ in the paper is the variable `k` / `K_LATE_WEIGHT` in the code.

---

## Method in brief

For a test molecule *i* and checkpoint *t* ∈ {1…T}, with class logits `z_{t,i,0}` and `z_{t,i,1}`:

```
d_{t,i}  = z_{t,i,1} − z_{t,i,0}                  # signed decision margin
δ_{t,i}  = | d_{t,i} − d_{T,i} |                   # terminal-referenced deviation
MTI_i    = Σ_t (t/T)^ρ · δ_{t,i}                   # late-weighted instability
```

Samples are sorted by ascending MTI. At coverage *c*, the lowest-MTI ⌈cN⌉ samples keep their terminal prediction `ŷ = 1[d_T > 0]`. Everything else is abstained on.

A minimal NumPy implementation (equivalent to `compute_g_soft` in the notebooks):

```python
import numpy as np

def mti(logits_stack, rho=2):
    """logits_stack: (T, N, 2) array of checkpoint logits. Returns (scores, final_labels)."""
    T = logits_stack.shape[0]
    d = logits_stack[:, :, 1] - logits_stack[:, :, 0]      # (T, N) signed margins
    d_T = d[-1]
    w = (np.arange(1, T + 1) / T) ** rho                    # late-stage weights
    scores = (w[:, None] * np.abs(d - d_T[None, :])).sum(axis=0)
    return scores, (d_T > 0).astype(int)

scores, y_hat = mti(logits_stack, rho=2)
order = np.argsort(scores, kind="stable")                   # most stable first
retained = order[: int(np.ceil(0.3 * len(order)))]          # 30% coverage
```

---

## Repository contents

| File | Purpose |
|---|---|
| `molnet_dataloader.py` | Loads MoleculeNet datasets (Tox21, ClinTox, HIV, BBBP, …) through DeepChem with scaffold splits and returns `text` / `labels` DataFrames for ChemBERTa. |
| `util.ipynb` | Shared helpers: `ToxicityDataset`, `get_model_tokenizer` (offline-first HF loading), `collect_epoch_logits` (one evaluation pass to produce a checkpoint snapshot), `eval_with_metrics`, `save_checkpoint`, `build_order`, `compute_g_from_logits_stack` (Hard-SPTD), plus the EMA-slope score `g_ema_slope_logits`. |
| `mti_tox21.ipynb` | Tox21 (default endpoint `SR-p53`) analysis: Hard-SPTD vs. MTI (Soft-SPTD) vs. MSP, sweep over `k`, and positive-retention diagnostics (PRR, CPR, PEF, NRR). |
| `mti_-_HIV.ipynb` | HIV analysis plus the same pipeline for ClinTox (`CT_TOX`) in its second half. Also contains exploratory variants (see below). |
| `mti_-bbbp.ipynb` | BBBP (`p_np`) analysis. |

Notebooks import each other through [`nbimporter`](https://pypi.org/project/nbimporter/) (`from util import *`), so `util.ipynb` must sit next to them.

### Pipeline

```
fine-tune ChemBERTa ─► save per-epoch test logits (T × N × 2) as .npy snapshots
                                   │
                                   ▼
            compute MTI / Hard-SPTD / MSP rankings   (notebooks)
                                   │
                                   ▼
   selective risk, selective ROC-AUC, selective PR-AUC at 10–100% coverage
   + positive-retention metrics (PRR, CPR, PEF), AURC, class-aware metrics
```

---

## Setup

```bash
git clone https://github.com/AmmarKhawer/MTI-MPP.git
cd MTI-MPP

python -m venv .venv && source .venv/bin/activate
pip install torch transformers numpy pandas scipy scikit-learn tqdm \
            deepchem rdkit simpletransformers nbimporter jupyter
```

The pretrained encoder is `DeepChem/ChemBERTa-10M-MTR`. `get_model_tokenizer(...)` loads it from `./hf_models/ChemBERTa-10M-MTR` if present and otherwise downloads it once and caches it there.

## Usage

**1. Produce checkpoint snapshots.** Fine-tune ChemBERTa (paper setting: 20 epochs, AdamW, lr 1e-5, batch size 16, `max_len=128`). After each epoch, evaluate the **test set** with `collect_epoch_logits(model, test_loader, device)` and save the `(N, 2)` result as one `.npy` file. Use zero-padded file names so that `sorted()` keeps chronological order, for example `epoch_01.npy … epoch_20.npy`.

**2. Point the notebooks at your snapshots.** Each notebook reads snapshots from `SNAPSHOT_DIR`, which is currently a hard-coded Windows path. Edit it to your own location:

```python
dataset_name = "hiv"
SNAPSHOT_DIR = f"./{dataset_name}_checkpoints/snapshots"   # folder of epoch_XX.npy files
```

**3. Run a notebook** (`mti_tox21.ipynb`, `mti_-_HIV.ipynb`, or `mti_-bbbp.ipynb`) from top to bottom. The main outputs are:

- `table_soft`, `table_hard`, `table_msp`: risk, selective ROC-AUC and selective PR-AUC at 10%, 20%, …, 100% coverage
- a sweep over the late-weighting exponent `k` (ρ in the paper)
- positive-retention tables in the Tox21 notebook (PRR, CPR, PEF)
- AURC, Spearman correlation with MSP, and accepted-set (Jaccard) overlap in the HIV notebook

To run other Tox21 endpoints (NR-AR, SR-HSE, NR-AhR), change `tasks_wanted` in `load_molnet_dataset("tox21", tasks_wanted=[...])` and `dataset_name` in the snapshot path. Commented examples are in the notebooks.

## Metrics

- **Selective risk:** classification error on the retained subset.
- **Selective PR-AUC (primary) and ROC-AUC:** computed on the retained subset using the terminal positive-class probability. They are reported as undefined (`NaN`) when the retained subset contains a single class.
- **Positive-retention diagnostics:** PRR (fraction of all positives retained), CPR (positives retained *and* correctly predicted), PEF (enrichment of positives in the retained set relative to the base rate), NRR (fraction of negatives retained).
- **AURC:** mean selective risk over the risk-coverage curve.

These diagnostics help separate *better within-subset ranking* from *simply retaining more positives*, which is a distinction the paper's Limitations section raises.

## Exploratory variants in the notebooks

The notebooks also include experiments that are **not part of the proposed method** in the paper:

- `compute_g_soft_prob`: probability-space variant (deviation of `p(positive)` instead of the logit margin)
- `compute_g_soft_hybrid`: MTI blended with normalized prediction entropy
- "Variant C" / `compute_g_soft_adaptive_hybrid`: a max-margin-distance score, selected automatically by predicted class balance
- `g_ema_slope_logits` (in `util.ipynb`): an EMA-based step-size score



## Citation

The accompanying paper has not been published yet. A citation entry will be added here once it is available. Until then, you can refer to this repository:

```bibtex
@misc{khawer_mti_code,
  title  = {MTI: Selective Prediction via Margin Trajectory Instability},
  author = {Khawer, Ammar and Qureshi, Rizwan and Wang, Debby D.},
  note   = {Code repository. Associated manuscript in preparation},
  url    = {https://github.com/AmmarKhawer/MTI-MPP}
}
```

This code builds on MoleculeNet (Wu et al., 2018), ChemBERTa (Chithrananda et al., 2020), and Selective Prediction via Training Dynamics (Rabanser et al., 2025). Please cite those works as well.

## License

Add a license before making the repository public (MIT is a common choice for research code), then replace this line with its name.

## Contact

Debby D. Wang (corresponding author), Hong Kong Metropolitan University: dwang@hkmu.edu.hk
