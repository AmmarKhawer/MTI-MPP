# MTI-MPP: Margin Trajectory Instability for Selective Molecular Property Prediction

> **Status: manuscript under submission.** This repository accompanies an unpublished manuscript and is provided so that reviewers and readers can inspect and reproduce the reported experiments. This README will be updated with the final reference and an archived DOI if the paper is accepted.

Code accompanying the manuscript **"Selective Prediction via Margin Trajectory Instability for Reliable Molecular Property Prediction"** (Khawer, Qureshi, Wang; Hong Kong Metropolitan University).

**Margin Trajectory Instability (MTI)** is a post-hoc, label-free score for selective prediction. It ranks test compounds by how far their signed decision margin drifts from its terminal value across fine-tuning checkpoints. Compounds with the lowest MTI are retained; the rest are abstained on. The terminal model's prediction is never modified.

The code fine-tunes ChemBERTa, saves per-epoch test/validation logits ("snapshots"), computes MTI, and compares it with four baselines (MSP, SPTD, MC Dropout, SAT) on six imbalanced endpoints.

---

## Method in brief

For molecule *i* and checkpoint *t* ∈ {1, …, T} (T = 20 epochs), the signed margin is

$$d_{t,i} = z_{t,i,1} - z_{t,i,0}$$

where *z* are the pre-softmax logits. MTI is the late-weighted sum of terminal-referenced deviations:

$$\mathrm{MTI}_i = \sum_{t=1}^{T} \left(\frac{t}{T}\right)^{\rho} \left| d_{t,i} - d_{T,i} \right|, \qquad \rho \ge 0$$

- Lower MTI means a more stable trajectory and higher priority to retain.
- At coverage *c*, the lowest-MTI fraction of compounds is accepted. No test labels are used for scoring or ranking.
- The exponent ρ is called `k` in the code and in the tables/figures of the paper.

The core implementation is `compute_g_soft` ("soft-SPTD") in the `mti_*.ipynb` evaluation notebooks (vectorised: `margins = z[:, :, 1] - z[:, :, 0]`, `diff = |margins - margins[-1]|`, `g = Σ_t ((t/T)^k) · diff_t`).

---

## Repository layout

| File | Purpose |
|---|---|
| `molnet_dataloader.py` | MoleculeNet loader (DeepChem, scaffold split) returning `text`/`labels` dataframes. |
| `util.ipynb` | Shared helpers: `ToxicityDataset`, `eval_with_metrics`, `collect_epoch_logits`. Imported by the training notebooks via `nbimporter`. |
| `tox21_saving_snapshots.ipynb` | Fine-tunes ChemBERTa on Tox21 endpoints, 5 seeds, saves per-epoch weights and validation/test logits. |
| `clintox__saving_snapshots.ipynb` | Same for ClinTox `CT_TOX` (output root `mti_corrected_clintox_runs`). |
| `hiv_training__saving_snapshots.ipynb` | Same for `HIV_active` (3 seeds). Also contains snapshot-recovery cells for interrupted runs. |
| `mti_tox21_SR-p53_observed_only_excel.ipynb`, `mti_tox21_NR-AR_…`, `mti_tox21_SR-HSE_…`, `mti_tox21_NR-AHR_…` | MTI, SPTD and MSP coverage evaluation per Tox21 endpoint, with an Excel export. Evaluation uses observed labels only. |
| `mti_clintox_noninverted_separate_tables.ipynb` | MTI, SPTD, MSP evaluation for ClinTox. |
| `mti_hiv.ipynb` | MTI, SPTD, MSP evaluation for HIV. |
| `MC_Dropout_MI_observed_only.ipynb` | MC Dropout (mutual information) baseline; one endpoint per run. |
| `SAT_multiseed_observed_only.ipynb`, `SAT_multiseed_TOX21_ENDPOINTS.ipynb` | Self-Adaptive Training baseline (separate fine-tuning) followed by MSP selection. |
| `Run_All_Tox21_SAT.ipynb` | Papermill driver that runs the SAT notebook over the Tox21 endpoints. |

---

## Setup

Python 3.10 was used. Main dependencies:

```
torch  transformers  deepchem  rdkit  scikit-learn
numpy  pandas  openpyxl  tqdm  nbimporter  papermill  jupyter
```

```bash
git clone https://github.com/AmmarKhawer/MTI-MPP.git
cd MTI-MPP
pip install torch transformers deepchem rdkit scikit-learn numpy pandas openpyxl tqdm nbimporter papermill jupyter
```

> A GPU is strongly recommended. Training is 20 epochs × (5 seeds × endpoints). Exact package versions are pinned in `requirements.txt` in the `v1.0-submission` release; use those versions to reproduce the reported results.

Keep `util.ipynb` and `molnet_dataloader.py` in the same directory as the training notebooks. The pretrained model `DeepChem/ChemBERTa-10M-MTR` is downloaded from the Hugging Face Hub on first use. DeepChem downloads MoleculeNet data on first use (`reload=False`).

---

## Reproducing the experiments

### 1. Fine-tune and save checkpoints/snapshots

Run the training notebook for each dataset:

- `tox21_saving_snapshots.ipynb` (SR-p53, NR-AR, SR-HSE, NR-AhR; seeds 42, 123, 2024, 3407, 777)
- `clintox__saving_snapshots.ipynb` (CT_TOX; same 5 seeds)
- `hiv_training__saving_snapshots.ipynb` (HIV_active; seeds 42, 123, 2024)

Fine-tuning settings (from the notebooks): `DeepChem/ChemBERTa-10M-MTR`, AdamW, learning rate 1e-5, training batch size 16, evaluation batch size 32, max sequence length 128, 20 epochs, scaffold split. Seeds fix Python/NumPy/PyTorch RNGs and enable deterministic cuDNN.

Each completed run writes:

```
<ROOT>/<dataset>/<endpoint>/seed_<s>/
├── train_samples.csv, validation_samples.csv, test_samples.csv   # saved sample order (text, labels)
├── weights_epoch-001.pt … weights_epoch-020.pt
├── validation_snapshots/epoch_001.npy … epoch_020.npy            # (N_val, 2) logits
├── snapshots/epoch_001.npy … epoch_020.npy                       # (N_test, 2) logits
├── test_logits_stack.npy                                         # (20, N_test, 2)
├── epoch_metrics.csv, test_epoch_metrics_posthoc.csv, summary.json
├── best_weights.pt, best_checkpoint.pt, terminal_weights.pt
└── COMPLETE
```

`<ROOT>` is `mti_original_loader_runs` (Tox21, HIV) or `mti_corrected_clintox_runs` (ClinTox). Completed seeds are skipped on re-run. An incomplete run folder must be moved aside before restarting. Test logits are generated only after training finishes. The deployed prediction always comes from the terminal (epoch 20) checkpoint.

### 2. Evaluate MTI, SPTD and MSP

Run the matching `mti_*.ipynb` notebook. Each notebook:

1. Loads the saved samples and logit stacks (T = 20) and checks shapes, binary labels, finiteness and identical splits across seeds.
2. Recreates the DeepChem scaffold split only to obtain verified observed-label masks, and refuses to proceed on any SMILES-order or label mismatch.
3. Scores each compound with MTI (`compute_g_soft`), hard SPTD (`compute_g_from_logits_stack`) and MSP (`argsort(1 - max softmax)`), for weighting exponents `k` ∈ {1, …, 6} (MSP has no `k`).
4. Evaluates retained subsets at coverages 10%–100% (steps of 10%).
5. Selects `k` on the **validation** split (minimum mean AURC) and reports test results. `FIXED_K = 2` is also reported separately.
6. Exports an Excel workbook with sheets per method, AURC, weight selection, individual seeds and a dataset summary. A consolidated single-sheet export is produced at the end of the Tox21 notebooks.

Set `DISPLAY_SEED = None` for mean ± SD across seeds, or a seed value for a single-run table.

### 3. Run the baselines

- **MC Dropout (MI):** open `MC_Dropout_MI_observed_only.ipynb`, set `DATASET`/`ENDPOINT` (and `SEEDS`) in the configuration cell, then restart and run all. Predictions come from the saved epoch-20 deterministic logits. 30 stochastic passes (`M = 30`, `MC_SEED = 42`) with only `nn.Dropout` modules active are used for ranking by mutual information. Stochastic outputs are cached with checksums.
- **SAT:** `SAT_multiseed_observed_only.ipynb` fine-tunes separately from the pretrained model (5 warm-up epochs, momentum 0.9, same learning rate and batch sizes) and ranks by MSP. Set `DATASET`/`ENDPOINT` in the config cell. `Run_All_Tox21_SAT.ipynb` runs the Tox21 endpoints sequentially via papermill. Outputs go to `sat_multiseed_runs/<dataset>/<endpoint>/`.

---

## Large files and data availability

Model weights (`*.pt`), per-epoch logit arrays (`*.npy`), caches and Excel outputs are **not tracked in this repository** (see `.gitignore`). They are regenerated by running the notebooks above. The saved logit stacks and result workbooks underlying the manuscript tables will be shared as a separate archive (for example on Zenodo) linked here once available.

The benchmark datasets (Tox21, ClinTox, HIV) are public and are downloaded via DeepChem / MoleculeNet; no data are redistributed in this repository.

---

## Evaluation metrics

All class-specific metrics treat original label 1 as the positive class. Coverage uses the first `max(1, ⌊c·n⌋)` compounds in ranked order.

| Metric | Definition |
|---|---|
| Selective risk | Error rate of terminal predictions on the retained subset. |
| Selective AP (AUPRC) / AUROC | Computed on terminal P(class 1) in the retained subset. **Undefined (NaN, never 0) if the subset has a single class.** |
| PRR | Retained actual positives ÷ all actual positives. |
| CPR | Retained *correctly predicted* positives ÷ all actual positives. |
| PEF | Retained positive prevalence ÷ full-set prevalence. |
| NRR | Retained actual negatives ÷ all actual negatives. |
| AURC | Mean risk over all non-empty prefixes of the ranking. |

---

## Datasets

MoleculeNet (via DeepChem), scaffold split, one binary task per run:

| Dataset | Endpoint | Test compounds | Test positives | Seeds |
|---|---|---|---|---|
| Tox21 | SR-p53 | 630 | 72 | 5 |
| Tox21 | NR-AR | 715 | 27 | 5 |
| Tox21 | SR-HSE | 572 | 47 | 5 |
| Tox21 | NR-AhR | 629 | 92 | 5 |
| ClinTox | CT_TOX | 148 | 10 | 5 |
| HIV | HIV_active | 4,112 | 130 | 3 |

Counts are the observed-label evaluation populations reported in the manuscript. MC Dropout uses 3 seeds on Tox21 and HIV.

---

## Notes and limitations

- **Missing Tox21 labels in training.** The original DeepChem loader discards missing-label masks, so unmeasured Tox21 labels were encoded as negatives during fine-tuning. Validation and test evaluation is restricted to experimentally observed labels. Masked-label training is future work.
- **Single backbone and split.** All experiments use `ChemBERTa-10M-MTR` with fixed scaffold splits.
- **Cost.** MTI needs logits from all T checkpoints for every test compound (storage and inference overhead versus single-checkpoint methods).
- **Tradeoff.** MTI increases positive retention but is generally accompanied by higher selective classification risk. It is intended for screening settings where preserving rare positives matters, not as a risk-minimising selector.

---

## Citation

The manuscript is under submission, so there is no final reference yet. Until it is published, please cite the repository release:

```bibtex
@misc{khawer_mti_mpp,
  title        = {MTI-MPP: Margin Trajectory Instability for Selective Molecular Property Prediction},
  author       = {Khawer, Muhammad Ammar and Qureshi, Rizwan and Wang, Debby D.},
  howpublished = {\url{https://github.com/AmmarKhawer/MTI-MPP}},
  note         = {Code for a manuscript under review; release v1.0-submission}
}
```

This section will be replaced with the published article reference and an archived DOI upon acceptance.

## Contact

Corresponding author: Debby D. Wang (dwang@hkmu.edu.hk)

## License

See the `LICENSE` file. <!-- TODO: add a license (e.g., MIT or Apache-2.0) before making the repository public. -->
