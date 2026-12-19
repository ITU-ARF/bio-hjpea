# Bio-HJEPA — Experiment 1 Codebase

Remote-ready PyTorch codebase for Experiment 1 from [Bio_HJEPA_Literature_Review.md](Bio_HJEPA_Literature_Review.md):

> **Research question:** Does a biologically structured hierarchy of action-conditioned latent transitions (`gene → pathway → cell`) improve out-of-distribution cellular perturbation prediction compared with capacity-matched flat and randomly structured hierarchies?

## Repository Layout

```text
Bio-HJEPA/
├── Bio_HJEPA_Literature_Review.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── exp1_tahoe_subset.yaml       # Full Experiment 1 config (Tahoe-100M pseudobulk)
│   └── exp1_smoke_synthetic.yaml    # Fast synthetic end-to-end smoke test (<60s)
├── notebooks/
│   └── run_exp1_colab.ipynb         # Turnkey Google Colab Pro runner (Drive + L4 workflow)
├── scripts/
│   ├── prepare_tahoe_pseudobulk.py  # Streams Tahoe-100M -> cached well-level pseudobulk bundle
│   ├── run_experiment1.py           # Main Experiment 1 runner (all models, splits, seeds, --resume)
│   ├── verify_pipeline.py           # Unit + integration verification suite
│   └── run_remote_exp1.sh           # Turnkey Linux/CUDA remote execution script
└── src/bio_hjepa/
    ├── data/                        # Chemistry, Reactome/GO GMT, Tahoe-100M streaming, synthetic, splits
    ├── models/                      # Baselines, FlatJEPA, BioHJEPA (2/3-level, bio/random, ablations)
    ├── training/                    # AMP, cosine LR/EMA, early stopping, post-hoc Ridge readout
    ├── evaluation/                  # Observable-space delta/DEG/pathway/retrieval metrics + bootstrap CIs
    └── utils/                       # Deterministic seeding, YAML/JSON I/O, parameter counting
```

## Google Colab Pro Setup

Use [notebooks/run_exp1_colab.ipynb](notebooks/run_exp1_colab.ipynb) with a two-runtime workflow to conserve compute units:

1. Upload the `Bio-HJEPA` folder to Google Drive at `MyDrive/Bio-HJEPA` (or set `GIT_REPO_URL` inside Cell 2).
2. Open `notebooks/run_exp1_colab.ipynb` in Colab Pro with **CPU + High-RAM** (`Runtime -> Change runtime type -> None + High-RAM`). Run Cells 1–6 to verify the pipeline and cache the Tahoe-100M pseudobulk bundle + Reactome pathways onto Drive.
3. Switch to **L4 GPU + High-RAM**, re-run Cells 1–3, and run Cell 7 (`run_experiment1.py --resume`). Results are saved persistently to `MyDrive/Bio-HJEPA/results/exp1_tahoe/`.

## Quick Start on Remote Machine (Linux/CUDA)

### 1. Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

### 2. Verify the entire pipeline (<60 seconds, CPU or GPU)

Run this first before downloading Tahoe-100M. It checks Tahoe drug/dose parsing, RDKit fingerprints & Bemis-Murcko scaffolds, zero-leakage assertions on all 3 split regimes, exact mathematical isomorphism between `M_bio` and `M_rand` (row sums, gene degree distribution, and overlap eigenvalue spectrum), parameter-count matching, gradient/EMA finiteness across every model/ablation, and runs a full synthetic Experiment 1 smoke test.

```bash
python3 scripts/verify_pipeline.py
```

### 3. Prepare the Tahoe-100M pseudobulk bundle

By default, `configs/exp1_tahoe_subset.yaml` streams `plate1`–`plate4` from `tahoebio/Tahoe-100M` (filtering out the special negative CLS marker token at index 0), aggregates wells with `>= 25` cells, and caches Reactome pathways:

```bash
python3 scripts/prepare_tahoe_pseudobulk.py --config configs/exp1_tahoe_subset.yaml
```

For a faster initial real-data pilot (e.g., 1 plate or bounded cell count):

```bash
python3 scripts/prepare_tahoe_pseudobulk.py \
    --config configs/exp1_tahoe_subset.yaml \
    --output-dir data/tahoe_pilot_p1 \
    --plates plate1 \
    --max-cells 250000
```

### 4. Run Experiment 1

```bash
python3 scripts/run_experiment1.py \
    --config configs/exp1_tahoe_subset.yaml \
    --output-dir results/exp1_tahoe \
    --resume
```

Or run the entire remote workflow with one command:

```bash
bash scripts/run_remote_exp1.sh
```

Useful selective flags:
- `--splits unseen_drug` (run a subset of `unseen_drug`, `unseen_cell_line`, `unseen_combo`)
- `--models bio_hjepa random_hjepa flat_jepa ridge` (run a subset of models)
- `--seeds 0 1 2` (override random seeds)
- `--device cuda` / `--device cpu`
- `--resume` (skip already completed `(split, seed, model)` runs)

## Models & Ablations Included

| Model Name | Description |
|---|---|
| `no_change` | Null baseline predicting zero response (`treated == control`) |
| `global_mean` | Training-set average `delta` across all conditions |
| `cell_mean` | Per-cell-line training mean `delta` (falls back to global mean for unseen cell lines) |
| `ridge` | Multi-output Ridge on `[x_ctrl_norm, drug_fp, log_dose_norm]` (val-tuned `alpha`) |
| `action_mlp` | Supervised action-conditioned MLP (capacity-matched to `BioHJEPA`) |
| `flat_jepa` | Single-level action-conditioned JEPA (capacity-matched to `BioHJEPA`) |
| `random_hjepa` | Exact same architecture as `BioHJEPA` with column-permuted pathway mask `M_rand` (identical sizes, degree distribution, overlap spectrum, and param count) |
| `bio_hjepa` | Full 3-level biological hierarchy (`gene → pathway → cell`), coupled transitions, consistency, VICReg, and effect-preservation loss |
| `bio_hjepa_no_cons` | Ablation: `lambda_cons = 0` |
| `bio_hjepa_no_eff` | Ablation: `lambda_eff = 0` (evaluated fairly via post-hoc frozen-latent Ridge readout) |
| `bio_hjepa_no_reg` | Ablation: `lambda_reg = 0` |
| `bio_hjepa_2level` | Ablation: 2-level hierarchy (`pathway → cell`) |

## Outputs

Under `--output-dir`:
- `resolved_config.json` — exact config snapshot
- `summary_multiseed.csv` — aggregated mean ± std across seeds for every metric
- `summary_multiseed.md` — Markdown comparison table per split regime
- `<split_regime>/seed_<k>/split_report.json` — strict overlap audit & untreated control availability report
- `<split_regime>/seed_<k>/hierarchy_info.json` — mask dimensions, density, and exact isomorphism checks
- `<split_regime>/seed_<k>/<model>/metrics.json` — point estimates + group-clustered bootstrap 95% CIs
- `<split_regime>/seed_<k>/<model>/per_drug.csv`, `per_cell_line.csv`, and `history.json` (for neural models)
