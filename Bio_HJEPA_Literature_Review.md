# Biological H-JEPA: Literature Review and ICWM Research Proposal

**Research briefing | 16 December 2026**  
**Scope:** Hierarchical joint-embedding predictive architectures for cellular responses to chemical interventions. This is a targeted literature review and proposed research plan, not a systematic review or a report of completed experiments.

## Executive summary

Joint-Embedding Predictive Architectures (JEPAs) learn to predict target representations rather than reconstructing every observation. An action-conditioned JEPA predicts the resulting latent state from a starting state and an intervention. Hierarchical JEPA (H-JEPA) extends predictive modelling across levels of abstraction, potentially including different temporal resolutions.

In biology, a useful initial hierarchy is gene-expression features → biological pathways → cellular state. The proposed question is whether biologically grounded hierarchical latent transitions improve prediction of drug-induced changes, especially under distribution shift, compared with equally sized flat or randomly structured models.

Existing research already establishes hierarchical world models, multiscale biological JEPA, cellular perturbation JEPA, and pathway-aware drug prediction. Therefore, the contribution must be the specific predictive hierarchy, its preservation of intervention effects, and controlled evidence that biological structure matters. A complete molecule-to-patient simulator is outside the recommended scope.

## 1. Related work: implemented contributions

| Work | Implemented or reported contribution | Remaining distinction from proposed work |
|---|---|---|
| [H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning (2026)](https://arxiv.org/abs/2610.06805) | Jointly trained latent hierarchies for visual control, temporal abstraction and planning; inverse-dynamics loss mitigates slow-feature collapse. | No biological drug-response demonstration in this work. Transfer the action-sensitive hierarchy principle, not necessarily its temporal planner. |
| [HI-JEPA: A World Model of Molecular Organization Learned from Measured Proximity (2026, preprint)](https://www.biorxiv.org/content/10.64898/2026.08.14.744901v1.full) | Reports a shared representation across molecular assemblies, cells and tissue grounded in measured proximity, with perturbation and cross-scale retrieval evaluations. | Closest multiscale biological JEPA precedent. Its emphasis is molecular organization; a transcriptomic gene–pathway–cell transition hierarchy is a distinct testable formulation. Human expansion-microscopy validation remains future wet-lab work. |
| [PerturbJEPA (2026, preprint)](https://arxiv.org/abs/2611.20575) | Learns drug/dose-conditioned latent responses from unpaired control and treated cell populations; addresses interventional contrast collapse through effect-aware regularization. | Its reported retrieval task does not establish general prediction of expression changes for entirely unseen drugs. Test hierarchical transitions and forward-response evaluation. |
| [Mol-JEPA (2026, preprint)](https://arxiv.org/abs/2608.22642) | Predictive learning across molecular modalities, including chemical structure and biological properties. | Potential frozen drug encoder; not itself an explicit cellular transition model. Verify availability and training overlap before using it. |
| [HP-JEPA (2026, preprint)](https://arxiv.org/abs/2608.00491) | Hierarchical graph partitioning for multiresolution joint-embedding prediction. | Related hierarchy-learning method; not evidence of intervention-conditioned cellular dynamics. |
| [STATE (2025–26)](https://pubmed.ncbi.nlm.nih.gov/42673963/) / [implementation](https://arcinstitute.org/tools/state) | Cell embeddings and population-level state transitions for genetic and chemical perturbations, modelling cellular heterogeneity. | Strong baseline; demonstrates that cellular transitions and multiscale representations are not new by themselves. |
| [CPA (2023)](https://pubmed.ncbi.nlm.nih.gov/37154091/) | Compositional latent prediction conditioned on perturbations, dose and context; chemical representations support unseen-compound prediction. | Baseline for action conditioning and compositional generalization. |
| [GEARS (2023)](https://www.nature.com/articles/s41587-023-01905-6) | Gene co-expression and ontology priors support prediction of novel genetic perturbations. | Biological priors already exist; primarily a genetic rather than chemical perturbation baseline. |
| [DrugCell (2020)](https://drugcell.ucsd.edu/) | Visible neural network reflecting biological subsystem hierarchy for anticancer drug response. | Hierarchical biological structure is established; its drug-sensitivity endpoint differs from transcriptomic state-transition prediction. |
| [MAP (2026)](https://www.nature.com/articles/s42256-026-01286-w) | Knowledge-informed drug and gene representations improve predictions for unprofiled drugs across perturbation benchmarks. | Strong comparator for unseen-drug generalization; novelty cannot rest on biological knowledge or zero-shot drug prediction alone. |
| [Systema (2025)](https://www.nature.com/articles/s41587-025-02777-8) | Evaluation framework separating perturbation-specific signal from systematic variation in genetic perturbation prediction. | Motivates effect-sensitive metrics and strong null baselines, adapted to chemical perturbations. |

## 2. Future work identified in the literature

Two September 2026 Cell perspectives explicitly articulate the broader direction:

- [World Models for Biomedicine — Noori et al.](https://doi.org/10.1016/j.cell.2026.08.032): intervention-conditioned prediction spanning molecular, cellular, tissue and clinical states; integration of longitudinal, observational and interventional measurements; experimental planning.
- [A World Model of the Virtual Cell](https://doi.org/10.1016/j.cell.2026.08.042): persistent, multimodal and multiscale cellular states that evolve under interventions, supporting counterfactual simulation and planning rather than disconnected endpoint predictors.

These are research visions, not demonstrations of a complete multiscale simulator. Other relevant concrete gaps include action-sensitive representations (H-JEPA and PerturbJEPA), measurement-grounded validation (HI-JEPA), generalization to new contexts (STATE and MAP), and robust evaluation (Systema).

| Open direction | Feasibility for a short project |
|---|---|
| Biological hierarchy vs flat and random hierarchies | High |
| Preserving intervention effects at multiple latent levels | Medium–high |
| Held-out drugs and cell contexts | Medium; depends on split coverage |
| Genuine molecular–cellular multimodal transitions | Low–medium; needs aligned measurements |
| Multistep temporal prediction and intervention planning | Low with endpoint-only data |
| Tissue and patient-scale integration | Very low for this submission |

## 3. Proposed project: Bio-HJEPA (working name)

**Research question:** Does a biologically structured hierarchy of action-conditioned latent transitions improve out-of-distribution cellular perturbation prediction compared with capacity-matched flat and non-biological hierarchies?

**Hypotheses:** Biological grouping improves generalization and sample efficiency; cross-level consistency preserves response information; effect-aware regularization avoids collapsing treated and control states even when cell identity dominates overall variation. These are hypotheses, not established results.

### Architecture

```text
Control expression x0                         Drug structure + log dose
        |                                               |
 Gene-level encoder                                Action encoder
        |                                               |
 Pathway aggregation (GO/Reactome)                      |
        |                                               |
 Cell-level encoder                                    |
        |                                               |
        +----> action-conditioned predictors <----------+
                   |          |          |
              gene latent  pathway latent  cell latent
                   |          |          |
                   +--- cross-level consistency ---+
                   |
          expression / response readout
```

Train on control and treated populations from matched experimental contexts, not fictitious paired single cells. Use a target encoder for treated states. At each level l, predict $z_{hat}[l] = P_l(z_{control}[l], action)$ and compare against $z_{treated}[l]$. Couple predictors via learned lower-to-upper aggregation; for example penalize disagreement between aggregated predicted gene representations and predicted pathway representations. Add anti-collapse regularization and an effect-preservation term anchored to observed treated-minus-control expression. Use overlapping pathway membership rather than treating pathways as a strict disjoint tree. The cell representation summarizes pathway tokens; pathways and cell-level latents derived from RNA are abstractions of one assay, not independent physical measurements.

A candidate loss is $$\mathcal{L} = \sum_{l} w_{l} \mathcal{L}_{\mathrm{pred}, l} + \lambda_{\mathrm{cons}} \mathcal{L}_{\mathrm{cons}} + \lambda_{\mathrm{reg}} \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{eff}} \mathcal{L}_{\mathrm{effect}}$$. Test each component separately. A fixed or separately validated expression readout enables evaluation in a common observable space; do not compare models solely using their own latent losses. A hierarchical encoder alone is insufficient: the predictive transitions and their coupling must be explicit.

## 4. Dataset and evaluation

**Primary dataset:** [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M), described in [the dataset paper](https://www.sciencedirect.com/science/article/pii/S0092867426010081). It contains more than 100 million single-cell transcriptomes from 50 cancer cell lines under over 1,100 small-molecule dose conditions. Crucially, the dataset measures a single post-treatment time point. It supports endpoint intervention prediction, not learned temporal dynamics or treatment-sequence planning.

Start with well-level pseudobulk profiles (aggregate within each experimental well), matched vehicle controls, a subset of cell lines/drugs and fixed gene sets. Keep independent wells separate to estimate variability. Pseudobulk makes training tractable but loses cell-level heterogeneity; extend to population/set modelling only if resources allow. Use public chemical descriptors such as Morgan fingerprints to avoid needing a large molecular encoder initially. Optional external validation: SciPlex3, subject to compatible genes, interventions and preprocessing.

**Splits:** group by experiment/well before preprocessing; hold out drug identities (preferably also chemical scaffolds), cell lines, and drug–cell combinations separately. Reserve validation groups for tuning. Fit normalization parameters, gene selection and learned pathway statistics on training data only. Ensure pretrained encoders or baseline weights do not contain held-out perturbation profiles; disclose overlap where it cannot be excluded. Report whether untreated controls are available for held-out contexts.

| Comparison | Purpose |
|---|---|
| No-change and average-effect baselines | Detect trivial performance and shared response shortcuts |
| Ridge regression / simple action-conditioned MLP | Establish whether complexity is needed |
| Flat JEPA with comparable capacity | Isolate the value of hierarchy |
| Random hierarchy with matched group sizes/connectivity | Isolate biological structure from inductive bias and sparsity |
| Biological hierarchy without consistency/effect loss | Identify the contribution of each objective |
| STATE or CPA/chemCPA; MAP if reproducible | Compare against relevant existing perturbation predictors under identical splits |

**Primary metrics:** correlation and error of treated-minus-control expression; differential-expression direction accuracy and top-k gene recovery; pathway response error using fixed external annotations. Report aggregate results and per-drug/cell variation, confidence intervals across held-out groups and multiple random seeds. Where feasible, add low-data learning curves and intervention retrieval as a diagnostic (not the sole endpoint). Do not claim clinical drug efficacy from transcriptomic prediction.

## 5. ICWM 2027 positioning and feasibility

The [official call for papers](https://www.icwm.cc/call-for-papers/) requires world modelling to be the main scientific contribution. Submission deadline: **8 January 2027, Anywhere on Earth**; main paper limit: nine pages including figures/tables, excluding references and appendices. As of 16 December there are roughly three weeks, so scope should be aggressively limited.

Suggested title: *Biologically Structured Hierarchical Latent Transition Models for Cellular Perturbation Prediction*.

| Period (proposed) | Deliverable |
|---|---|
| 16–20 Dec | Dataset subset, split protocol, null and simple baselines |
| 21–26 Dec | Flat and hierarchical JEPA implementations; sanity checks |
| 27 Dec–2 Jan | Held-out intervention experiments, random hierarchy and loss ablations |
| 3–7 Jan | Repeated runs, analysis, figures and manuscript |
| 8 Jan | Submission if evidence is sufficient |

This schedule is an aggressive planning assumption, not a guarantee. Start with two predictive levels (gene/pathway or pathway/cell) if three levels are too expensive; a third can be an ablation. If results do not support the hierarchy, report the negative result honestly rather than claiming improvement. If only endpoint prediction is demonstrated, call it an intervention-conditioned transition model, not a validated long-horizon world simulator.

## 6. Longer-term direction

After establishing the initial model, add measured protein, morphology or spatial transcriptomic states; use time-course perturbation data for distinct prediction horizons; test sequential interventions with uncertainty and independent experimental validation; eventually connect tissue and organ states. These extensions align more closely with the full hierarchical world-model vision but require substantially more data and validation.

## Conclusion

The strongest near-term contribution is not “the first biological H-JEPA.” It is a controlled test of whether biological hierarchy and cross-level predictive consistency improve action-sensitive cellular representations under distribution shift. The combination is plausible and relevant to ICWM, but exact novelty remains provisional pending a deeper comparison with HI-JEPA, PerturbJEPA, HP-JEPA and recent pathway-aware perturbation models. No experiments, code reproduction, or dataset audits were performed for this briefing. The literature review is selective and based on accessible paper descriptions and relevant sections, not exhaustive full-text screening.
