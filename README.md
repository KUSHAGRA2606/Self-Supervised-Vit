# Self-Supervised Vision Transformers for Unsupervised Object and Part Discovery

**Investigating the potential of self-supervised Vision Transformers to automatically detect objects and structural features in unlabeled astronomical data.**

**Core Tech:** DINO / DINOv2 | **Data Source:** DESI Legacy Survey, Blending ToolKit (BTK) & CIFAR-10 (Mini-DINO Benchmark)

---

## Week 1 — DINOv2 & DESI Exploration

The first week establishes the baseline pipeline, focusing on data ingestion and extracting initial representations.

### Milestones Achieved

* **Data Processing:** Loaded DESI galaxy images and visualized the multi-band (g/r/i/z) optical data.
* **Model Deployment:** Initialized the pretrained DINOv2 ViT-S/14 and established the image preprocessing workflow.
* **Token Extraction:** Successfully generated `[CLS]` tokens (global context) and patch tokens (local features) via model inference.
* **Mapping & Analysis:** Validated embedding dimensions and mapped the \(16 \times 16\) spatial patch grid back to the source images.

### Notebook

* `Week1_DINOv2_DESI.ipynb`

### Weekly Outcome

Delivered an end-to-end extraction pipeline that transforms raw DESI imagery into structured DINOv2 embeddings, setting the stage for advanced attention analysis.

---

## Week 2 — DINO from First Principles (Mini-DINO)

The second week focuses on building a complete self-supervised DINO training pipeline from scratch to understand how self-distillation learns semantic visual representations and object boundaries without labeled data.

### Milestones Achieved

* **Multi-Crop Augmentation Pipeline:** Implemented DINO multi-crop transformations on a 5,000-image CIFAR-10 subset, generating 2 global crops (\(32 \times 32\)) and 4 local crops (\(16 \times 16\)) with color jitter, random grayscale, Gaussian blur, and solarization to enforce local-to-global correspondence.
* **Student-Teacher TinyViT Architecture:** Built a custom `TinyViT` backbone (\(4 \times 4\) patch size, 192 embedding dim, 6 layers, 3 attention heads) with bicubic positional encoding interpolation and a 3-layer weight-normalized projection head (1024-dim output).
* **Collapse Prevention & EMA Updates:** Implemented `DINOLoss` with teacher centering (\(m = 0.9\)) and softmax temperature sharpening (\(\tau_t = 0.04, \tau_s = 0.1\)), paired with an Exponential Moving Average (EMA) momentum teacher (\(\lambda = 0.996\)).
* **Ablation Study (With vs. Without EMA):** Demonstrated that EMA teacher updates drive steady convergence (loss dropping from `6.8147` to `6.5793` over 10 epochs), whereas freezing the teacher without EMA causes training to stagnate at `~6.7263`.
* **Embedding & Attention Visualization:** Projected 192-dim `[CLS]` embeddings via 2D t-SNE to verify unsupervised class clustering and extracted multi-head `[CLS]` attention heatmaps showing automatic foreground object segmentation.

### Deliverables & Directory Structure

* **Notebook:** `Week-2/DINO_Mini_Implementation.ipynb`
* **Report:** `Week-2/Week2_Report.pdf`
* **Visualizations:** `Week-2/results/` (Training & Ablation Loss Curve, t-SNE Embeddings, Multi-Head ViT Attention Maps)

### Weekly Outcome

Successfully trained a self-supervised Vision Transformer from scratch without labels, validating the mathematical mechanisms (EMA, centering, sharpening, and multi-crop views) that enable emergent object and part segmentation in ViT attention heads.

---

## Week 3 — DINOv2 Representations & Attention on DESI

The third week evaluates how well off-the-shelf, pretrained DINO and DINOv2 models capture astronomical structures through qualitative attention mapping and quantitative morphology classification (reproducing AstroDINO results).

### Milestones Achieved

* **Attention Extraction & Naive Segmentation:** Extracted `[CLS]` token attention from DINO ViT-S/8 across 6 heads and developed a naive segmentation thresholding algorithm (retaining 60% of attention mass per head) to isolate galaxy boundaries.
* **Register Token Analysis:** Visualized and compared standard DINOv2 against DINOv2-with-Registers, demonstrating how learnable register tokens successfully absorb background artifact spikes to yield cleaner semantic maps.
* **Layer-wise Feature Extraction:** Built an extraction pipeline to cache `[CLS]` tokens and mean-pooled patch tokens from the last four transformer layers (L9–L12) of DINOv2 ViT-S/14 across the 17,736-image gz10 dataset.
* **Morphology Probing (Linear vs. MLP):** Trained linear classifiers and MLPs to evaluate layer representations. Identified that concatenating the last 4 layers (`Concat_CLS_L9_L12`) performs best, achieving ~67.9% accuracy on the 10-class Galaxy Zoo task (successfully matching the AstroDINO paper's ViT-S/14 benchmarks).
* **Dimensionality Reduction & Confusion Analysis:** Mapped layer representations using t-SNE to visualize morphological clusters and plotted confusion matrices to analyze edge-case overlaps in visually similar spiral subclasses.

### Deliverables & Directory Structure

* **Notebooks:** `Week-3/Week3_Attention_Maps.ipynb`, `Week-3/Week3_Layerwise_Probe.ipynb`
* **Report:** `Week-3/Week3_Report.pdf`
* **Visualizations:** `Week-3/results/` (Attention Maps with/without registers, MLP/Linear Probe Results Table, Confusion Matrix, Layer t-SNE plots)

### Weekly Outcome

Proved that natural-image (ImageNet) trained DINOv2 features transfer highly effectively to complex astronomical data without fine-tuning, validating both qualitative visual segmentation capabilities and quantitative shape feature separability.

---

## Week 4 — First Segmentation Models on DESI

The fourth week moves from global classification and qualitative attention maps to dense pixel-level galaxy segmentation using lightweight supervised decoders on top of frozen ViT patch tokens.

### Milestones Achieved

* **Photutils Pseudo-Label Pipeline:** Built a 3,000-galaxy DESI DR10 segmentation dataset (2,100 train, 300 val, 600 test) with automated 3-class pixel masks (`Background`, `Target Galaxy`, `Other Sources`) generated from background-subtracted \(g, r, z\) \(S/N\) cutouts, addressing severe class imbalance (95.06% background vs. 1.25% target) via inverse-log class weights.
* **Frozen Linear Segmentation Heads:** Trained `BatchNorm2d + 1x1 Conv2d` decoders on frozen DINOv2 ViT-S/14+reg (224px and 448px) and DINO ViT-S/8 (224px) patch tokens, jumping from `0.0383` Target IoU (Week 3 naive attention) to `0.4795` at 224px and `0.5995` at 448px.
* **Multi-Layer Feature Fusion (`+ms`) & TTA:** Concatenated patch tokens from the last four transformer blocks (L9–L12) at 448px (`0.7902` mIoU / `0.6994` Target IoU) and added 6-view Test-Time Augmentation across 3 scales (336, 448, 560px) and horizontal flips, reaching **`0.8105` mIoU** and **`0.7292` Target IoU**.
* **Crowded Field Evaluation:** Evaluated all models qualitatively on a 20-galaxy crowded hard set, confirming that `+ms (+TTA)` cleanly separates the central target galaxy from overlapping neighbors where naive attention merges them.

### Deliverables & Directory Structure

* **Notebooks:** `Week-4/Week4_Pseudo_Labels.ipynb`, `Week-4/Week4_Segmentation_Heads.ipynb`
* **Report:** `Week-4/Week4_Report.pdf`
* **Visualizations & Results:** `Week-4/results/` (Hard-set segmentation galleries, quantitative evaluation tables)

### Weekly Outcome

Demonstrated that frozen DINOv2 patch tokens paired with multi-layer fusion (`+ms`) and multi-scale TTA enable accurate, high-resolution galaxy segmentation without fine-tuning the backbone.

---

## Week 5 — Ground Truth & Evaluation Benchmark

The fifth week replaces noisy `photutils` pseudo-labels with an independent, fixed evaluation benchmark combining exact simulated blends and a hand-labelled real DESI test set, then re-scores all prior models.

### Milestones Achieved

* **BTK Simulated Blends:** Generated 4,000 training and 1,000 test DESI-like galaxy blends (1–4 galaxies per \(160 \times 160\) cutout) using Blending ToolKit (`DES` DECam survey, CatSim \(r_{\text{ab}} < 23.5\)) with exact per-pixel instance masks, 3-class semantic masks, and true per-band fluxes.
* **Domain-Gap Diagnostics:** Compared real DESI cutouts against BTK simulations in common \(S/N\) units via \(r\)-band brightness/size distributions and a DINOv2 CLS embedding t-SNE.
* **Hand-Labelled Real Test Set:** Authored `labelling_guide.md` (fixed Lupton `asinh` stretch) and annotated real DESI test cutouts (including the 20-galaxy hard set) in Label Studio strictly for held-out evaluation.
* **Unified Metrics Module (`src/metrics.py`):** Implemented and unit-tested shared per-class IoU, mIoU, Target IoU, and Hungarian-matched Instance F1@0.5.
* **Full Re-Scoring & Sim-to-Real Transfer:** Re-evaluated `photutils`, Week 3, Week 4, and a newly trained sim-only linear head (`linear_224_sim.pt`). On real hand-labelled galaxies, `W4 +ms 448` surpassed its own `photutils` teacher (**`0.6471` vs. `0.5916` mIoU**, **`0.5625` vs. `0.4806` Target IoU**), confirming Week 4's conclusions hold on true labels while exposing a target-centering domain gap in zero-shot sim-to-real transfer (`0.0097` Target IoU on real data vs. `0.5783` mIoU on BTK test).

### Deliverables & Directory Structure

* **Notebooks:** `Week-5/Week5_BTK_Simulations.ipynb`, `Week-5/Week5_Benchmark.ipynb`
* **Documentation:** `Week-5/README.md`, `Week-5/labelling_guide.md`, `Week-5/Week5_Report.pdf`
* **Code & Data:** `Week-5/src/metrics.py`, `Week-5/data/` (Label Studio JSON exports + Google Drive links to large BTK `.npz` datasets)
* **Results:** `Week-5/results/` (`domain_gap/` plots, `rescoring/benchmark_table.csv`, `checkpoints/linear_224_sim.pt`)

### Weekly Outcome

Established a trustworthy, reusable ground-truth benchmark (simulated + real hand-labelled) and proved that frozen DINOv2 segmentation heads genuinely outperform the classical `photutils` pipeline used to train them.
