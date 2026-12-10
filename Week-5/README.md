# Week 5 — Ground Truth & Evaluation Benchmark

## Overview
Week 5 establishes an independent, reusable evaluation benchmark for the rest of the project so models are no longer scored solely against noisy `photutils` pseudo-labels. It combines:
1. **Simulated DESI-like galaxy blends** generated with Blending ToolKit (BTK) using the DES (DECam) survey configuration, providing exact per-pixel instance masks, 3-class semantic masks, and true per-band fluxes.
2. **A hand-labelled real DESI test set** annotated in Label Studio under a fixed Lupton `asinh` stretch (`labelling_guide.md`), kept strictly for testing.
3. **A unified metrics module (`src/metrics.py`)** computing per-class IoU, mIoU, target-galaxy IoU, and Hungarian-matched instance F1@0.5.
4. **Full re-scoring** of Week 3, Week 4, `photutils`, and a newly trained simulation-only linear head across both real and simulated benchmarks.

---

## Repository Structure
```text
Week-5/
├── README.md
├── Week5_BTK_Simulations.ipynb     # BTK blend generation (4k train / 1k test) & domain-gap checks
├── Week5_Benchmark.ipynb           # Label Studio mask conversion, sim linear training & re-scoring
├── labelling_guide.md              # Fixed-stretch annotation rules for Label Studio
├── Week5_Report.pdf                # Full benchmark report & answers to Week 5 questions
├── src/
│   └── metrics.py                  # Shared semantic IoU & Hungarian instance matching (unit-tested)
├── data/
│   ├── README.md                   # Google Drive links to heavy BTK datasets & masks
│   ├── label_studio_export.json    # Hand-labelled polygon annotations (real DESI test set)
│   └── hand_label_ids.json         # Cutout IDs selected from Week 4 test split (incl. 20 hard-set)
└── results/
    ├── checkpoints/
    │   └── linear_224_sim.pt       # DINOv2-S/14+reg linear head trained on BTK simulated labels
    ├── domain_gap/
    │   ├── dinov2_tsne_sim_vs_real.png
    │   └── sn_and_size_distribution.png
    └── rescoring/
        └── benchmark_table.csv     # Complete evaluation table (Real & Sim Test)
