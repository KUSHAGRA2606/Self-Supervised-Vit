# Week 5 — DESI Galaxy Labelling Guide

## 1. Fixed Display Stretch
- All cutouts are `160x160` PNGs using the Week 4 S/N normalization (`Background2D` sky subtraction + division by sky RMS) and fixed Lupton asinh stretch (`z -> R, r -> G, g -> B`, `Q=8, stretch=2.5`).
- Never adjust brightness, contrast, or gamma per image in Label Studio.

## 2. Classes & Polygons
Draw one closed polygon per distinct source:
- `target_galaxy` (Class 1): Galaxy centered on (or closest to) `(80, 80)`.
- `other_galaxy` (Class 2): Any neighboring or background galaxy.
- `star` (Class 2): Any foreground point source (compact circular PSF / spikes).

## 3. Boundary & Overlap Rules
- Trace where the galaxy's coherent light visibly merges into sky noise at the fixed stretch.
- Keep visibly connected spiral arms, bars, and clumps inside one single `target_galaxy` polygon.
- For overlaps, foreground stars take priority; galaxy-galaxy blends split along the visible saddle point.

## 4. Human Ceiling & Test-Only Rule
- Double-label (or re-label after 2-3 days) 20 cutouts and compute agreement IoU via `src/metrics.py`.
- Never use the hand-labelled set for training, threshold tuning, or checkpoint selection.
