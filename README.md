# Optimal Transport Between Single-Cell Snapshots

> scRNA-seq destroys the cell it measures. Optimal transport is how you guess who became whom.

## Demo Output

![Demo](figures/demo.png)

Produced by `demo.py`. A simulated differentiation splits into two fates and is sampled destructively at five time points. Left: the snapshots, with the held-out t = 2 and its OT prediction. Middle: how well each method predicts the missing snapshot. Right: each early cell's fate probability, estimated from chained couplings, against the truth from simulating that cell forward.

## Why This Exists

Time-course single-cell atlases give unpaired snapshots: different cells at each time. Two 2026 papers tackle the gap:
- **CardamomOT** (Maugé & Ventre, *PLoS Comput Biol*) links consecutive snapshots with entropic optimal transport (OT) inside a mechanistic gene-network model.
- **scChronos** (Yao et al., *Bioinformatics*) predicts whole missing snapshots. It argues that transport between neighbouring time points is sensitive to noise and ignores population-level constraints.

Both build on the same primitive: an entropy-regularised coupling between two clouds of cells. This repo implements that primitive (Sinkhorn, about 20 lines) and the two things people use it for. It also shows where straight-line OT goes wrong, which is the reason for the mechanistic models.

## How It Works

1. **Sinkhorn coupling.** Match cells at t to cells at t+1 so that total squared distance is minimal, with an entropy term of strength ε that spreads each cell's mass. It runs in the log domain for stability, with cost scaled by its median.
2. **Missing snapshot.** Sample matched pairs from the t = 1 → t = 3 coupling and take midpoints (McCann displacement interpolation).
3. **Fate probability.** Chain the row-normalised couplings 1 → 2 → 3 → 4 to carry final fate labels back to each t = 1 cell.
4. **Scoring.** Energy distance to the real t = 2 cells, fraction already committed, and error against fate probabilities from forward simulation.

## What the Demo Shows

| Question | Result |
|----------|--------|
| Predict t = 2 by pooling t = 1 and t = 3 | Badly wrong (energy distance 0.45) |
| Any midpoint method | Progression right (energy distance ≈ 0.01) |
| Fraction committed at t = 2 | Truth 9%. OT midpoints 19–24%, random-pair midpoints 18% |
| Fate bias of t = 1 cells, ε = 0.05 | r = 0.95, mean error 0.06 |
| ε = 0.01 (too sharp) | Overconfident, mean error 0.20 (worse than no matching, 0.17) |
| ε = 0.5 (too smooth) | Every cell blurred to about 50/50, mean error 0.16 |

The middle panel is the important caveat. The fate split *accelerates*: real trajectories curve. Straight-line interpolation between t = 1 and t = 3 commits cells to a branch too early. That is exactly the gap that a mechanistic model (CardamomOT) or a learned population model (scChronos) tries to close.

## When NOT to Use This

- **Proliferation or death that differs by fate.** Balanced OT assumes every cell has exactly one descendant. Use unbalanced OT with growth rates (Waddington-OT) when one branch expands.
- **Big gaps between time points.** If a lineage's state changes more than the distance to a different lineage, OT will match the wrong cells.
- **Batch effects between time points.** OT matches whatever is closest, including batch artefacts. Integrate first.

## The Uncomfortable Truth

ε is not a technical detail. In this demo it moved the fate-probability error from 0.06 to 0.20, and no setting is right for every dataset. Without lineage tracing or a held-out time point to check against, you cannot tell an OT trajectory from a plausible story.

## Further Reading

- Maugé Y. & Ventre E. "CardamomOT: A mechanistic optimal transport-based framework for gene regulatory network inference, trajectory reconstruction and generative modeling." PLoS Computational Biology (2026). doi:10.1371/journal.pcbi.1014838
- Yao J. et al. "scChronos: Hierarchical Temporal Context Learning for Missing Snapshot Prediction in Single-Cell Time Series." Bioinformatics (2026). doi:10.1093/bioinformatics/btag772
- Schiebinger G. et al. "Optimal-transport analysis of single-cell gene expression identifies developmental trajectories in reprogramming." Cell (2019).
- Cuturi M. "Sinkhorn distances: lightspeed computation of optimal transport." NeurIPS (2013).
