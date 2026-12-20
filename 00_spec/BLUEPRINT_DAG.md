# Blueprint Dependency Graph (`00_spec/BLUEPRINT_DAG.md`)

> Winning Polarity: `TRACK_B_COUNTEREXAMPLE`

| Lemma ID | Title | Dependencies | Mode | Status |
| :--- | :--- | :--- | :--- | :--- |
| `L1` | Moreau Equivalence and Proximal Curve Reduction | None | `Analytic` | `VERIFIED` |
| `L2` | Closed-Form Obstacle Curve and Critical Geometry | L1 | `Symbolic` | `VERIFIED` |
| `L3` | All-Dimension Involute Reachability Upper Bound | L1, L2 | `Analytic` | `VERIFIED` |
| `L4` | Unified 2D Closed-Form Extremizer Family | L1, L2 | `Analytic` | `VERIFIED` |
| `L5` | Exact Phase Boundaries and Global Separation | L1, L2, L3, L4 | `Symbolic` | `VERIFIED` |
| `L6` | Zero-Float Rational Separation and Convex-Nonconvex Gap | L1, L2, L3, L4, L5 | `CAP-Exact` | `VERIFIED` |
| `L7` | Exact Characterization of the Convex q-PL Subclass | L1, L5 | `Analytic` | `VERIFIED` |
| `L8` | Exact Optimal Constant Stepsizes, Universal Speed Limit, and Regime-Split Identity | L1, L2, L3, L4, L5, L7 | `Analytic` | `VERIFIED` |
| `MAIN` | Exact Worst-Case Single-Step PL Contraction Rate (Master Synthesis) | L1, L2, L3, L4, L5, L6, L7, L8 | `Analytic` | `VERIFIED` |
