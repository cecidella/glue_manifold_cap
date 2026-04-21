# glue_manifold_cap

Python implementation of **GLUE** (Geometry Linked to Untangling Efficiency) —
manifold capacity and effective geometric measures from:

> Chou, Kim, Arend, Yang, Mensh, Shim, Perich & Chung (2025)  
> *"Geometry Linked to Untangling Efficiency Reveals Structure and Computation in Neural Populations"*  
> bioRxiv 2024.02.26.582157v2

## Contents

- `glue.py` — full implementation of Algorithm 1 and Supplementary Sec. S1

## Quick start

```python
import numpy as np
from glue import analyze_manifolds

# X: list of P arrays, each shape (N, M)
# N = neurons, M = trials per condition, P = number of conditions
X = [np.random.randn(100, 50) for _ in range(10)]

results = analyze_manifolds(X, n_t=200, verbose=True)
print(results["alpha_glue"])   # manifold capacity
print(results["D_glue"])       # effective dimension
print(results["R_glue"])       # effective radius
```

## API

### `analyze_manifolds(X, ...)` — recommended entry point
Returns a flat dict with all descriptors.

### `compute_glue(X, ...)` → `GLUEResult`
Core algorithm returning a dataclass. Call `.summary()` for a formatted table.

### `compute_pca_geometry(X)`
Conventional PCA-based radius / dimension (Method M2.3, paper p.23).

### `compute_global_dimensionality(X)`
Participation ratio and explained-variance dimension from the pooled data.

### `compute_center_alignment_matrix(X)`
P×P cosine-similarity matrix between manifold centres.

## Requirements

```
numpy
scipy
cvxpy
```

## License

MIT
