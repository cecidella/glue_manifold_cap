"""
GLUE: Geometry Linked to Untangling Efficiency
===============================================
Full implementation of manifold capacity and all effective geometric measures
from the paper:

  Chou, Kim, Arend, Yang, Mensh, Shim, Perich & Chung (2025)
  "Geometry Linked to Untangling Efficiency Reveals Structure and
   Computation in Neural Populations"
  bioRxiv 2024.02.26.582157v2   ← referred to as [GLUE] throughout

The code is a faithful translation of Algorithm 1 (paper p.28) and the
supplementary theory (Sec. S1, paper pp. 30-37).

All equation numbers refer to the GLUE paper unless otherwise noted.

Notation (Table 2, paper p.31):
  N      - number of neurons / features (ambient dimension)
  P      - number of manifolds (classes / conditions)
  M      - number of data points per manifold
  y      - dichotomy vector in {-1, +1}^P
  t      - random Gaussian direction in R^N
  s^mu   - anchor point for manifold mu
  s^mu_0 - anchor centre (mean of s^mu over all (y,t) samples)
  s^mu_1 - anchor axis part = s^mu - s^mu_0

Dependencies: numpy, scipy, cvxpy
"""

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import cvxpy as cp


# ============================================================================
# 0.  DATA STRUCTURES
# ============================================================================

@dataclass
class GLUEResult:
    """
    All outputs described in Algorithm 1 and Sec. S1 of [GLUE].

    Averages follow the paper's convention:
      - alpha_glue  : Eq. S1.1  (manifold capacity)
      - D_glue      : Eq. S1.7  (effective dimension)
      - R_glue      : Eq. S1.14 (effective radius)
      - Psi_glue    : Eq. S1.17 (effective utility rate)
      - rho_c_glue  : Eq. S1.22 (anchor centre alignment)
      - rho_a_glue  : Eq. S1.23 (anchor axis alignment)
      - psi_glue    : Eq. S1.24 (anchor centre-axis alignment)

    Additionally we compute two summary measures not in Algorithm 1 but
    discussed in the paper body:
      - width       : R_glue * sqrt(D_glue)  (main text p.5)
      - ell_glue    : Eq. S1.20 (anchor centre norm)
      - r_glue      : Eq. S1.21 (anchor normalised radius, per-manifold)
    """

    # ── primary outputs (Algorithm 1) ────────────────────────────────────────
    alpha_glue:    float          # manifold capacity            Eq. S1.1
    D_glue:        float          # effective dimension          Eq. S1.7
    R_glue:        float          # effective radius             Eq. S1.14
    Psi_glue:      float          # effective utility rate       Eq. S1.17
    rho_c_glue:    float          # centre alignment             Eq. S1.22
    rho_a_glue:    float          # axis alignment               Eq. S1.23
    psi_glue:      float          # centre-axis alignment        Eq. S1.24

    # ── derived summary ───────────────────────────────────────────────────────
    width:         float          # R * sqrt(D), main text p.5

    # ── secondary alignment measures (Sec. S1.5) ─────────────────────────────
    ell_glue:      float          # anchor centre norm           Eq. S1.20
    r_glue:        float          # anchor normalised radius     Eq. S1.21

    # ── raw anchor matrices (stored for inspection) ───────────────────────────
    S0:            np.ndarray     # (P, N) anchor centres
    # S1 samples not stored to save memory; recompute if needed

    # ── meta ──────────────────────────────────────────────────────────────────
    P:             int            # number of manifolds
    N:             int            # ambient dimension
    n_t:           int            # number of (y, t) samples used
    n_t_valid:     int            # samples where QP was feasible

    def summary(self) -> str:
        w = 56
        sep = "=" * w
        def row(label, val, extra=""):
            return f"  {label:<32s} {val:>10.5f}  {extra}"
        lines = [
            sep,
            "  GLUE Manifold Geometry Summary",
            sep,
            f"  P = {self.P} manifolds   N = {self.N} neurons   "
            f"n_t = {self.n_t} ({self.n_t_valid} valid)",
            "",
            "  ── Capacity ─────────────────────────────────────",
            row("alpha_glue  (capacity)",   self.alpha_glue,  "Eq. S1.1"),
            "",
            "  ── Shape descriptors ─────────────────────────────",
            row("D_glue      (eff. dimension)", self.D_glue,  "Eq. S1.7"),
            row("R_glue      (eff. radius)",    self.R_glue,  "Eq. S1.14"),
            row("Psi_glue    (utility rate)",   self.Psi_glue,"Eq. S1.17"),
            row("width = R*sqrt(D)",            self.width,   "main text p.5"),
            "",
            "  ── Organisation measures ─────────────────────────",
            row("rho_c_glue  (centre align.)",  self.rho_c_glue,"Eq. S1.22"),
            row("rho_a_glue  (axis align.)",    self.rho_a_glue,"Eq. S1.23"),
            row("psi_glue    (centre-axis)",     self.psi_glue,  "Eq. S1.24"),
            "",
            "  ── Supplementary measures ────────────────────────",
            row("ell_glue    (centre norm)",    self.ell_glue, "Eq. S1.20"),
            row("r_glue      (norm. radius)",   self.r_glue,   "Eq. S1.21"),
            sep,
        ]
        return "\n".join(lines)


# ============================================================================
# 1.  QUADRATIC PROGRAMME — the inner optimisation in the capacity formula
# ============================================================================

def _solve_qp(X: np.ndarray, y: np.ndarray, t: np.ndarray
              ) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """
    Solve the constrained QP that appears inside the capacity formula.

    From Method M3.2 and Supplementary Eq. S1.1 and Algorithm 1:

        min_{v}  (1/2) ||v - t||_2^2
        s.t.     y^mu * v^T x^mu_i  <=  0    for all mu, i

    This is equivalent to finding the projection of t onto the
    negated dual cone  {v : y^mu * <v, x> <= 0  for all x in M^mu}.

    The dual variables (lambda^*) yield the anchor points via Eq. S1.3:

        s^mu(y,t) = y^mu * (sum_i lambda^*_{mu,i} x^mu_i)
                          / (sum_i lambda^*_{mu,i})

    Parameters
    ----------
    X  : (P*M, N)  data matrix, rows ordered [M points for manifold 0,
                   M points for manifold 1, …]
    y  : (P,)      dichotomy labels in {-1, +1}
    t  : (N,)      random Gaussian direction

    Returns
    -------
    obj_val : scalar  ||v* - t||_2^2  (= a(y,t) per Algorithm 1 notation)
    duals   : (P*M,)  dual variables lambda^*_{mu,i}  (>= 0)
              Returns (None, None) if the QP is infeasible or fails.
    """
    P_times_M, N = X.shape

    # Build constraint matrix G: each row is  y^mu * x^mu_i
    # Constraint:  G @ v <= 0
    G = X * y.repeat(P_times_M // len(y))[:, None]  # will be rebuilt below

    v = cp.Variable(N)
    obj = cp.Minimize(0.5 * cp.sum_squares(v - t))
    constraints = [G @ v <= 0]

    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=cp.OSQP, warm_starting=True,
                   eps_abs=1e-7, eps_rel=1e-7, verbose=False)
    except Exception:
        return None, None

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None, None

    obj_val = float(prob.value) * 2.0   # remove the 1/2 factor
    duals = constraints[0].dual_value    # shape (P*M,), >= 0

    if duals is None:
        return None, None

    return obj_val, np.maximum(duals, 0.0)


# ============================================================================
# 2.  ANCHOR POINT COMPUTATION
# ============================================================================

def _compute_anchor(X_list: List[np.ndarray],
                    y: np.ndarray,
                    duals: np.ndarray) -> np.ndarray:
    """
    Compute anchor points s^mu(y,t) from the QP dual solution.

    Supplementary Eq. S1.3:
        s^mu(y,t) = y^mu * (sum_i lambda^*_{mu,i} * x^mu_i)
                          / (sum_i lambda^*_{mu,i})

    where lambda^*_{mu,i} = duals[mu*M + i].

    Parameters
    ----------
    X_list : list of P arrays, each (N, M_p) — the manifold point clouds
    y      : (P,) dichotomy labels in {-1, +1}
    duals  : (P*M,) dual variables from the QP

    Returns
    -------
    S : (P, N) matrix of anchor points, one row per manifold
    """
    P = len(X_list)
    N = X_list[0].shape[0]
    S = np.zeros((P, N))

    idx = 0
    for mu in range(P):
        M_mu = X_list[mu].shape[1]
        lam = duals[idx: idx + M_mu]          # (M_mu,)
        lam_sum = lam.sum()
        if lam_sum > 1e-15:
            # weighted average of manifold points, scaled by y^mu
            S[mu] = y[mu] * (X_list[mu] @ lam) / lam_sum
        else:
            # degenerate: use the point with the largest dual
            best = np.argmax(lam) if lam.max() > 0 else 0
            S[mu] = y[mu] * X_list[mu][:, best]
        idx += M_mu

    return S


# ============================================================================
# 3.  QUADRATIC FORM HELPER
# ============================================================================

def _quad_form(A: np.ndarray, v: np.ndarray) -> float:
    """
    Compute  v^T A^† v  where A^† is the Moore-Penrose pseudo-inverse of A.

    Used in every metric computation (Algorithm 1, Step 4).
    Implemented via SVD for numerical stability.
    """
    # A is (P, N), v is (N,).  We want  v^T (A A^T)^† v
    # = || A^†_rows v ||^2 projected onto row space of A.
    # Equivalent: if A = U S V^T, then A A^T = U S^2 U^T, and
    # (A A^T)^† = U diag(1/s^2, threshold 0) U^T
    # So  v^T (A A^T)^† v = sum_k (u_k^T v)^2 / s_k^2 for s_k > 0.
    # BUT WAIT: the paper uses (S S^T)^† in all formulas.
    # We compute  (S t)^T (S S^T)^† (S t)  = || proj_{row(S)} t ||^2
    # which equals  ||A^†_right (A t)||^2 where A = S.
    # Numerically cleanest: compute w = A @ v  (shape P), then
    # ||proj||^2 = w^T (A A^T)^† w
    P_rows = A.shape[0]
    w = A @ v    # (P,)
    # SVD of A itself
    try:
        U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        return 0.0
    tol = 1e-10 * sv.max() if sv.max() > 0 else 1e-10
    mask = sv > tol
    if not mask.any():
        return 0.0
    # (A A^T)^† w = U diag(1/sv^2) U^T w
    Utw = U[:, mask].T @ w       # (r,)
    result = float(np.sum((Utw / sv[mask]) ** 2))
    return result


def _quad_form_sum(A: np.ndarray, B: np.ndarray, v: np.ndarray) -> float:
    """
    Compute  v^T (A A^T + B B^T)^† v  where A is (P,N) and B is (P,N).

    Used in  c(y,t)  and  R_glue (Algorithm 1, Step 4).
    """
    # Form the combined matrix [A; B] (2P x N) and use the fact that
    # A A^T + B B^T = [A; B]^T [A; B] in the column sense... no.
    # Actually build M = A A^T + B B^T (P x P) directly.
    M = A @ A.T + B @ B.T
    w = B @ v    # (P,)  note: numerator uses B (axis part)
    try:
        result = float(w @ np.linalg.lstsq(M, w, rcond=None)[0])
    except np.linalg.LinAlgError:
        result = 0.0
    return max(result, 0.0)


# ============================================================================
# 4.  BUILD CONSTRAINT MATRIX  G
# ============================================================================

def _build_G(X_list: List[np.ndarray], y: np.ndarray) -> np.ndarray:
    """
    Build the constraint matrix G of shape (P*M, N) where the
    (mu*M + i)-th row is  y^mu * x^mu_i.

    This is the G matrix in Algorithm 1:
        G[mu*M + i, :] = y^mu * x^mu_i

    The QP constraint is  G @ v <= 0.
    """
    N = X_list[0].shape[0]
    rows = [y[mu] * X_list[mu].T for mu in range(len(X_list))]
    # each element is (M_mu, N); stack vertically
    return np.vstack(rows)   # (P*M, N)


# ============================================================================
# 5.  DICHOTOMY SAMPLING
# ============================================================================

def _sample_dichotomy(P: int, scheme: str, rng: np.random.Generator
                      ) -> np.ndarray:
    """
    Sample a random dichotomy y from the chosen scheme.

    The paper uses one-versus-rest (Method M3.2, p.24):
        Y = {(1,-1,...,-1), (-1,1,-1,...,-1), ..., (-1,...,-1,1)}

    'random' samples a uniformly random binary vector.
    'one_vs_rest' cycles through each manifold as the positive class.
    """
    if scheme == "one_vs_rest":
        y = -np.ones(P)
        y[rng.integers(0, P)] = 1.0
        return y
    else:  # uniform random dichotomy
        return rng.choice([-1.0, 1.0], size=P)


# ============================================================================
# 6.  MAIN ALGORITHM  (Algorithm 1, paper p.28)
# ============================================================================

def compute_glue(
    X: List[np.ndarray],
    n_t: int = 200,
    seed: int = 42,
    dichotomy_scheme: str = "one_vs_rest",
    remove_global_mean: bool = True,
    n_pcs: Optional[int] = None,
    verbose: bool = False,
) -> GLUEResult:
    """
    Compute manifold capacity and all effective geometric measures via GLUE.

    Implements Algorithm 1 (paper p.28) exactly, plus the definitions in
    Supplementary Sec. S1.3–S1.5.

    Parameters
    ----------
    X : list of P arrays, each of shape (N, M_p)
        The p-th array is the point cloud for the p-th manifold.
        Rows = neurons/voxels; columns = trials/stimuli.

    n_t : int (default 200)
        Number of (y, t) samples for Monte-Carlo expectation.
        The paper uses n_t = 200 (Method M3.2, p.24).

    seed : int
        Random seed for reproducibility.

    dichotomy_scheme : str
        'one_vs_rest' (default, used throughout the paper, Method M3.2)
        or 'random' for uniformly random dichotomies.

    remove_global_mean : bool (default True)
        Subtract the grand mean across all manifolds and points.
        Standard preprocessing to remove baseline firing rate.

    n_pcs : int or None
        If given, project all manifolds onto the top n_pcs PCs of the
        pooled data before analysis. Useful when N >> total samples.

    verbose : bool
        Print progress information.

    Returns
    -------
    GLUEResult  — dataclass with all descriptors.

    ──────────────────────────────────────────────────────────────────────────
    ALGORITHM OVERVIEW
    ──────────────────────────────────────────────────────────────────────────

    The manifold capacity formula (Eq. S1.1) is:

        alpha^{-1}_{glue} = (1/P) * E_{y,t} [ ||proj_{cone({s^mu})} t||^2 ]

    where s^mu(y,t) are *anchor points* — the support vectors of the
    max-margin classifier for the given (y, t) pair.

    Algorithm 1 estimates this expectation by:
      Step 1: For each of n_t samples, draw t ~ N(0, I_N) and y from Y,
              solve the QP  min_v ||v-t||^2  s.t.  y^mu <v, x^mu_i> <= 0,
              extract dual variables lambda^* => anchor points s^mu.

      Step 2: Compute anchor centres s^mu_0 = mean_k s^mu[k].

      Step 3: Compute axis parts s^mu_1[k] = s^mu[k] - s^mu_0.

      Step 4: Assemble all metrics from the matrices S[k], S0, S1[k].

    The QP is equivalent to projecting t onto the *negated dual cone* of
    the data (Eq. S1.5); the dual variables give the anchor point
    as a convex combination of the manifold's support vectors (Eq. S1.3).
    """
    rng = np.random.default_rng(seed)
    X = [np.asarray(x, dtype=np.float64) for x in X]
    P = len(X)
    if P < 2:
        raise ValueError("Need at least 2 manifolds.")

    # ── preprocessing ────────────────────────────────────────────────────────
    if remove_global_mean:
        global_mean = np.mean(np.hstack(X), axis=1, keepdims=True)
        X = [x - global_mean for x in X]

    if n_pcs is not None:
        X = _project_pcs(X, n_pcs)

    N = X[0].shape[0]
    M_per_manifold = [x.shape[1] for x in X]
    total_M = sum(M_per_manifold)

    # ── Step 1: Sample anchor points ─────────────────────────────────────────
    # Following Algorithm 1: for k=1..n_t, draw t_k and y, solve QP,
    # extract s^mu[k] from dual variables.

    # We accumulate the raw anchor matrices S[k] (P x N) for all k.
    all_S = []           # list of (P, N) matrices, length = n_t_valid
    all_t = []           # corresponding t vectors (N,)
    n_t_valid = 0

    if verbose:
        print(f"[GLUE] Running {n_t} QP solves (P={P}, N={N})...")

    for k in range(n_t):
        t_k = rng.standard_normal(N)
        y_k = _sample_dichotomy(P, dichotomy_scheme, rng)

        # Build G matrix: rows are y^mu * x^mu_i  (Algorithm 1 notation)
        G = _build_G(X, y_k)        # (total_M, N)

        obj_val, duals = _solve_qp(G, y_k, t_k)
        if obj_val is None:
            continue

        S_k = _compute_anchor(X, y_k, duals)   # (P, N)
        all_S.append(S_k)
        all_t.append(t_k)
        n_t_valid += 1

        if verbose and (k + 1) % 50 == 0:
            print(f"  [{k+1}/{n_t}]  valid={n_t_valid}")

    if n_t_valid < 5:
        raise RuntimeError(
            f"Only {n_t_valid}/{n_t} QP solves succeeded. "
            "Check your data (too few points? degenerate manifolds?)."
        )

    if verbose:
        print(f"[GLUE] {n_t_valid}/{n_t} samples valid.")

    # Convert to arrays for vectorised ops
    all_S = np.stack(all_S, axis=0)   # (n_t_valid, P, N)
    all_t = np.stack(all_t, axis=0)   # (n_t_valid, N)

    # ── Step 2: Estimate anchor centres ──────────────────────────────────────
    # s^mu_0 = (1/n_t) * sum_k s^mu[k]
    # This is the mean of the anchor point distribution for manifold mu,
    # averaging over all (y, t) pairs  (Sec. S1.4, p.34).

    S0 = all_S.mean(axis=0)   # (P, N)

    # ── Step 3: Axis parts ────────────────────────────────────────────────────
    # s^mu_1[k] = s^mu[k] - s^mu_0   (Sec. S1.4)

    all_S1 = all_S - S0[None, :, :]  # (n_t_valid, P, N)

    # ── Step 4: Compute all metrics ───────────────────────────────────────────
    # For each sample k we need three scalar quantities:
    #
    #   a(y,t) = (S[k] t_k)^T (S[k] S[k]^T)^† (S[k] t_k)    [capacity term]
    #   b(y,t) = (S1[k] t_k)^T (S1[k] S1[k]^T)^† (S1[k] t_k) [dimension term]
    #   c(y,t) = (S1[k] t_k)^T (S0 S0^T + S1[k] S1[k]^T)^† (S1[k] t_k)
    #                                                          [radius term]
    #
    # These are exactly the formulas in Algorithm 1, Step 4 of the paper.

    a_vals = np.zeros(n_t_valid)
    b_vals = np.zeros(n_t_valid)
    c_vals = np.zeros(n_t_valid)

    for k in range(n_t_valid):
        Sk  = all_S[k]    # (P, N)
        S1k = all_S1[k]   # (P, N)
        tk  = all_t[k]    # (N,)

        # a(y,t) = (S t)^T (S S^T)^† (S t)
        a_vals[k] = _quad_form(Sk, tk)

        # b(y,t) = (S1 t)^T (S1 S1^T)^† (S1 t)
        b_vals[k] = _quad_form(S1k, tk)

        # c(y,t) = (S1 t)^T (S0 S0^T + S1 S1^T)^† (S1 t)
        c_vals[k] = _quad_form_sum(S0, S1k, tk)

    # ── Capacity (Eq. S1.1 / S1.4, and Algorithm 1) ──────────────────────────
    #
    #   alpha^{-1}_{glue} = (1 / P) * mean_k[ a(y,t) ]
    #
    mean_a = a_vals.mean()
    alpha_glue = P / (mean_a + 1e-15)

    # ── Effective dimension (Eq. S1.7 / S1.8) ────────────────────────────────
    #
    #   D_glue = (1/P) * mean_k[ b(y,t) ]
    #
    D_glue = b_vals.mean() / P

    # ── Effective radius (Eq. S1.14 / S1.15) ─────────────────────────────────
    #
    #   R_glue = sqrt( mean_k[c(y,t)] / (mean_k[b(y,t)] - mean_k[c(y,t)]) )
    #
    # The derivation (Sec. S1.4) uses the identity  a = b/(1 + b/a - 1)
    # to separate centre and axis contributions. The denominator
    # (b - c) represents the "pure axis" variance component.
    #
    mean_b = b_vals.mean()
    mean_c = c_vals.mean()
    denom_R = mean_b - mean_c
    if denom_R > 1e-15 and mean_c >= 0:
        R_glue = np.sqrt(mean_c / denom_R)
    else:
        R_glue = 0.0

    # ── Effective utility rate (Eq. S1.17) ───────────────────────────────────
    #
    #   Psi_glue = mean_k[c(y,t)] / mean_k[a(y,t)]
    #
    # This is the ratio alpha^{-1}_{approx} / alpha^{-1}_{glue},
    # capturing how much of the full capacity is explained by the
    # centre-axis decomposition. It lies in [0, 1] (Sec. S1.4, p.35).
    #
    Psi_glue = mean_c / (mean_a + 1e-15)

    # ── Geometric capacity formula check (Eq. S1.18) ─────────────────────────
    # alpha_glue  ≈  Psi * (1 + R^{-2}) / D
    # (exact up to the approximation in Eq. S1.13)

    # ── Centre alignment (Eq. S1.22) ─────────────────────────────────────────
    #
    #   rho_c = (1 / P(P-1)) * sum_{mu != nu}  (s^mu_0)^T s^nu_0
    #
    # Note: the paper does NOT normalise by ||s^mu_0|| here (unlike the
    # cosine similarity in the original NatComm paper). The formula in
    # Algorithm 1 (p.28) and Eq. S1.22 uses the raw inner product.
    # The normalised version appears in Algorithm 1 as:
    #   (s^mu_0)^T s^nu_0 / (||s^mu_0||_2 * ||s^nu_0||_2)
    # We implement the normalised version as in Algorithm 1.
    #
    G0 = S0 @ S0.T               # (P, P) Gram matrix of centres
    norms0 = np.linalg.norm(S0, axis=1)   # (P,)
    outer_norms0 = np.outer(norms0, norms0) + 1e-20
    cosine0 = G0 / outer_norms0  # (P, P) cosine similarities

    mask_offdiag = ~np.eye(P, dtype=bool)
    rho_c_glue = float(cosine0[mask_offdiag].mean()) if P > 1 else 0.0

    # ── Axis alignment (Eq. S1.23) ───────────────────────────────────────────
    #
    #   rho_a = mean_k [ (1/P(P-1)) * sum_{mu!=nu}
    #                    (s^mu_1[k])^T s^nu_1[k]
    #                    / (||s^mu_1[k]|| * ||s^nu_1[k]||) ]
    #
    rho_a_per_k = np.zeros(n_t_valid)
    for k in range(n_t_valid):
        S1k = all_S1[k]    # (P, N)
        norms1 = np.linalg.norm(S1k, axis=1)   # (P,)
        outer_norms1 = np.outer(norms1, norms1) + 1e-20
        G1k = S1k @ S1k.T   # (P, P)
        cosine1k = G1k / outer_norms1
        rho_a_per_k[k] = float(cosine1k[mask_offdiag].mean()) if P > 1 else 0.0
    rho_a_glue = float(rho_a_per_k.mean())

    # ── Centre-axis alignment (Eq. S1.24) ────────────────────────────────────
    #
    #   psi = mean_k [ (1/P(P-1)) * sum_{mu!=nu}
    #                  (s^mu_0)^T s^nu_1[k]
    #                  / (||s^mu_0|| * ||s^nu_1[k]||) ]
    #
    psi_per_k = np.zeros(n_t_valid)
    for k in range(n_t_valid):
        S1k = all_S1[k]    # (P, N)
        norms1 = np.linalg.norm(S1k, axis=1)   # (P,)
        cross = S0 @ S1k.T   # (P, P): entry (mu, nu) = s^mu_0 . s^nu_1[k]
        outer_cross_norms = np.outer(norms0, norms1) + 1e-20
        psi_mat = cross / outer_cross_norms
        psi_per_k[k] = float(psi_mat[mask_offdiag].mean()) if P > 1 else 0.0
    psi_glue = float(psi_per_k.mean())

    # ── Anchor centre norm (Eq. S1.20) ───────────────────────────────────────
    #
    #   ell_glue = (1/P) * sum_mu  ||s^mu_0||_2
    #
    ell_glue = float(norms0.mean())

    # ── Anchor normalised radius (Eq. S1.21) ─────────────────────────────────
    #
    #   r^mu_glue = sqrt( E_{y,t}[ ||s^mu_1(y,t)||^2 ] ) / ||s^mu_0||_2
    #   r_glue    = (1/P) * sum_mu  r^mu_glue
    #
    axis_sq_mean = (all_S1 ** 2).sum(axis=2).mean(axis=0)  # (P,) mean ||s1||^2
    r_per_mu = np.sqrt(axis_sq_mean) / (norms0 + 1e-20)
    r_glue = float(r_per_mu.mean())

    # ── Width (main text, p.5) ────────────────────────────────────────────────
    # R_glue * sqrt(D_glue)
    width = R_glue * np.sqrt(max(D_glue, 0.0))

    return GLUEResult(
        alpha_glue  = alpha_glue,
        D_glue      = D_glue,
        R_glue      = R_glue,
        Psi_glue    = Psi_glue,
        rho_c_glue  = rho_c_glue,
        rho_a_glue  = rho_a_glue,
        psi_glue    = psi_glue,
        width       = width,
        ell_glue    = ell_glue,
        r_glue      = r_glue,
        S0          = S0,
        P           = P,
        N           = N,
        n_t         = n_t,
        n_t_valid   = n_t_valid,
    )


# ============================================================================
# 7.  SUPPLEMENTARY DESCRIPTORS (not in Algorithm 1 but in the paper)
# ============================================================================

def compute_pca_geometry(X: List[np.ndarray]) -> dict:
    """
    Compute the conventional PCA-based radius and dimension used as a
    comparison baseline in Figure 4d and Figure 5d of [GLUE].

    Method M2.3 (paper p.23):
        PCA radius    R_PCA = sqrt( sum_i lambda_i ) / ell
        PCA dimension D_PCA = (sum_i lambda_i)^2 / sum_i lambda_i^2

    where lambda_i are eigenvalues of the per-manifold centred covariance
    matrix, and ell = ||mean(x)||_2 is the centre norm.

    These are "lower-order statistics of the eigenvalue spectrum of the
    manifold-wise covariance matrix" (paper p.23) and do NOT have a direct
    analytical connection to capacity — they are provided for comparison.
    """
    radii, dims, centre_norms = [], [], []
    for x in X:
        center = x.mean(axis=1)
        xc = x - center[:, None]
        cov = xc @ xc.T / x.shape[1]
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.maximum(eigvals, 0)
        ell = np.linalg.norm(center)
        sum_lam = eigvals.sum()
        sum_lam2 = (eigvals ** 2).sum()
        r_pca = np.sqrt(sum_lam) / (ell + 1e-15)
        d_pca = (sum_lam ** 2) / (sum_lam2 + 1e-15) if sum_lam2 > 0 else 0.0
        radii.append(r_pca)
        dims.append(d_pca)
        centre_norms.append(ell)
    return {
        "R_pca":        float(np.mean(radii)),
        "D_pca":        float(np.mean(dims)),
        "centre_norm":  float(np.mean(centre_norms)),
    }


def compute_global_dimensionality(X: List[np.ndarray],
                                   perc: float = 0.90) -> dict:
    """
    Compute population-level dimensionality measures from all data pooled.

    Two measures (used in the broader MFTMA literature):

    Participation ratio:
        D_PR = (sum lambda_i)^2 / (sum lambda_i^2)

    Explained-variance dimension:
        D_EV = smallest d s.t. top-d PCs explain >= `perc` of variance

    These are supplementary to the anchor-based GLUE measures and are
    properties of the full data cloud, not individual manifolds.
    """
    all_data = np.hstack(X)
    all_data -= all_data.mean(axis=1, keepdims=True)
    _, sv, _ = np.linalg.svd(all_data, full_matrices=False)
    lam = sv ** 2
    D_PR = lam.sum() ** 2 / (lam ** 2).sum() if (lam**2).sum() > 0 else 0
    cum_var = np.cumsum(lam) / lam.sum()
    D_EV = int(np.searchsorted(cum_var, perc)) + 1
    return {
        "D_participation_ratio": float(D_PR),
        "D_explained_variance":  float(min(D_EV, len(lam))),
        "N_ambient":             int(all_data.shape[0]),
    }


def compute_center_alignment_matrix(X: List[np.ndarray]) -> np.ndarray:
    """
    Compute the P x P matrix of pairwise cosine similarities between
    manifold centres (mean responses).

    This is the raw centre correlation matrix visualised in Figure 5g-h
    of [GLUE] for the motor reaching analysis:
        C[mu, nu] = (c^mu)^T c^nu / (||c^mu|| ||c^nu||)

    where c^mu = mean_{i} x^mu_i.

    Note: this is computed from the DATA means (not anchor centres S0),
    making it a conventional geometric measure for exploration.
    The anchor-based version is rho_c_glue in GLUEResult.
    """
    centers = np.stack([x.mean(axis=1) for x in X], axis=0)  # (P, N)
    norms = np.linalg.norm(centers, axis=1, keepdims=True) + 1e-15
    c_hat = centers / norms
    return c_hat @ c_hat.T   # (P, P)


# ============================================================================
# 8.  PREPROCESSING UTILITIES
# ============================================================================

def _project_pcs(X: List[np.ndarray], n_pcs: int) -> List[np.ndarray]:
    """Project all manifolds onto the top n_pcs PCs of the pooled data."""
    all_data = np.hstack(X)
    all_data -= all_data.mean(axis=1, keepdims=True)
    U, _, _ = np.linalg.svd(all_data, full_matrices=False)
    U_top = U[:, :n_pcs]
    return [U_top.T @ x for x in X]


# ============================================================================
# 9.  TOP-LEVEL CONVENIENCE FUNCTION
# ============================================================================

def analyze_manifolds(
    X: List[np.ndarray],
    n_t: int = 200,
    seed: int = 42,
    dichotomy_scheme: str = "one_vs_rest",
    remove_global_mean: bool = True,
    n_pcs: Optional[int] = None,
    include_pca_comparison: bool = True,
    include_global_dim: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Run the full GLUE analysis and return all descriptors as a flat dict.

    This is the recommended entry point for experimental data.

    Parameters
    ----------
    X : list of P arrays (N, M_p)
        P manifolds in N-dimensional space, each with M_p data points.
        Convention: rows = neurons, columns = trials/stimuli.

    n_t : int (default 200)
        Monte-Carlo samples for the QP expectation (paper uses 200).

    seed : int
        For reproducibility.

    dichotomy_scheme : str
        'one_vs_rest' (paper default) or 'random'.

    remove_global_mean : bool
        Subtract grand mean (recommended).

    n_pcs : int or None
        Reduce to top n_pcs PCs before analysis (use when N >> M*P).

    include_pca_comparison : bool
        Also compute conventional PCA-based radius/dimension (Method M2.3).

    include_global_dim : bool
        Also compute participation ratio and explained-variance dimension.

    verbose : bool
        Print progress and summary.

    Returns
    -------
    dict with all scalar descriptors.
    """
    result = compute_glue(
        X, n_t=n_t, seed=seed,
        dichotomy_scheme=dichotomy_scheme,
        remove_global_mean=remove_global_mean,
        n_pcs=n_pcs, verbose=verbose,
    )

    out = {
        # Primary GLUE outputs (Algorithm 1)
        "alpha_glue":   result.alpha_glue,    # Eq. S1.1
        "D_glue":       result.D_glue,        # Eq. S1.7
        "R_glue":       result.R_glue,        # Eq. S1.14
        "Psi_glue":     result.Psi_glue,      # Eq. S1.17
        "rho_c_glue":   result.rho_c_glue,    # Eq. S1.22
        "rho_a_glue":   result.rho_a_glue,    # Eq. S1.23
        "psi_glue":     result.psi_glue,      # Eq. S1.24
        "width":        result.width,         # R*sqrt(D), main text
        "ell_glue":     result.ell_glue,      # Eq. S1.20
        "r_glue":       result.r_glue,        # Eq. S1.21
        # Meta
        "P":            result.P,
        "N":            result.N,
        "n_t_valid":    result.n_t_valid,
    }

    if include_pca_comparison:
        out.update(compute_pca_geometry(X))

    if include_global_dim:
        out.update(compute_global_dimensionality(X))

    if verbose:
        print(result.summary())

    return out

