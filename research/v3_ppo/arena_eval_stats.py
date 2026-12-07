"""Statistics for ``arena_eval``: paired world-bootstrap CIs and Bradley-Terry Elo.

Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

import numpy as np

from research.v3_ppo.arena_eval_common import DEFAULT_BT_PRIOR_WINS


def _bootstrap_ratio_and_diff_ci(
    num_a: np.ndarray,
    num_b: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float]:
    """Compute point estimates and 95% world-bootstrap CIs for ``A/(A+B)`` and ``A - B``."""
    e_cnt = int(num_a.shape[0])
    tot_a = float(num_a.sum())
    tot_b = float(num_b.sum())
    denom = tot_a + tot_b
    share_pt = tot_a / denom if denom > 0.0 else 0.5
    diff_per_world_pt = float((num_a - num_b).mean()) if e_cnt > 0 else 0.0

    if e_cnt <= 1 or n_bootstrap <= 0:
        return {
            "share_a": round(share_pt, 6),
            "share_a_ci95_low": round(share_pt, 6),
            "share_a_ci95_high": round(share_pt, 6),
            "diff_a_minus_b_total": round(tot_a - tot_b, 4),
            "diff_a_minus_b_per_world": round(diff_per_world_pt, 4),
            "diff_per_world_ci95_low": round(diff_per_world_pt, 4),
            "diff_per_world_ci95_high": round(diff_per_world_pt, 4),
        }

    rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFF_FFFF_FFFF_FFFF))
    idx = rng.integers(0, e_cnt, size=(int(n_bootstrap), e_cnt))
    bs_a = num_a[idx].sum(axis=1)
    bs_b = num_b[idx].sum(axis=1)
    bs_denom = bs_a + bs_b
    bs_share = np.where(bs_denom > 0.0, bs_a / np.maximum(bs_denom, 1e-12), 0.5)
    bs_diff_pw = (bs_a - bs_b) / float(e_cnt)

    s_lo, s_hi = np.percentile(bs_share, [2.5, 97.5])
    d_lo, d_hi = np.percentile(bs_diff_pw, [2.5, 97.5])
    return {
        "share_a": round(share_pt, 6),
        "share_a_ci95_low": round(float(s_lo), 6),
        "share_a_ci95_high": round(float(s_hi), 6),
        "diff_a_minus_b_total": round(tot_a - tot_b, 4),
        "diff_a_minus_b_per_world": round(diff_per_world_pt, 4),
        "diff_per_world_ci95_low": round(float(d_lo), 4),
        "diff_per_world_ci95_high": round(float(d_hi), 4),
    }


def fit_bradley_terry_elo(
    wins_matrix: np.ndarray,
    games_matrix: np.ndarray,
    *,
    prior_wins: float = DEFAULT_BT_PRIOR_WINS,
    anchor_mean_elo: float = 1500.0,
    max_iter: int = 2000,
    tol: float = 1e-12,
) -> np.ndarray:
    """Fit regularized Bradley-Terry ratings on Elo scale (``400 * log10(pi)``, mean ``1500``).

    Uses Hunter's minorization-maximization (MM) fixed-point iteration with symmetric ``prior_wins``
    pseudo-counts between every played pair so ratings remain finite and unique even under complete
    separation (e.g., ``32-0`` world sweeps).
    """
    m_cnt = int(wins_matrix.shape[0])
    if m_cnt == 0:
        return np.zeros((0,), dtype=np.float64)
    if m_cnt == 1:
        return np.array([anchor_mean_elo], dtype=np.float64)

    played = (games_matrix > 0) & (~np.eye(m_cnt, dtype=bool))
    w_reg = wins_matrix.astype(np.float64).copy()
    n_reg = games_matrix.astype(np.float64).copy()
    if prior_wins > 0.0:
        w_reg = np.where(played, w_reg + float(prior_wins), 0.0)
        n_reg = np.where(played, n_reg + 2.0 * float(prior_wins), 0.0)

    pi = np.ones((m_cnt,), dtype=np.float64)
    win_totals = w_reg.sum(axis=1)
    for _ in range(int(max_iter)):
        denom_mat = pi[:, None] + pi[None, :]
        inv_sum = np.where(n_reg > 0.0, n_reg / np.maximum(denom_mat, 1e-30), 0.0).sum(axis=1)
        next_pi = np.where(inv_sum > 0.0, np.maximum(win_totals, 1e-30) / inv_sum, pi)
        # Geometric mean normalization keeps log-ratings centered without drift
        log_next = np.log(np.maximum(next_pi, 1e-30))
        log_next -= log_next.mean()
        next_pi = np.exp(np.clip(log_next, -50.0, 50.0))
        if float(np.max(np.abs(np.log(next_pi) - np.log(pi)))) < tol:
            pi = next_pi
            break
        pi = next_pi

    elo = anchor_mean_elo + 400.0 * (np.log10(pi) - np.mean(np.log10(pi)))
    return elo
