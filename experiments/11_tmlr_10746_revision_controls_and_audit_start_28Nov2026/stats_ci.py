"""Valid batch-level U-statistic uncertainty estimation for Task2Vec diversity."""
from __future__ import annotations

import numpy as np
from scipy import stats


def upper_tri_values(distance_matrix: np.ndarray) -> np.ndarray:
    D = np.asarray(distance_matrix, dtype=np.float64)
    iu = np.triu_indices_from(D, k=1)
    return D[iu]


def u_stat_jackknife(distance_matrix: np.ndarray, alpha: float = 0.05) -> dict:
    """Exact leave-one-batch-out jackknife variance and t-CI for degree-2 U-statistic."""
    D = np.asarray(distance_matrix, dtype=np.float64)
    n = D.shape[0]
    if n < 3:
        raise ValueError(f"Need n >= 3 batches, got {n}")
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    total_sum = float(D.sum())
    mu = total_sum / (n * (n - 1))
    row_sums = D.sum(axis=1)
    loo_means = (total_sum - 2.0 * row_sums) / ((n - 1) * (n - 2))
    jack_var = ((n - 1.0) / n) * float(np.sum((loo_means - np.mean(loo_means)) ** 2))
    se = float(np.sqrt(max(jack_var, 0.0)))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    pair_std = float(np.std(upper_tri_values(D), ddof=1))
    return {
        "n_batches": int(n),
        "n_pairs": int(n * (n - 1) // 2),
        "mean": mu,
        "se_jack": se,
        "ci_jack_low": mu - t_crit * se,
        "ci_jack_high": mu + t_crit * se,
        "pair_std": pair_std,
    }


def u_stat_bootstrap(
    distance_matrix: np.ndarray, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05
) -> dict:
    """Batch-level bootstrap CI resampling independent batch indices with replacement."""
    D = np.asarray(distance_matrix, dtype=np.float64)
    n = D.shape[0]
    if n < 3:
        raise ValueError(f"Need n >= 3 batches, got {n}")
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    mu = float(D.sum() / (n * (n - 1)))
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = D[np.ix_(idx, idx)]
        mask = idx[:, None] != idx[None, :]
        boot_vals[b] = float(sub[mask].mean()) if mask.any() else mu
    lo, hi = np.quantile(boot_vals, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": mu,
        "se_boot": float(np.std(boot_vals, ddof=1)),
        "ci_boot_low": float(lo),
        "ci_boot_high": float(hi),
    }


def two_sample_u_stat_diff(
    D_a: np.ndarray, D_b: np.ndarray, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05
) -> dict:
    """Two-sample batch-level difference (mean_A - mean_B) with jackknife Wald + bootstrap CI & p-val."""
    ja = u_stat_jackknife(D_a, alpha=alpha)
    jb = u_stat_jackknife(D_b, alpha=alpha)
    diff = ja["mean"] - jb["mean"]
    se_diff = float(np.sqrt(ja["se_jack"] ** 2 + jb["se_jack"] ** 2))
    z = diff / se_diff if se_diff > 0 else np.inf
    p_wald = float(2.0 * (1.0 - stats.norm.cdf(abs(z)))) if np.isfinite(z) else 0.0

    Da = 0.5 * (np.asarray(D_a, dtype=np.float64) + np.asarray(D_a, dtype=np.float64).T)
    Db = 0.5 * (np.asarray(D_b, dtype=np.float64) + np.asarray(D_b, dtype=np.float64).T)
    np.fill_diagonal(Da, 0.0)
    np.fill_diagonal(Db, 0.0)
    na, nb = Da.shape[0], Db.shape[0]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ia = rng.integers(0, na, size=na)
        ib = rng.integers(0, nb, size=nb)
        sa = Da[np.ix_(ia, ia)]
        sb = Db[np.ix_(ib, ib)]
        ma_mask = ia[:, None] != ia[None, :]
        mb_mask = ib[:, None] != ib[None, :]
        ma = float(sa[ma_mask].mean()) if ma_mask.any() else float(Da.sum() / (na * (na - 1)))
        mb = float(sb[mb_mask].mean()) if mb_mask.any() else float(Db.sum() / (nb * (nb - 1)))
        diffs[b] = ma - mb
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    # Two-sided bootstrap p-value via centered null shift
    p_boot = float(np.mean(np.abs(diffs - np.mean(diffs)) >= abs(diff)))
    return {
        "diff": float(diff),
        "se_diff_jack": se_diff,
        "ci_boot_low": float(lo),
        "ci_boot_high": float(hi),
        "p_wald": p_wald,
        "p_boot": p_boot,
    }


def batch_scalar_ci(values: np.ndarray | list[float], n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Mean, SE, t-95% CI, and bootstrap 95% CI across independent batch-level scalar metrics."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    mu = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean(x[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n_batches": int(n),
        "mean": mu,
        "se": se,
        "ci_t_low": mu - t_crit * se,
        "ci_t_high": mu + t_crit * se,
        "ci_boot_low": float(lo),
        "ci_boot_high": float(hi),
    }


def summarize_distance_matrix(D: np.ndarray, name: str = "", seed: int = 42) -> dict:
    j = u_stat_jackknife(D)
    b = u_stat_bootstrap(D, seed=seed)
    return {
        "name": name,
        "n_batches": j["n_batches"],
        "n_pairs": j["n_pairs"],
        "mean": j["mean"],
        "se_jack": j["se_jack"],
        "ci_jack_low": j["ci_jack_low"],
        "ci_jack_high": j["ci_jack_high"],
        "se_boot": b["se_boot"],
        "ci_boot_low": b["ci_boot_low"],
        "ci_boot_high": b["ci_boot_high"],
        "pair_std": j["pair_std"],
    }
