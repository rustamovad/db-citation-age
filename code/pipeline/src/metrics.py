"""Metrics M1-M6, M10 from the project plan (section 8). Definitions follow Singh et al. (ACL 2023)."""
import numpy as np

OLD_THRESHOLD = 10  # Verstak et al. 2014


def unique_references(cited_ids):
    """M1: number of distinct cited papers."""
    return len(set(cited_ids))


def aoc(citing_year, cited_year):
    """M2: age of citation."""
    return citing_year - cited_year


def aocs(citing_year, cited_years):
    return np.array([aoc(citing_year, y) for y in cited_years], dtype=float)


def maoc(citing_year, cited_years):
    """M3: mean age of citation of one paper."""
    return float(aocs(citing_year, cited_years).mean())


def aoc_distribution(ages, max_age=30):
    """M4 (one paper): % of citations at each age 0..max_age (denominator = all citations)."""
    ages = np.asarray(ages)
    return np.array([100.0 * (ages == a).sum() / len(ages) for a in range(max_age + 1)])


def peak_and_half_life(dist):
    """M4: peak age, and first age after the peak where the share is <= half the peak share."""
    peak = int(np.argmax(dist))
    half = next((a for a in range(peak, len(dist)) if dist[a] <= dist[peak] / 2), None)
    return peak, half


def cad_index(maocs):
    """M5: CAD = 1 - sum_ij |x_i - x_j| / (2 N^2 mean), i.e. 1 - Gini (Singh et al. Eq. 3)."""
    x = np.asarray(maocs, dtype=float)
    n = len(x)
    diff = np.abs(x[:, None] - x[None, :]).sum()
    return float(1 - diff / (2 * n * n * x.mean()))


def share_old(ages, threshold=OLD_THRESHOLD):
    """M6 (one paper): fraction of citations with AoC >= threshold."""
    ages = np.asarray(ages)
    return float((ages >= threshold).mean())


def spread(ages):
    """M10: (std, IQR) of one paper's AoC values; no division by the mean."""
    ages = np.asarray(ages, dtype=float)
    q75, q25 = np.percentile(ages, [75, 25])
    return float(ages.std()), float(q75 - q25)
