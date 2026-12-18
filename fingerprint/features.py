"""Hand-crafted window features for the Random Forest baseline (first used in an early pilot)."""
import numpy as np
from scipy import stats as sstats


def feats_1d(x):
    """Hand-crafted features for one 1-D series: moments, percentiles, FFT band energies, autocorrelations."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 8 or not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    f = [x.mean(), x.std(), x.min(), x.max(), *np.percentile(x, [10, 25, 50, 75, 90]),
         np.percentile(x, 75) - np.percentile(x, 25), sstats.skew(x) if x.std() > 0 else 0.0, sstats.kurtosis(x) if x.std() > 0 else 0.0]
    xc = x - x.mean()
    spec = np.abs(np.fft.rfft(xc)) ** 2
    edges = np.unique(np.logspace(0, np.log10(max(2, len(spec) - 1)), 9).astype(int))
    tot = spec.sum() + 1e-12
    f += [spec[edges[i]:edges[i + 1]].sum() / tot for i in range(len(edges) - 1)] + [0.0] * (8 - (len(edges) - 1))
    den = (xc * xc).sum() + 1e-12
    for lag in (1, 2, 5, 10, 20):
        f.append((xc[:-lag] * xc[lag:]).sum() / den if len(x) > lag else 0.0)
    return f
