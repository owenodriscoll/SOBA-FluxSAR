import numpy as np
from scipy.stats import pearsonr, spearmanr, wasserstein_distance


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def scores(y_true, y_pred):
    """R2, Pearson r, Spearman rho, RMSE, bias (pred - true), W1, n on finite pairs."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    t, p = y_true[ok], y_pred[ok]
    if len(t) < 3:
        return dict(n=len(t))
    return dict(
        n=int(len(t)),
        r2=float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)),
        r=float(pearsonr(t, p).statistic),
        rho=float(spearmanr(t, p).statistic),
        rmse=float(np.sqrt(np.mean((t - p) ** 2))),
        bias=float(np.mean(p - t)),
        w1=float(wasserstein_distance(t, p)),
    )
