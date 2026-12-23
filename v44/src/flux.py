"""Flux de retour à la moyenne (D2F). Neuf séries calculées sur les seuls cours d'actions :
huit portefeuilles dont les poids sont les rendements centrés des séances passées (tranches de retards
(1,1),(2,4),(5,9),(10,19),(20,39),(40,59),(60,119),(120,249)), gross = 1, et la dispersion transversale du jour.
Chaque série est standardisée sur la période 2008-01-02..2025-12-31 (la dispersion est seulement recentrée),
mise à l'échelle de l'écart-type journalier médian d'un titre, puis multipliée par KAPPA."""
import numpy as np
BUCKETS = [(1,1),(2,4),(5,9),(10,19),(20,39),(40,59),(60,119),(120,249)]
KAPPA = 3.0
PER0, PER1 = np.datetime64('2008-01-02'), np.datetime64('2025-12-31')

def build(dates, ret, member):
    T, N = ret.shape
    R = np.where(np.isfinite(ret), ret, np.nan).astype(np.float64)
    M = member & np.isfinite(R)
    cnt = M.sum(1)
    mu = np.where(cnt > 0, np.nansum(np.where(M, R, 0), 1) / np.maximum(cnt, 1), 0)
    Cc = np.where(M, R - mu[:, None], 0.0)                 # rendements centrés dans l'univers du jour
    cs = np.vstack([np.zeros((1, N)), np.cumsum(Cc, 0)])  # sommes cumulées pour les tranches
    F = np.full((T, 9), np.nan)
    Rz = np.where(M, R, 0.0)
    for t in range(250, T):
        for b, (a, z) in enumerate(BUCKETS):
            w = cs[t - a + 1] - cs[t - z]                  # somme des Cc sur t-z..t-a
            w = w * M[t]
            g = np.abs(w).sum()
            if g > 0: F[t, b] = (w / g) @ Rz[t]
        if cnt[t] > 1: F[t, 8] = np.std(R[t][M[t]])
    inper = (dates >= PER0) & (dates <= PER1) & np.isfinite(F).all(1)
    mean = F[inper].mean(0); sd = F[inper].std(0)
    Z = (F - np.r_[np.zeros(8), mean[8]]) / sd             # dispersion : recentrée puis divisée ; huit autres : divisées
    # échelle : écart-type journalier médian d'un titre sur la période
    sdi = np.nanstd(np.where(M & ((dates >= PER0) & (dates <= PER1))[:, None], R, np.nan), axis=0)
    scale = np.nanmedian(sdi)
    return Z * scale * KAPPA, dict(mean=mean.tolist(), sd=sd.tolist(), scale=float(scale))
