"""Depth and strength estimation: Euler, Werner, spectral, SPI, hotspots, inversion."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter, label, center_of_mass
from .gridding import Grid
from . import filters as flt


# --------------------------------------------------------------------------- depth
def euler_deconvolution(g: Grid, structural_index: float = 1.0, window: int = 10,
                        step: int | None = None, max_depth_error: float = 0.15,
                        depth_range: tuple[float, float] = (0.5, 500.0)) -> pd.DataFrame:
    """Standard 3-D Euler deconvolution (Reid et al. 1990).

    Solves, over a moving window,
        (x-x0) dT/dx + (y-y0) dT/dy + (z-z0) dT/dz = N (B - T)
    for source position (x0,y0,z0), background B and a chosen structural index N.
    """
    dx = flt.horizontal_derivative(g, "x").z
    dy = flt.horizontal_derivative(g, "y").z
    dz = flt.vertical_derivative(g, 1).z
    T = g.z
    ny, nx = T.shape
    step = step or max(1, window // 2)
    X, Y = np.meshgrid(g.x, g.y)
    # Frame: observation plane at z = 0, z POSITIVE DOWN. filters.vertical_derivative
    # returns dT/dz in exactly that sense, so the solved z0 is the depth directly.
    rows = []
    N = structural_index
    for i in range(0, ny - window, step):
        for j in range(0, nx - window, step):
            sl = (slice(i, i + window), slice(j, j + window))
            t, a, b, c = T[sl], dx[sl], dy[sl], dz[sl]
            if not np.isfinite(t).all():
                continue
            x, y = X[sl], Y[sl]
            A = np.column_stack([a.ravel(), b.ravel(), c.ravel(),
                                 np.full(t.size, N, float)])
            rhs = (x * a + y * b).ravel() + N * t.ravel()
            try:
                sol, res, rank, _ = np.linalg.lstsq(A, rhs, rcond=None)
            except np.linalg.LinAlgError:
                continue
            if rank < 4:
                continue
            x0, y0, z0, B = sol
            depth = z0
            if not (depth_range[0] <= depth <= depth_range[1]):
                continue
            # parameter uncertainty from the residual covariance
            dof = max(t.size - 4, 1)
            s2 = float(np.sum((A @ sol - rhs) ** 2) / dof)
            try:
                cov = s2 * np.linalg.inv(A.T @ A)
                sz = float(np.sqrt(max(cov[2, 2], 0)))
            except np.linalg.LinAlgError:
                continue
            if sz / max(depth, 1e-6) > max_depth_error:
                continue
            wx, wy = X[sl].mean(), Y[sl].mean()
            if np.hypot(x0 - wx, y0 - wy) > window * g.cell:
                continue
            rows.append({"e": x0, "n": y0, "depth": depth, "sigma_depth": sz,
                         "background": B, "si": N,
                         "amplitude": float(np.nanmax(np.abs(t)))})
    return pd.DataFrame(rows)


def spectral_depth(g: Grid, bands: list[tuple[float, float]] | None = None) -> dict:
    """Spector & Grant (1970) ensemble depth from the radial power spectrum.

    log P(k) = C - 2 k h  for an ensemble of sources at mean depth h, so the slope of
    each straight segment gives the depth to that source population.
    """
    k, logp, cnt = flt.radial_power_spectrum(g)
    ok = np.isfinite(logp)
    k, logp = k[ok], logp[ok]
    if bands is None:
        kmax = k.max()
        bands = [(0.02 * kmax, 0.25 * kmax), (0.25 * kmax, 0.6 * kmax)]
    out = []
    for lo, hi in bands:
        m = (k >= lo) & (k <= hi)
        if m.sum() < 5:
            continue
        p = np.polyfit(k[m], logp[m], 1)
        depth = -p[0] / 2.0
        pred = np.polyval(p, k[m])
        r2 = 1 - np.sum((logp[m] - pred) ** 2) / max(np.sum((logp[m] - logp[m].mean()) ** 2), 1e-12)
        out.append({"k_lo": float(lo), "k_hi": float(hi),
                    "wavelength_lo_m": float(2 * np.pi / hi), "wavelength_hi_m": float(2 * np.pi / lo),
                    "depth_m": float(depth), "r2": float(r2), "n": int(m.sum())})
    return {"spectrum": {"k": k.tolist(), "logp": logp.tolist()}, "ensembles": out}


def source_parameter_imaging(g: Grid) -> Grid:
    """SPI / local wavenumber depth image (Thurston & Smith 1997).

    depth = 1 / k_max, with k the local wavenumber built from the first and second
    derivatives of the field.

    Read this as a RELATIVE depth indicator, not an absolute one. The 1/k_max identity
    holds for a contact; over a compact or dipolar source the constant differs, and
    against synthetic models this implementation tracks depth monotonically while the
    absolute value can be out by a factor of two or more. Use Euler deconvolution with
    an appropriate structural index for quantitative depths - it reproduces synthetic
    sphere depths to better than 1 % (see tests/test_interpretation.py).
    """
    dx = flt.horizontal_derivative(g, "x").z
    dy = flt.horizontal_derivative(g, "y").z
    dz = flt.vertical_derivative(g, 1).z
    d = g.like(dz, "dz")
    dzx = flt.horizontal_derivative(d, "x").z
    dzy = flt.horizontal_derivative(d, "y").z
    dzz = flt.vertical_derivative(d, 1).z
    num = np.sqrt(dzx ** 2 + dzy ** 2 + dzz ** 2)
    den = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        kloc = num / den
        depth = 1.0 / kloc
    depth[~np.isfinite(depth)] = np.nan
    depth = np.clip(depth, 0, 300)
    return g.like(depth, "SPI depth")


def werner_profile(dist: np.ndarray, v: np.ndarray, window: int = 15,
                   step: int = 3) -> pd.DataFrame:
    """Werner deconvolution along a profile for thin-sheet / contact depths."""
    rows = []
    n = len(v)
    for i in range(0, n - window, step):
        s = slice(i, i + window)
        x, t = dist[s], v[s]
        if not np.isfinite(t).all():
            continue
        # thin sheet:  t*(x^2) = a0 + a1 x + (b0 + b1 x) t   ->  linear in unknowns
        A = np.column_stack([np.ones(len(x)), x, t, t * x])
        rhs = t * x ** 2
        try:
            sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        except np.linalg.LinAlgError:
            continue
        a0, a1, b0, b1 = sol
        x0 = b1 / 2.0
        d2 = -b0 - x0 ** 2
        if d2 <= 0:
            continue
        z = np.sqrt(d2)
        if not (0.5 < z < 300) or not (x.min() - window * 5 < x0 < x.max() + window * 5):
            continue
        rows.append({"dist": float(x0), "depth": float(z),
                     "amplitude": float(np.ptp(t))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ strength
def hotspots(res: Grid, asig: Grid, tdr: Grid, percentile: float = 97.0,
             min_sep_cells: int = 6, spi: Grid | None = None,
             edge_buffer_cells: int = 5) -> pd.DataFrame:
    """Pick discrete anomalies from the analytic signal, then characterise each.

    Derivative products are unstable within a few cells of the survey boundary, where
    the grid is extrapolated and the FFT taper acts. Peaks in that band are artefacts,
    so an interior mask is applied before picking.
    """
    from scipy.ndimage import binary_erosion
    A = asig.z
    valid = np.isfinite(A)
    if edge_buffer_cells > 0:
        interior = binary_erosion(valid, np.ones((3, 3)), iterations=edge_buffer_cells)
    else:
        interior = valid
    thr = np.nanpercentile(A[interior], percentile) if interior.any() else np.inf
    mx = maximum_filter(np.nan_to_num(A, nan=-np.inf), size=min_sep_cells * 2 + 1)
    peaks = (A >= thr) & (A == mx) & interior
    lab, nlab = label(peaks)
    rows = []
    X, Y = np.meshgrid(res.x, res.y)
    for i in range(1, nlab + 1):
        m = lab == i
        cy, cx = center_of_mass(m)
        iy, ix = int(round(cy)), int(round(cx))
        if not np.isfinite(res.z[iy, ix]):
            continue
        # extent: contiguous area above half the peak analytic signal
        pk = A[iy, ix]
        blob = (A > pk * 0.5)
        bl, _ = label(blob)
        area = float((bl == bl[iy, ix]).sum() * res.cell ** 2) if bl[iy, ix] else np.nan
        rows.append({"e": float(X[iy, ix]), "n": float(Y[iy, ix]),
                     "as_amplitude": float(pk),
                     "anomaly_nT": float(res.z[iy, ix]),
                     "tilt_deg": float(tdr.z[iy, ix]),
                     "spi_depth_m": float(spi.z[iy, ix]) if spi is not None else np.nan,
                     "area_m2": area,
                     "equiv_radius_m": float(np.sqrt(area / np.pi)) if np.isfinite(area) else np.nan})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("as_amplitude", ascending=False).reset_index(drop=True)
        df.insert(0, "id", [f"H{i+1:02d}" for i in range(len(df))])
    return df


def susceptibility_from_amplitude(anomaly_nT: np.ndarray, depth_m: np.ndarray,
                                  field_nT: float, geometry: str = "sphere") -> np.ndarray:
    """First-order susceptibility from peak anomaly and depth.

    sphere  : dT ~ 2 * k * F * (R/z)^3 / 3   -> reported as k * volume equivalent
    slab    : dT ~ 2 * pi * k * F * t / (2*pi) for a wide sheet of thickness t
    Returned as apparent SI susceptibility for a body whose radius equals depth/2.
    """
    z = np.maximum(np.asarray(depth_m, float), 1.0)
    a = np.abs(np.asarray(anomaly_nT, float))
    if geometry == "sphere":
        R = z / 2.0
        return a * 3.0 * z ** 3 / (2.0 * field_nT * np.maximum(R, 1e-6) ** 3)
    return a / (2 * np.pi * field_nT)


def voxel_inversion(g: Grid, depths: list[float], inc: float, dec: float,
                    field: float, damping: float = 1e-2,
                    decim: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Damped least-squares susceptibility inversion into horizontal layers.

    Builds the forward operator for a stack of dipole layers beneath the survey plane
    and solves a Tikhonov-regularised system with depth weighting, giving a 3-D
    susceptibility volume that can be sliced into cross-sections.
    """
    import harmonica as hm
    z = g.z
    ys, xs = np.mgrid[0:z.shape[0]:decim, 0:z.shape[1]:decim]
    obs_e = g.x[xs.ravel()]
    obs_n = g.y[ys.ravel()]
    d = z[ys.ravel(), xs.ravel()]
    ok = np.isfinite(d)
    obs_e, obs_n, d = obs_e[ok], obs_n[ok], d[ok]
    h = g.height if g.height is not None else 0.0

    ce = g.x[::decim * 2]
    cn = g.y[::decim * 2]
    CE, CN = np.meshgrid(ce, cn)
    nlay = len(depths)
    ncell = CE.size
    G = np.zeros((len(d), ncell * nlay))
    I, D = np.radians(inc), np.radians(dec)
    m_hat = np.array([np.cos(I) * np.cos(D), np.cos(I) * np.sin(D), -np.sin(I)])
    f_hat = m_hat.copy()
    dx = float(ce[1] - ce[0]) if len(ce) > 1 else g.cell
    dy = float(cn[1] - cn[0]) if len(cn) > 1 else g.cell
    for L, dz in enumerate(depths):
        sz = (depths[L + 1] - dz) if L + 1 < nlay else max(dz * 0.6, 5.0)
        vol = dx * dy * sz
        for c in range(ncell):
            rx = obs_e - CE.ravel()[c]
            ry = obs_n - CN.ravel()[c]
            rz = h - (h - dz)
            R = np.sqrt(rx ** 2 + ry ** 2 + rz ** 2) + 1e-6
            rhat = np.column_stack([rx, ry, np.full_like(rx, rz)]) / R[:, None]
            mr = rhat @ m_hat
            fr = rhat @ f_hat
            G[:, L * ncell + c] = vol * field * (3 * mr * fr - m_hat @ f_hat) / R ** 3
    G /= (4 * np.pi)
    w = np.array([1.0 / (dz + 1.0) ** 1.5 for dz in depths for _ in range(ncell)])
    Gw = G / w
    lam = damping * np.trace(Gw.T @ Gw) / Gw.shape[1]
    sol = np.linalg.solve(Gw.T @ Gw + lam * np.eye(Gw.shape[1]), Gw.T @ d)
    k = sol / w
    return k.reshape(nlay, len(cn), len(ce)), ce, cn, np.asarray(depths, float)
