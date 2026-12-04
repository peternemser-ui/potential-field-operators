"""Gridding: minimum curvature with tension, and equivalent-source levelling."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree, Delaunay


@dataclass
class Grid:
    z: np.ndarray            # (ny, nx), NaN outside the blanking distance
    x: np.ndarray            # cell-centre eastings  (nx,)
    y: np.ndarray            # cell-centre northings (ny,)
    cell: float
    epsg: int
    name: str = "grid"
    height: float | None = None

    @property
    def extent(self):
        h = self.cell / 2
        return [self.x[0] - h, self.x[-1] + h, self.y[0] - h, self.y[-1] + h]

    @property
    def shape(self):
        return self.z.shape

    def like(self, z, name=None):
        return Grid(z, self.x, self.y, self.cell, self.epsg, name or self.name, self.height)

    def stats(self):
        v = self.z[np.isfinite(self.z)]
        if v.size == 0:
            return {}
        return {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                "std": float(v.std()), "n": int(v.size)}


def minimum_curvature(e, n, v, cell: float, tension: float = 0.35,
                      blank: float | None = None, epsg: int = 0,
                      name: str = "grid", pad: float = 0.0) -> Grid:
    """Grid scattered data by minimising curvature subject to fitting the observations.

    Solves  min || W(Ag - v) ||^2 + lambda || L g ||^2  where L blends the biharmonic
    (minimum curvature) and Laplacian (tension) operators, exactly the family Briggs
    (1974) introduced and that Oasis montaj exposes as "minimum curvature with tension".
    """
    e, n, v = map(np.asarray, (e, n, v))
    x0, x1 = e.min() - pad, e.max() + pad
    y0, y1 = n.min() - pad, n.max() + pad
    nx = int(np.ceil((x1 - x0) / cell)) + 1
    ny = int(np.ceil((y1 - y0) / cell)) + 1
    gx = x0 + np.arange(nx) * cell
    gy = y0 + np.arange(ny) * cell
    N = nx * ny

    # bilinear observation operator
    fx = np.clip((e - x0) / cell, 0, nx - 1.001)
    fy = np.clip((n - y0) / cell, 0, ny - 1.001)
    i0, j0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    dy, dx = fy - i0, fx - j0
    rows = np.repeat(np.arange(len(v)), 4)
    cols = np.column_stack([(i0) * nx + j0, (i0) * nx + j0 + 1,
                            (i0 + 1) * nx + j0, (i0 + 1) * nx + j0 + 1]).ravel()
    wts = np.column_stack([(1 - dy) * (1 - dx), (1 - dy) * dx,
                           dy * (1 - dx), dy * dx]).ravel()
    A = sp.csr_matrix((wts, (rows, cols)), shape=(len(v), N))

    L = _laplacian(ny, nx)
    B = L.T @ L                                   # biharmonic
    scale = np.sqrt(len(v) / max(N, 1))
    lam_b = (1 - tension) * 0.5 * scale
    lam_t = tension * 5.0 * scale
    R = sp.vstack([lam_b * B, lam_t * L]).tocsr()

    M = sp.vstack([A, R]).tocsr()
    rhs = np.concatenate([v, np.zeros(R.shape[0])])
    sol = lsqr(M, rhs, atol=1e-8, btol=1e-8, iter_lim=4000)[0]
    z = sol.reshape(ny, nx)

    if blank:
        X, Y = np.meshgrid(gx, gy)
        d, _ = cKDTree(np.c_[e, n]).query(np.c_[X.ravel(), Y.ravel()], k=1)
        z = np.where(d.reshape(ny, nx) <= blank, z, np.nan)
    return Grid(z, gx, gy, cell, epsg, name)


def _laplacian(ny: int, nx: int) -> sp.csr_matrix:
    def d2(n):
        e = np.ones(n)
        m = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], shape=(n, n), format="lil")
        m[0, :3] = [1, -2, 1]
        m[-1, -3:] = [1, -2, 1]
        return sp.csr_matrix(m)
    Ix, Iy = sp.identity(nx), sp.identity(ny)
    return (sp.kron(Iy, d2(nx)) + sp.kron(d2(ny), Ix)).tocsr()


def equivalent_source_grid(e, n, alt, v, cell: float, datum: float,
                           depth: float = 30.0, damping: float = 1e-2,
                           blank: float | None = None, epsg: int = 0,
                           name: str = "grid", block: float | None = None) -> Grid:
    """Grid and reduce to a constant datum in one step using equivalent sources.

    Observations flown at varying altitude are explained by a layer of point dipole
    equivalents at a fixed depth; the fitted layer is then evaluated on a flat plane.
    This removes drape/altitude effects properly rather than by a constant gradient.
    """
    import harmonica as hm
    import verde as vd
    coords = (np.asarray(e), np.asarray(n), np.asarray(alt))
    eqs = hm.EquivalentSources(depth=depth, damping=damping, block_size=block)
    eqs.fit(coords, np.asarray(v))
    x0, x1 = np.min(e), np.max(e)
    y0, y1 = np.min(n), np.max(n)
    region = (x0, x1, y0, y1)
    grd = eqs.grid(coordinates=vd.grid_coordinates(region, spacing=cell,
                                                   extra_coords=datum),
                   data_names="v")
    z = np.asarray(grd["v"].values, float)
    gx = np.asarray(grd.easting.values, float)
    gy = np.asarray(grd.northing.values, float)
    if blank:
        X, Y = np.meshgrid(gx, gy)
        d, _ = cKDTree(np.c_[e, n]).query(np.c_[X.ravel(), Y.ravel()], k=1)
        z = np.where(d.reshape(z.shape) <= blank, z, np.nan)
    return Grid(z, gx, gy, cell, epsg, name, height=datum)


def survey_outline(e, n, buffer: float | None = None, resolution: float | None = None,
                   simplify: float | None = None) -> list[np.ndarray]:
    """Outline of the flown coverage.

    Rasterises the track, dilates it by one line spacing so adjacent lines merge into a
    single block, closes interior gaps, and traces the resulting boundary. This is far
    more stable than an alpha shape on line-oriented data, where the along-line sample
    spacing and the across-line spacing differ by an order of magnitude.
    """
    from scipy.ndimage import distance_transform_edt, binary_fill_holes, binary_closing
    e = np.asarray(e, float)
    n = np.asarray(n, float)
    if buffer is None:                      # default: a little over one line spacing
        buffer = max(_nn_spacing(e, n) * 1.6, 10.0)
    res = resolution or max(buffer / 6.0, 0.5)
    pad = buffer * 2.5
    x0, x1 = e.min() - pad, e.max() + pad
    y0, y1 = n.min() - pad, n.max() + pad
    nx = int(np.ceil((x1 - x0) / res)) + 1
    ny = int(np.ceil((y1 - y0) / res)) + 1
    occ = np.zeros((ny, nx), bool)
    j = np.clip(((e - x0) / res).astype(int), 0, nx - 1)
    i = np.clip(((n - y0) / res).astype(int), 0, ny - 1)
    occ[i, j] = True
    # connect consecutive fixes so fast segments do not leave gaps
    for a, b in zip(range(len(e) - 1), range(1, len(e))):
        if np.hypot(e[b] - e[a], n[b] - n[a]) > res:
            steps = int(np.hypot(e[b] - e[a], n[b] - n[a]) / res) + 1
            if steps < 500:
                jj = np.clip(((np.linspace(e[a], e[b], steps) - x0) / res).astype(int), 0, nx - 1)
                ii = np.clip(((np.linspace(n[a], n[b], steps) - y0) / res).astype(int), 0, ny - 1)
                occ[ii, jj] = True
    d = distance_transform_edt(~occ) * res
    mask = d <= buffer
    mask = binary_closing(mask, np.ones((3, 3)), iterations=2)
    mask = binary_fill_holes(mask)
    return _trace(mask.astype(float), x0, y0, res, simplify or res * 1.5)


def _nn_spacing(e, n) -> float:
    """Typical across-track spacing: median distance to the nearest point on another line."""
    pts = np.c_[e, n]
    if len(pts) < 10:
        return 10.0
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=min(12, len(pts)))
    return float(np.median(d[:, -1]))


def _trace(mask: np.ndarray, x0: float, y0: float, res: float,
           simplify: float) -> list[np.ndarray]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure()
    try:
        cs = plt.contour(mask, levels=[0.5])
        rings = []
        for path in cs.get_paths():
            for poly in path.to_polygons():
                if len(poly) < 4:
                    continue
                r = np.c_[x0 + poly[:, 0] * res, y0 + poly[:, 1] * res]
                r = _decimate(r, simplify)
                if _area(r) > (simplify * 4) ** 2:
                    rings.append(r)
    finally:
        plt.close(fig)
    rings.sort(key=lambda r: -_area(r))
    return rings


def _decimate(r: np.ndarray, tol: float) -> np.ndarray:
    """Drop vertices closer together than tol, keeping the ring closed."""
    keep = [0]
    for i in range(1, len(r)):
        if np.hypot(*(r[i] - r[keep[-1]])) >= tol:
            keep.append(i)
    out = r[keep]
    if not np.allclose(out[0], out[-1]):
        out = np.vstack([out, out[0]])
    return out


def _area(r: np.ndarray) -> float:
    x, y = r[:, 0], r[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def polygon_area_ha(rings) -> float:
    if not rings:
        return 0.0
    return _area(rings[0]) / 10000.0
