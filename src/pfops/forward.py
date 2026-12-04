"""Analytic forward models - used for synthetic tests, QA and survey design.

Conventions used throughout magsurvey:
  * a right-handed frame with x east, y north, z POSITIVE UP
  * the observation plane sits at z = 0, sources at negative z
  * "depth" always means metres below the observation plane, i.e. -z_source
"""
from __future__ import annotations
import numpy as np

MU0_4PI = 1e-7


def _unit(inc_deg: float, dec_deg: float) -> np.ndarray:
    """Field unit vector in (east, north, up) for a given inclination/declination."""
    I, D = np.radians(inc_deg), np.radians(dec_deg)
    return np.array([np.cos(I) * np.sin(D), np.cos(I) * np.cos(D), -np.sin(I)])


def dipole_tmi(x, y, z, source, moment, inc, dec):
    """Total-field anomaly of a point dipole, projected on the ambient field.

    moment is the dipole moment magnitude (A m^2 equivalent); the returned anomaly is
    the component of the dipole field along the ambient field direction, which is what
    a total-field magnetometer measures for anomalies much smaller than the main field.
    """
    f = _unit(inc, dec)
    m = moment * f
    rx = np.asarray(x, float) - source[0]
    ry = np.asarray(y, float) - source[1]
    rz = np.asarray(z, float) - source[2]
    r = np.sqrt(rx ** 2 + ry ** 2 + rz ** 2)
    r = np.where(r < 1e-6, 1e-6, r)
    rhat = np.stack([rx / r, ry / r, rz / r], axis=-1)
    mr = rhat @ m
    B = (3 * mr[..., None] * rhat - m) / r[..., None] ** 3
    return B @ f


def sphere_tmi(x, y, z, centre, radius, susceptibility, field_nT, inc, dec):
    """Uniformly magnetised sphere - equivalent to a dipole at its centre."""
    volume = 4 / 3 * np.pi * radius ** 3
    moment = susceptibility * field_nT * volume / (4 * np.pi)
    return dipole_tmi(x, y, z, centre, moment * 4 * np.pi, inc, dec)


def prism_tmi(x, y, z, x0, x1, y0, y1, z0, z1, susceptibility, field_nT, inc, dec,
              max_cell: float | None = None, max_cells: int = 60):
    """Rectangular prism, approximated by a regular grid of dipoles.

    The subdivision is chosen from the depth to the top of the body: a dipole lattice
    only behaves like a continuous body when its spacing is well under the observation
    distance, so max_cell defaults to one third of the depth to the top face.
    """
    depth_top = min(abs(z0), abs(z1))
    if max_cell is None:
        max_cell = max(depth_top / 3.0, 1.0)

    def axis(a, b):
        n = int(np.clip(np.ceil(abs(b - a) / max_cell), 1, max_cells))
        step = (b - a) / n
        return a + step * (np.arange(n) + 0.5), abs(step)

    xs, sx = axis(x0, x1)
    ys, sy = axis(y0, y1)
    zs, sz = axis(z0, z1)
    dv = sx * sy * sz
    out = np.zeros(np.broadcast(np.asarray(x), np.asarray(y), np.asarray(z)).shape)
    m = susceptibility * field_nT * dv / (4 * np.pi)
    for cx in xs:
        for cy in ys:
            for cz in zs:
                out = out + dipole_tmi(x, y, z, (cx, cy, cz), m * 4 * np.pi, inc, dec)
    return out


def channel_model(x, y, z, path, width, depth_top, depth_bottom, susceptibility,
                  field_nT, inc, dec, n_seg: int = 24):
    """A sinuous channel: a ribbon of magnetic fill traced along a polyline."""
    path = np.asarray(path, float)
    t = np.linspace(0, 1, n_seg + 1)
    tp = np.linspace(0, 1, len(path))
    cx = np.interp(t, tp, path[:, 0])
    cy = np.interp(t, tp, path[:, 1])
    out = np.zeros(np.broadcast(np.asarray(x), np.asarray(y), np.asarray(z)).shape)
    for i in range(n_seg):
        mx, my = (cx[i] + cx[i + 1]) / 2, (cy[i] + cy[i + 1]) / 2
        seg = np.hypot(cx[i + 1] - cx[i], cy[i + 1] - cy[i])
        vol = seg * width * (depth_bottom - depth_top)
        m = susceptibility * field_nT * vol / (4 * np.pi)
        out = out + dipole_tmi(x, y, z, (mx, my, -(depth_top + depth_bottom) / 2),
                               m * 4 * np.pi, inc, dec)
    return out


def survey_grid(nx=120, ny=140, cell=3.0, x0=0.0, y0=0.0):
    x = x0 + np.arange(nx) * cell
    y = y0 + np.arange(ny) * cell
    X, Y = np.meshgrid(x, y)
    return X, Y, x, y


def synthetic_flight(bounds, line_spacing=12.5, sample_spacing=5.0, altitude=40.0,
                     azimuth=0.0, alt_noise=0.0, seed=0):
    """Simulate a drone flight pattern over a block: returns e, n, alt arrays."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = bounds
    th = np.radians(azimuth)
    ux, uy = np.sin(th), np.cos(th)       # along-line
    vx, vy = np.cos(th), -np.sin(th)      # across-line
    L = np.hypot(x1 - x0, y1 - y0)
    nlines = int(max(np.hypot(x1 - x0, y1 - y0) / line_spacing, 2))
    es, ns, al = [], [], []
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i in range(nlines):
        off = (i - nlines / 2) * line_spacing
        npts = int(L / sample_spacing)
        s = np.linspace(-L / 2, L / 2, npts)
        if i % 2:
            s = s[::-1]
        e = cx + off * vx + s * ux
        n = cy + off * vy + s * uy
        keep = (e >= x0) & (e <= x1) & (n >= y0) & (n <= y1)
        es.append(e[keep])
        ns.append(n[keep])
        al.append(np.full(keep.sum(), altitude) + rng.normal(0, alt_noise, keep.sum()))
    return np.concatenate(es), np.concatenate(ns), np.concatenate(al)
