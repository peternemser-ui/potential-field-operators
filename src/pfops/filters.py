"""Fourier-domain grid transforms - the MAGMAP-equivalent filter set."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter
from .gridding import Grid


def _pad(z: np.ndarray, frac: float = 0.35):
    """Mirror-and-taper pad so the FFT sees a periodic, edge-matched field."""
    ny, nx = z.shape
    py, px = int(ny * frac), int(nx * frac)
    m = ~np.isfinite(z)
    f = z.astype(float).copy()
    if m.any():
        f[m] = np.nanmean(f)
        for _ in range(80):
            s = gaussian_filter(f, 2.0)
            f[m] = s[m]
    out = np.pad(f, ((py, py), (px, px)), mode="reflect")
    wy = np.hanning(2 * py) if py else np.array([])
    wx = np.hanning(2 * px) if px else np.array([])
    if py:
        ramp = np.ones(out.shape[0])
        ramp[:py], ramp[-py:] = wy[:py], wy[py:]
        out = out * ramp[:, None] + f.mean() * (1 - ramp)[:, None]
    if px:
        ramp = np.ones(out.shape[1])
        ramp[:px], ramp[-px:] = wx[:px], wx[px:]
        out = out * ramp[None, :] + f.mean() * (1 - ramp)[None, :]
    return out, (py, px), m


def _wavenumbers(shape, cell):
    ky = 2 * np.pi * np.fft.fftfreq(shape[0], cell)
    kx = 2 * np.pi * np.fft.fftfreq(shape[1], cell)
    KX, KY = np.meshgrid(kx, ky)
    return KX, KY, np.sqrt(KX ** 2 + KY ** 2)


def _apply(g: Grid, op, name: str) -> Grid:
    p, (py, px), mask = _pad(g.z)
    K = _wavenumbers(p.shape, g.cell)
    out = np.real(np.fft.ifft2(op(np.fft.fft2(p), *K)))
    out = out[py:py + g.z.shape[0], px:px + g.z.shape[1]] if (py or px) else out
    out[mask] = np.nan
    return g.like(out, name)


def reduce_to_pole(g: Grid, inc: float, dec: float, inc_mag: float | None = None,
                   dec_mag: float | None = None) -> Grid:
    """Transform the anomaly to what it would be with vertical field and magnetisation."""
    I, D = np.radians(inc), np.radians(dec)
    Im = np.radians(inc_mag if inc_mag is not None else inc)
    Dm = np.radians(dec_mag if dec_mag is not None else dec)

    def op(F, KX, KY, K):
        with np.errstate(invalid="ignore", divide="ignore"):
            th = np.arctan2(KY, KX)
            # direction cosines projected on the wavenumber plane
            a = np.sin(I) + 1j * np.cos(I) * np.cos(th - D)
            b = np.sin(Im) + 1j * np.cos(Im) * np.cos(th - Dm)
            den = a * b
            amp = np.abs(den)
            # amplitude-limited inverse to stabilise near the equator / strike direction
            floor = 0.10
            den = np.where(amp < floor, den / np.maximum(amp, 1e-9) * floor, den)
            H = 1.0 / den
        H[0, 0] = 1.0
        return F * H
    return _apply(g, op, "RTP")


def reduce_to_equator(g: Grid, inc: float, dec: float) -> Grid:
    I, D = np.radians(inc), np.radians(dec)

    def op(F, KX, KY, K):
        th = np.arctan2(KY, KX)
        a = np.sin(I) + 1j * np.cos(I) * np.cos(th - D)
        num = (np.cos(I) * np.cos(th - D)) ** 2
        den = a * a
        amp = np.abs(den)
        den = np.where(amp < 0.10, den / np.maximum(amp, 1e-9) * 0.10, den)
        H = num / den
        H[0, 0] = 1.0
        return F * H
    return _apply(g, op, "RTE")


def vertical_derivative(g: Grid, order: int = 1) -> Grid:
    return _apply(g, lambda F, KX, KY, K: F * K ** order, f"{order}VD")


def horizontal_derivative(g: Grid, axis: str = "x", order: int = 1) -> Grid:
    k = {"x": lambda KX, KY: KX, "y": lambda KX, KY: KY}[axis]
    return _apply(g, lambda F, KX, KY, K: F * (1j * k(KX, KY)) ** order, f"d{axis}{order}")


def upward_continue(g: Grid, h: float) -> Grid:
    return _apply(g, lambda F, KX, KY, K: F * np.exp(-K * h), f"UC{h:g}m")


def downward_continue(g: Grid, h: float, cutoff: float | None = None) -> Grid:
    """Downward continuation, low-pass stabilised (noise grows as exp(+kh))."""
    def op(F, KX, KY, K):
        H = np.exp(K * h)
        kc = cutoff if cutoff else np.pi / (4 * g.cell)
        return F * H * np.exp(-(K / kc) ** 4)
    return _apply(g, op, f"DC{h:g}m")


def total_horizontal_gradient(g: Grid) -> Grid:
    dx = horizontal_derivative(g, "x").z
    dy = horizontal_derivative(g, "y").z
    return g.like(np.hypot(dx, dy), "THG")


def analytic_signal(g: Grid) -> Grid:
    """3-D analytic signal amplitude - peaks over sources regardless of magnetisation."""
    dx = horizontal_derivative(g, "x").z
    dy = horizontal_derivative(g, "y").z
    dz = vertical_derivative(g, 1).z
    return g.like(np.sqrt(dx ** 2 + dy ** 2 + dz ** 2), "AS")


def tilt_derivative(g: Grid) -> Grid:
    """Tilt angle: normalises amplitude, its zero contour tracks source edges."""
    dx = horizontal_derivative(g, "x").z
    dy = horizontal_derivative(g, "y").z
    dz = vertical_derivative(g, 1).z
    return g.like(np.degrees(np.arctan2(dz, np.hypot(dx, dy))), "TDR")


def theta_map(g: Grid) -> Grid:
    dx = horizontal_derivative(g, "x").z
    dy = horizontal_derivative(g, "y").z
    dz = vertical_derivative(g, 1).z
    thg = np.hypot(dx, dy)
    return g.like(np.degrees(np.arccos(np.clip(thg / np.sqrt(thg ** 2 + dz ** 2), -1, 1))), "THETA")


def horizontal_tilt(g: Grid) -> Grid:
    """TDX - horizontal tilt, a sharper edge detector than TDR for deeper sources."""
    dx = horizontal_derivative(g, "x").z
    dy = horizontal_derivative(g, "y").z
    dz = vertical_derivative(g, 1).z
    return g.like(np.degrees(np.arctan2(np.hypot(dx, dy), np.abs(dz))), "TDX")


def pseudogravity(g: Grid, inc: float, dec: float, cs_scale: float = 1.0) -> Grid:
    """Pseudo-gravity: integrate the RTP field vertically (Poisson relation)."""
    rtp = reduce_to_pole(g, inc, dec)

    def op(F, KX, KY, K):
        H = np.zeros_like(K)
        nz = K > 0
        H[nz] = 1.0 / K[nz]
        return F * H * cs_scale
    return _apply(rtp, op, "PSG")


def apparent_susceptibility(g: Grid, inc: float, dec: float, thickness: float,
                            field: float, cutoff_cells: float = 2.0) -> Grid:
    """Apparent susceptibility of an equivalent slab of given thickness.

    Inverts the RTP field for the susceptibility of a laterally varying layer, which is
    the standard first-order "strength" product: k = F_rtp * 2 / (mu0-free SI slab).
    For a slab of thickness t magnetised by inducing field F, the RTP anomaly of a wide
    body is  dT = 2 * pi * k * F * (1 - exp(-k_r t)) / (2 * pi) -> k = dT / (F * S(k_r)).
    """
    rtp = reduce_to_pole(g, inc, dec)

    def op(F_, KX, KY, K):
        with np.errstate(divide="ignore", invalid="ignore"):
            S = (1.0 - np.exp(-K * thickness))
            H = np.where(K > 0, 1.0 / np.maximum(S, 1e-3), 0.0)
        kc = np.pi / (cutoff_cells * 2 * g.cell)
        return F_ * H * np.exp(-(K / kc) ** 4)
    out = _apply(rtp, op, "KAPPA")
    return out.like(out.z / field, "KAPPA")


def regional_residual(g: Grid, height: float):
    """Split into a regional (upward continued) and residual (near-surface) component."""
    reg = upward_continue(g, height)
    res = g.like(g.z - reg.z, f"residual<{height:g}m")
    return reg.like(reg.z, f"regional>{height:g}m"), res


def shaded_relief(g: Grid, azimuth: float = 315.0, altitude: float = 45.0,
                  vexag: float = 1.0) -> np.ndarray:
    z = g.z.astype(float)
    dy, dx = np.gradient(z * vexag, g.cell)
    slope = np.pi / 2 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, al = np.radians(360 - azimuth + 90), np.radians(altitude)
    return (np.sin(al) * np.sin(slope) +
            np.cos(al) * np.cos(slope) * np.cos(az - aspect))


def radial_power_spectrum(g: Grid, nbins: int = 60):
    """Radially averaged log power spectrum (input to Spector-Grant depth estimation)."""
    p, _, _ = _pad(g.z, 0.25)
    F = np.fft.fft2(p - np.nanmean(p))
    P = np.abs(F) ** 2
    KX, KY, K = _wavenumbers(p.shape, g.cell)
    k = K.ravel()
    pw = P.ravel()
    sel = k > 0
    k, pw = k[sel], pw[sel]
    kmax = np.pi / g.cell
    edges = np.linspace(0, kmax, nbins + 1)
    idx = np.digitize(k, edges) - 1
    kk, ll, cc = [], [], []
    for i in range(nbins):
        m = idx == i
        if m.sum() > 4:
            kk.append(k[m].mean())
            ll.append(np.log(pw[m].mean()))
            cc.append(int(m.sum()))
    return np.array(kk), np.array(ll), np.array(cc)
