"""Validation against analytic forward models.

Geophysics code is easy to get subtly wrong - a sign convention or a factor of 2 pi
produces output that still looks plausible. Every transform here is therefore checked
against a source whose response is known in closed form.
"""
import numpy as np
import pytest

from pfops.forward import sphere_tmi, prism_tmi, survey_grid, channel_model
from pfops.gridding import Grid, minimum_curvature, survey_outline, polygon_area_ha
from pfops import filters as flt
from pfops import interpretation as itp

INC, DEC, FIELD = 66.39, 9.05, 51292.5


def sphere_grid(depth=25.0, cell=2.0, n=160, radius=8.0, k=0.05, inc=INC, dec=DEC):
    X, Y, x, y = survey_grid(n, n, cell)
    cx, cy = x.mean(), y.mean()
    z = sphere_tmi(X, Y, 0.0, (cx, cy, -depth), radius, k, FIELD, inc, dec)
    return Grid(z, x, y, cell, 32613, "syn", None), cx, cy


# ------------------------------------------------------------------ filters
def test_upward_continuation_matches_analytic():
    """Continuing a sphere's field up 20 m must equal the field computed at 20 m."""
    g, cx, cy = sphere_grid()
    h = 20.0
    uc = flt.upward_continue(g, h)
    X, Y, x, y = survey_grid(160, 160, 2.0)
    exact = sphere_tmi(X, Y, h, (cx, cy, -25.0), 8.0, 0.05, FIELD, INC, DEC)
    c = slice(40, 120)
    rel = np.abs(uc.z[c, c] - exact[c, c]).max() / np.abs(exact[c, c]).max()
    assert rel < 0.02, f"upward continuation off by {rel:.1%}"


def test_upward_continuation_reduces_amplitude():
    g, _, _ = sphere_grid()
    amp = [np.nanmax(np.abs(flt.upward_continue(g, h).z)) for h in (0.1, 10, 30, 60)]
    assert all(a > b for a, b in zip(amp, amp[1:])), "amplitude must decay with height"


def test_downward_then_upward_is_near_identity():
    g, _, _ = sphere_grid(depth=40.0)
    back = flt.upward_continue(flt.downward_continue(g, 10.0), 10.0)
    c = slice(50, 110)
    rel = np.nanmax(np.abs(back.z[c, c] - g.z[c, c])) / np.nanmax(np.abs(g.z[c, c]))
    assert rel < 0.15


def test_rtp_is_identity_at_the_pole():
    """With a vertical field the RTP operator must do nothing."""
    g, _, _ = sphere_grid(inc=90.0, dec=0.0)
    r = flt.reduce_to_pole(g, 90.0, 0.0)
    c = slice(40, 120)
    rel = np.nanmax(np.abs(r.z[c, c] - g.z[c, c])) / np.nanmax(np.abs(g.z[c, c]))
    assert rel < 0.05


def test_rtp_centres_and_makes_anomaly_positive():
    """At mid-latitude the TMI low disappears and the peak sits over the source."""
    g, cx, cy = sphere_grid(depth=25.0)
    r = flt.reduce_to_pole(g, INC, DEC)
    iy, ix = np.unravel_index(np.nanargmax(r.z), r.z.shape)
    assert np.hypot(r.x[ix] - cx, r.y[iy] - cy) < 4 * g.cell
    # a positive-susceptibility body must be dominantly positive after RTP
    assert np.nanmax(r.z) > 4 * abs(np.nanmin(r.z))


def test_analytic_signal_peaks_over_source():
    g, cx, cy = sphere_grid()
    a = flt.analytic_signal(g)
    iy, ix = np.unravel_index(np.nanargmax(a.z), a.z.shape)
    assert np.hypot(a.x[ix] - cx, a.y[iy] - cy) < 3 * g.cell
    assert np.nanmin(a.z) >= 0.0, "analytic signal amplitude is non-negative"


def test_analytic_signal_position_is_magnetisation_independent():
    """The point of the analytic signal: its peak does not move with inclination."""
    pos = []
    for inc in (30.0, 60.0, 90.0):
        g, cx, cy = sphere_grid(inc=inc, dec=0.0)
        a = flt.analytic_signal(g)
        iy, ix = np.unravel_index(np.nanargmax(a.z), a.z.shape)
        pos.append((a.x[ix] - cx, a.y[iy] - cy))
    spread = np.ptp(np.array(pos), axis=0).max()
    assert spread < 4 * 2.0


def test_tilt_derivative_is_bounded_and_zero_near_edges():
    g, _, _ = sphere_grid()
    t = flt.tilt_derivative(g)
    v = t.z[np.isfinite(t.z)]
    assert v.min() >= -90.001 and v.max() <= 90.001
    assert (np.abs(v) < 5).any(), "tilt must cross zero somewhere over the source edge"


def test_vertical_derivative_sign_convention():
    """|k| corresponds to d/dz with z positive DOWN - Euler depends on this."""
    g, _, _ = sphere_grid(inc=90.0, dec=0.0)
    vd = flt.vertical_derivative(g, 1)
    iy, ix = np.unravel_index(np.nanargmax(np.abs(g.z)), g.z.shape)
    assert np.sign(vd.z[iy, ix]) == np.sign(g.z[iy, ix])


def test_derivative_sharpens_short_wavelengths():
    shallow, _, _ = sphere_grid(depth=8.0)
    deep, _, _ = sphere_grid(depth=60.0)
    r_shallow = np.nanmax(np.abs(flt.vertical_derivative(shallow, 1).z)) / np.nanmax(np.abs(shallow.z))
    r_deep = np.nanmax(np.abs(flt.vertical_derivative(deep, 1).z)) / np.nanmax(np.abs(deep.z))
    assert r_shallow > r_deep


def test_regional_residual_sums_back_to_the_original():
    g, _, _ = sphere_grid()
    reg, res = flt.regional_residual(g, 30.0)
    assert np.allclose(np.nan_to_num(reg.z + res.z), np.nan_to_num(g.z), atol=1e-6)


# -------------------------------------------------------------------- depth
@pytest.mark.parametrize("depth", [10.0, 25.0, 50.0])
def test_euler_recovers_sphere_depth(depth):
    """SI=3 is the correct structural index for a dipole/sphere."""
    g, cx, cy = sphere_grid(depth=depth, cell=2.0, n=160)
    sol = itp.euler_deconvolution(g, structural_index=3.0, window=12, step=3,
                                  max_depth_error=0.30)
    assert len(sol) > 10, "expected a population of accepted solutions"
    est = np.median(sol.depth)
    assert abs(est - depth) / depth < 0.05, f"Euler depth {est:.1f} vs true {depth}"
    assert np.median(np.hypot(sol.e - cx, sol.n - cy)) < 3 * g.cell


def test_euler_wrong_structural_index_biases_depth():
    """Using SI=2 on a dipole should under-estimate - a known, expected behaviour."""
    g, _, _ = sphere_grid(depth=25.0)
    s3 = itp.euler_deconvolution(g, 3.0, window=12, step=3, max_depth_error=0.30)
    s2 = itp.euler_deconvolution(g, 2.0, window=12, step=3, max_depth_error=0.30)
    assert np.median(s2.depth) < np.median(s3.depth)


def test_euler_rejects_poorly_conditioned_windows():
    """A flat field carries no source information and must yield nothing."""
    x = np.arange(120) * 3.0
    g = Grid(np.zeros((120, 120)) + 5.0, x, x, 3.0, 32613, "flat", None)
    assert len(itp.euler_deconvolution(g, 1.0, window=10, step=5)) == 0


def test_spi_tracks_depth_monotonically():
    """SPI is a relative indicator; assert ordering, not absolute value."""
    est = []
    for d in (10.0, 25.0, 60.0):
        g, _, _ = sphere_grid(depth=d, cell=2.0, n=160)
        sp = itp.source_parameter_imaging(g)
        est.append(np.nanmedian(sp.z[70:90, 70:90]))
    assert est[0] < est[1] < est[2], f"SPI not monotonic in depth: {est}"


def test_spectral_depth_orders_two_populations():
    """A deep body plus a shallow body should produce two spectral slopes."""
    X, Y, x, y = survey_grid(180, 180, 3.0)
    cx, cy = x.mean(), y.mean()
    deep = sphere_tmi(X, Y, 0.0, (cx - 90, cy, -80.0), 25.0, 0.05, FIELD, INC, DEC)
    shal = sphere_tmi(X, Y, 0.0, (cx + 60, cy, -8.0), 4.0, 0.05, FIELD, INC, DEC)
    g = Grid(deep + shal, x, y, 3.0, 32613, "two", None)
    out = itp.spectral_depth(g)["ensembles"]
    assert len(out) >= 2
    assert out[0]["depth_m"] > out[1]["depth_m"], "low wavenumbers must give the deeper estimate"


# ----------------------------------------------------------------- strength
def test_susceptibility_scales_with_anomaly_amplitude():
    a = itp.susceptibility_from_amplitude(np.array([100.0]), np.array([20.0]), FIELD)
    b = itp.susceptibility_from_amplitude(np.array([200.0]), np.array([20.0]), FIELD)
    assert np.isclose(b[0] / a[0], 2.0)


def test_apparent_susceptibility_positive_over_positive_body():
    g, _, _ = sphere_grid(inc=90.0, dec=0.0, depth=15.0)
    k = flt.apparent_susceptibility(g, 90.0, 0.0, 10.0, FIELD)
    c = slice(60, 100)
    assert np.nanmax(k.z[c, c]) > 0


def test_hotspots_find_the_planted_sources():
    X, Y, x, y = survey_grid(180, 180, 3.0)
    truth = [(x.mean() - 120, y.mean() - 90), (x.mean() + 100, y.mean() + 60)]
    z = sum(sphere_tmi(X, Y, 0.0, (a, b, -15.0), 6.0, 0.06, FIELD, INC, DEC)
            for a, b in truth)
    g = Grid(z, x, y, 3.0, 32613, "multi", None)
    h = itp.hotspots(g, flt.analytic_signal(g), flt.tilt_derivative(g),
                     percentile=97.0, spi=itp.source_parameter_imaging(g))
    assert len(h) >= 2
    for a, b in truth:
        assert (np.hypot(h.e - a, h.n - b) < 15).any(), f"missed source at {a:.0f},{b:.0f}"


# ----------------------------------------------------------------- gridding
def test_minimum_curvature_reproduces_a_smooth_field():
    rng = np.random.default_rng(3)
    e = rng.uniform(0, 300, 900)
    n = rng.uniform(0, 300, 900)
    f = lambda a, b: 40 * np.sin(a / 60) * np.cos(b / 70)
    g = minimum_curvature(e, n, f(e, n), cell=5.0, tension=0.3, epsg=32613)
    E, N = np.meshgrid(g.x, g.y)
    err = np.nanmax(np.abs(g.z - f(E, N)))
    assert err < 4.0, f"gridding error {err:.2f} nT"


def test_grid_honours_the_blanking_distance():
    rng = np.random.default_rng(1)
    e = rng.uniform(0, 200, 300)
    n = rng.uniform(0, 200, 300)
    g = minimum_curvature(e, n, np.ones(300), cell=4.0, blank=10.0, epsg=32613, pad=60)
    assert np.isnan(g.z).any(), "cells far from data must be blanked"


def test_survey_outline_area_matches_a_rectangular_block():
    from pfops.forward import synthetic_flight
    e, n, _ = synthetic_flight((0, 400, 0, 600), line_spacing=12.5, sample_spacing=5.0)
    rings = survey_outline(e, n, buffer=15.0)
    area = polygon_area_ha(rings)
    assert 20.0 < area < 34.0, f"outline area {area:.1f} ha not close to 24 ha"


def test_survey_outline_is_closed():
    from pfops.forward import synthetic_flight
    e, n, _ = synthetic_flight((0, 300, 0, 300), line_spacing=10.0)
    for r in survey_outline(e, n, buffer=12.0):
        assert np.allclose(r[0], r[-1])


# ------------------------------------------------------------------ channel
def test_channel_is_detected_as_a_linear_feature():
    """The target geometry: a sinuous magnetic channel must show as continuous strike."""
    X, Y, x, y = survey_grid(160, 160, 4.0)
    path = [(50, 80), (200, 180), (350, 300), (500, 460)]
    z = channel_model(X, Y, 0.0, path, width=25.0, depth_top=4.0, depth_bottom=15.0,
                      susceptibility=0.04, field_nT=FIELD, inc=INC, dec=DEC)
    g = Grid(z, x, y, 4.0, 32613, "chan", None)
    a = flt.analytic_signal(g)
    hi = a.z > np.nanpercentile(a.z, 96)
    ys, xs = np.nonzero(hi)
    # a channel is elongate: the principal axes of its high-amplitude cloud differ
    cov = np.cov(np.c_[x[xs], y[ys]].T)
    w = np.linalg.eigvalsh(cov)
    assert w[1] / w[0] > 3.0, f"expected an elongate feature, axis ratio {w[1]/w[0]:.1f}"
