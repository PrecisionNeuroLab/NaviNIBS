import numpy as np
import pytest
import pyvista as pv

from NaviNIBS.util.HeadPointCoverage import computeHeadPointCoverage


@pytest.fixture
def sphere() -> pv.PolyData:
    return pv.Sphere(radius=80., theta_resolution=90, phi_resolution=90)


def test_distance_zeroAtPointsAndIncreasesAway(sphere):
    vertices = np.asarray(sphere.points)
    pts = vertices[[100, 2000]]
    dists = computeHeadPointCoverage(vertices, pts, metric='distance')

    assert dists.shape == (sphere.n_points,)
    assert dists[100] == pytest.approx(0.)
    assert dists[2000] == pytest.approx(0.)

    expected = np.minimum(np.linalg.norm(vertices - pts[0], axis=1),
                          np.linalg.norm(vertices - pts[1], axis=1))
    assert np.allclose(dists, expected)


def test_density_isolatedPointCountsAsOne(sphere):
    vertices = np.asarray(sphere.points)
    pt = vertices[[1234]]  # exactly coincident with a vertex
    density = computeHeadPointCoverage(vertices, pt, metric='density', densitySigma=10.)
    assert density[1234] == pytest.approx(1.)

    # zero beyond truncation radius
    d = np.linalg.norm(vertices - pt[0], axis=1)
    assert np.all(density[d > 30. + 1e-6] == 0.)

    # matches gaussian kernel within truncation radius
    within = d <= 30.
    assert np.allclose(density[within], np.exp(-d[within] ** 2 / (2 * 10. ** 2)))


def test_density_clusterSums(sphere):
    vertices = np.asarray(sphere.points)
    N = 7
    pts = np.repeat(vertices[[500]], N, axis=0)
    density = computeHeadPointCoverage(vertices, pts, metric='density')
    assert density[500] == pytest.approx(N)


def test_noPoints(sphere):
    vertices = np.asarray(sphere.points)
    empty = np.zeros((0, 3))
    assert np.all(np.isinf(computeHeadPointCoverage(vertices, empty, metric='distance')))
    assert np.all(computeHeadPointCoverage(vertices, empty, metric='density') == 0.)


def test_coverageColormap_strengthAndStart():
    from matplotlib.colors import to_rgb
    from NaviNIBS.util.HeadPointCoverage import makeCoverageColormap

    base = '#d9a5b2'
    colors = (base, '#8e5cc4', '#3b1470')
    baseRGB = np.asarray(to_rgb(base))
    endRGB = np.asarray(to_rgb(colors[-1]))

    def rgb(cmap, x):
        return np.asarray(cmap(x)[:3])

    # full strength, no start offset: endpoints match input colors
    cmap = makeCoverageColormap(colors, base)
    assert np.allclose(rgb(cmap, 0.), baseRGB, atol=1/255)
    assert np.allclose(rgb(cmap, 1.), endRGB, atol=1/255)

    # zero strength: everything is base color
    cmap = makeCoverageColormap(colors, base, strength=0.)
    for x in (0., 0.5, 1.):
        assert np.allclose(rgb(cmap, x), baseRGB, atol=1/255)

    # half strength: top color halfway between base and end color
    cmap = makeCoverageColormap(colors, base, strength=0.5)
    assert np.allclose(rgb(cmap, 1.), (baseRGB + endRGB) / 2, atol=1/255)

    # start fraction: base color held up to start, then ramps; top unchanged
    cmap = makeCoverageColormap(colors, base, startFraction=0.5)
    for x in (0., 0.25, 0.49):
        assert np.allclose(rgb(cmap, x), baseRGB, atol=1/255)
    assert not np.allclose(rgb(cmap, 0.75), baseRGB, atol=1/255)
    assert np.allclose(rgb(cmap, 1.), endRGB, atol=1/255)

    with pytest.raises(ValueError):
        makeCoverageColormap(colors, base, startFraction=1.)
