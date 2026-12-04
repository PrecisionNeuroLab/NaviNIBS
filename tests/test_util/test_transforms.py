import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from NaviNIBS.util.Transforms import applyTransform, applyDirectionTransform, composeTransform, \
    concatenateTransforms, decomposeTransform, invertTransform


@pytest.fixture
def transfs() -> np.ndarray:
    rng = np.random.default_rng(0)
    rots = Rotation.random(5, random_state=rng).as_matrix()
    return np.stack([composeTransform(R, rng.normal(scale=100, size=3)) for R in rots])


@pytest.fixture
def pts() -> np.ndarray:
    return np.random.default_rng(1).normal(scale=50, size=(5, 3))


@pytest.mark.parametrize('doCheck', [True, False])
def test_singleTransformUnchanged(transfs, pts, doCheck):
    T = transfs[0]
    expected = (T[:3, :3] @ pts.T).T + T[:3, 3]
    assert np.allclose(applyTransform(T, pts, doCheck=doCheck), expected)
    assert applyTransform(T, pts[0], doCheck=doCheck).shape == (3,)
    assert np.allclose(applyTransform(T, pts[0], doCheck=doCheck), expected[0])
    assert np.allclose(applyDirectionTransform(T, pts, doCheck=doCheck), (T[:3, :3] @ pts.T).T)


@pytest.mark.parametrize('doCheck', [True, False])
def test_stackedTransforms_pairedPoints(transfs, pts, doCheck):
    result = applyTransform(transfs, pts, doCheck=doCheck)
    assert result.shape == pts.shape
    for i in range(len(transfs)):
        assert np.allclose(result[i], applyTransform(transfs[i], pts[i]))

    dirs = applyDirectionTransform(transfs, pts, doCheck=doCheck)
    for i in range(len(transfs)):
        assert np.allclose(dirs[i], applyDirectionTransform(transfs[i], pts[i]))


@pytest.mark.parametrize('pt', [np.asarray([1., 2., 3.]), np.asarray([[1., 2., 3.]])])
def test_stackedTransforms_broadcastPoint(transfs, pt):
    result = applyTransform(transfs, pt)
    assert result.shape == (len(transfs), 3)
    for i in range(len(transfs)):
        assert np.allclose(result[i], applyTransform(transfs[i], pt.reshape(3)))


def test_stackedTransforms_mismatchedCountRaises(transfs, pts):
    with pytest.raises(ValueError):
        applyTransform(transfs, pts[:3])


def test_stackedTransforms_strictCheckRaises(transfs, pts):
    bad = transfs.copy()
    bad[2, :3, :3] *= 2.  # not a rigid transform
    with pytest.raises(ValueError):
        applyTransform(bad, pts, doCheck=True)
    applyTransform(bad, pts, doCheck=False)  # no error


def test_concatenateAndApplyWithStack(transfs, pts):
    other = transfs[0]
    combined = concatenateTransforms([transfs, invertTransform(other)])
    assert combined.shape == transfs.shape
    result = applyTransform([transfs, invertTransform(other)], pts)
    for i in range(len(transfs)):
        assert np.allclose(result[i], applyTransform([transfs[i], invertTransform(other)], pts[i]))


def test_decomposeStack(transfs):
    R, t = decomposeTransform(transfs)
    assert R.shape == (len(transfs), 3, 3) and t.shape == (len(transfs), 3)
    R0, t0 = decomposeTransform(transfs[0])
    assert np.allclose(R[0], R0) and np.allclose(t[0], t0)
