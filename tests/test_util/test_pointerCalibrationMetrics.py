import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from NaviNIBS.util.PointerCalibrationMetrics import (
    calculatePointerCalibrationMetrics,
    calculateOrientationCoverage,
    solvePivotCalibrationLinearLeastSquares,
    _circularRange,
)
from NaviNIBS.util.Transforms import applyTransform, composeTransform


trueTip = np.asarray([0., 0., -150.])  # in tracker space; shaft axis (tip -> tracker origin) is +z
truePivot = np.asarray([10., 20., 300.])  # in camera space


def _makeSample(swing: Rotation, twistDeg: float, tip=trueTip, pivot=truePivot) -> np.ndarray:
    """
    Tracker pose with given swing (applied in camera space) and twist about tracker shaft axis, positioned so that
    the tip lies exactly at pivot.
    """
    R = (swing * Rotation.from_euler('z', twistDeg, degrees=True)).as_matrix()
    rotTransf = composeTransform(R)
    return composeTransform(R, pivot - applyTransform(rotTransf, tip))


@pytest.fixture
def samples() -> np.ndarray:
    # first sample has no swing, so twists of others relative to it are exactly the specified twists
    spec = [
        (Rotation.identity(), 0.),
        (Rotation.from_euler('x', 60, degrees=True), 90.),
        (Rotation.from_euler('x', -60, degrees=True), -90.),
        (Rotation.from_euler('y', 30, degrees=True), 45.),
        (Rotation.from_euler('y', -30, degrees=True), -45.),
    ]
    return np.stack([_makeSample(sw, tw) for sw, tw in spec])


def test_perfectSamples_zeroResidual(samples):
    metrics = calculatePointerCalibrationMetrics(samples, trueTip)
    assert metrics.nSamples == len(samples)
    assert np.allclose(metrics.pivotPoint, truePivot)
    assert metrics.rmsResidual == pytest.approx(0., abs=1e-9)
    assert metrics.maxResidual == pytest.approx(0., abs=1e-9)
    assert metrics.tipUncertainty == pytest.approx(0., abs=1e-9)


def test_linearLeastSquaresRecoversTipAndPivot(samples):
    tip, pivot = solvePivotCalibrationLinearLeastSquares(samples)
    assert np.allclose(tip, trueTip)
    assert np.allclose(pivot, truePivot)


def test_wrongTipHasLargerResidual(samples):
    good = calculatePointerCalibrationMetrics(samples, trueTip)
    bad = calculatePointerCalibrationMetrics(samples, trueTip + np.asarray([0., 2., 3.]))
    assert bad.rmsResidual > good.rmsResidual + 1.
    assert bad.tipUncertainty > good.tipUncertainty


def test_outlierSampleIsWorst(samples):
    samples = samples.copy()
    samples[3, :3, 3] += [2., 0., 0.]  # sample where contact slipped by 2 mm
    metrics = calculatePointerCalibrationMetrics(samples, trueTip)
    assert metrics.iMaxResidual == 3
    assert metrics.maxResidual == pytest.approx(2., abs=0.5)
    assert np.isfinite(metrics.tipUncertainty) and metrics.tipUncertainty > 0


def test_orientationCoverage(samples):
    coverage = calculateOrientationCoverage(samples, shaftAxisInTracker=-trueTip)
    assert coverage.tiltRanges[0] == pytest.approx(120., abs=1e-6)
    assert coverage.tiltRanges[1] == pytest.approx(60., abs=1e-6)
    assert coverage.twistRange == pytest.approx(180., abs=1e-6)

    # metrics should estimate shaft direction from data and arrive at same coverage, regardless of candidate tip
    metrics = calculatePointerCalibrationMetrics(samples, trueTip + 5.)
    assert metrics.coverage.tiltRanges[0] == pytest.approx(120., abs=1e-3)
    assert metrics.coverage.twistRange == pytest.approx(180., abs=1e-3)


def test_twistOnly_tipUnconstrained():
    # rotating only about the shaft cannot constrain tip location along the shaft
    samples = np.stack([_makeSample(Rotation.identity(), tw) for tw in (0., 60., 120., 180.)])
    rng = np.random.default_rng(0)
    samples[:, :3, 3] += rng.normal(scale=0.1, size=(len(samples), 3))
    metrics = calculatePointerCalibrationMetrics(samples, trueTip)
    assert metrics.tipUncertainty == np.inf


def test_liveTipDistance(samples):
    metrics = calculatePointerCalibrationMetrics(samples, trueTip)
    live = _makeSample(Rotation.from_euler('x', 20, degrees=True), 10., pivot=truePivot + [0., 0., 4.])
    assert metrics.calculateTipDistanceFromPivot(live) == pytest.approx(4.)


def test_requiresThreeSamples(samples):
    with pytest.raises(ValueError):
        calculatePointerCalibrationMetrics(samples[:2], trueTip)


@pytest.mark.parametrize('anglesDeg, expectedDeg', [
    ([0.], 0.),
    ([10., 20., 50.], 40.),
    ([170., -170.], 20.),  # wraps around +/-180
    ([0., 90., 180., 270.], 270.),
])
def test_circularRange(anglesDeg, expectedDeg):
    assert np.rad2deg(_circularRange(np.deg2rad(anglesDeg))) == pytest.approx(expectedDeg)
