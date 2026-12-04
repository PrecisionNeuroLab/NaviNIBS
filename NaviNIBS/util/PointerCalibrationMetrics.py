"""
Quantitative metrics for evaluating a pointer (stylus) endpoint pivot calibration.

During pivot calibration, the pointer is rotated about a fixed reference point while its tracker pose is sampled.
Given a candidate tip offset (endpoint location in tracker space), each sample maps the tip to a location in camera
space; for a perfect calibration with perfectly held contact, these would all coincide at the pivot point.

Metrics computed here:
- Tip residuals: distance of each sample's tip location from the estimated pivot point.
- Tip uncertainty: approximate 1-sigma 3D uncertainty of the tip offset estimate, from the covariance of the
  standard linear least-squares pivot calibration formulation. This combines residual magnitude with how well the
  sampled orientations constrain the tip (poor rotational coverage -> large uncertainty).
- Orientation coverage: angular range of shaft tilt (along two principal axes) and of twist about the shaft. These
  are properties of the samples only, not of the candidate calibration.
"""

from __future__ import annotations

import typing as tp

import attrs
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import trim_mean

from NaviNIBS.util.Transforms import applyTransform, applyDirectionTransform, concatenateTransforms, \
    decomposeTransform, invertTransform


# Note: sampled tracker poses come straight from the tracking system and may not be perfectly orthonormal,
# so transform validity checks are skipped below (consistent with PointerCalibrationWindow's optimizer).


def calculateSampledTipLocations(trackerToCameraTransfs: tp.Sequence[np.ndarray] | np.ndarray,
                                 tipInTracker: np.ndarray) -> np.ndarray:
    """
    :param trackerToCameraTransfs: (N, 4, 4) sampled tracker poses
    :param tipInTracker: (3,) tip location in tracker space (i.e. translation of a pointer's toolToTrackerTransf)
    :return: (N, 3) tip locations in camera space
    """
    transfs = np.asarray(trackerToCameraTransfs, dtype=np.float64)
    tipInTracker = np.asarray(tipInTracker, dtype=np.float64).reshape(3)
    return applyTransform(transfs, tipInTracker, doCheck=False)


def estimatePivotPoint(sampledTipLocations: np.ndarray, trimProportion: float = 0.1) -> np.ndarray:
    """
    Robust estimate of the common pivot point. Uses the same trimmed mean as the pointer calibration optimizer.
    """
    return trim_mean(sampledTipLocations, trimProportion, axis=0)


def solvePivotCalibrationLinearLeastSquares(
        trackerToCameraTransfs: tp.Sequence[np.ndarray] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Closed-form (non-robust) pivot calibration, solving R_i @ tip + t_i = pivot for all samples i.

    :return: (tipInTracker, pivotInCamera), each (3,)
    """
    A, b = _buildPivotLinearSystem(trackerToCameraTransfs)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    return x[:3], x[3:]


def _buildPivotLinearSystem(trackerToCameraTransfs) -> tuple[np.ndarray, np.ndarray]:
    R, t = decomposeTransform(np.asarray(trackerToCameraTransfs, dtype=np.float64))
    N = R.shape[0]
    A = np.hstack([R.reshape(3 * N, 3), np.tile(-np.eye(3), (N, 1))])
    b = -t.reshape(3 * N)
    return A, b


def calculateTipUncertainty(trackerToCameraTransfs: tp.Sequence[np.ndarray] | np.ndarray,
                            residualVectors: np.ndarray) -> float:
    """
    Approximate 1-sigma 3D uncertainty (root of summed per-axis variances) of the tip offset estimate, using the
    linear least-squares covariance sigma^2 * (A^T A)^-1 with sigma^2 estimated from the residuals.

    :param residualVectors: (N, 3) sampled tip locations minus pivot point
    :return: uncertainty in same units as transforms (mm). inf if tip is not fully constrained by samples.
    """
    A, _ = _buildPivotLinearSystem(trackerToCameraTransfs)
    dof = A.shape[0] - A.shape[1]
    if dof <= 0:
        return np.nan
    sigmaSq = np.sum(np.asarray(residualVectors) ** 2) / dof
    AtA = A.T @ A
    if np.linalg.cond(AtA) > 1e12:
        return np.inf
    cov = sigmaSq * np.linalg.inv(AtA)
    return float(np.sqrt(np.trace(cov[:3, :3])))


@attrs.frozen
class OrientationCoverage:
    tiltRanges: tuple[float, float]
    """
    Range (max - min) of shaft tilt in degrees, along major and minor principal axes of the sampled tilts
    """
    twistRange: float
    """
    Range of rotation about the shaft axis in degrees (smallest arc containing all sampled twists)
    """


def calculateOrientationCoverage(trackerToCameraTransfs: tp.Sequence[np.ndarray] | np.ndarray,
                                 shaftAxisInTracker: np.ndarray) -> OrientationCoverage:
    """
    :param shaftAxisInTracker: (3,) direction of pointer shaft in tracker space (e.g. from tip toward tracker origin)
    """
    transfs = np.asarray(trackerToCameraTransfs, dtype=np.float64)
    s = np.asarray(shaftAxisInTracker, dtype=np.float64).reshape(3)
    s = s / np.linalg.norm(s)

    # tilt: shaft direction in camera space for each sample, mapped to 2D with an azimuthal equidistant projection
    # around the mean direction
    d = applyDirectionTransform(transfs, s, doCheck=False)
    m = d.sum(axis=0)
    m /= np.linalg.norm(m)
    u = np.cross(m, [1., 0., 0.] if abs(m[0]) < 0.9 else [0., 1., 0.])
    u /= np.linalg.norm(u)
    v = np.cross(m, u)
    theta = np.arccos(np.clip(d @ m, -1., 1.))
    phi = np.arctan2(d @ v, d @ u)
    tilt2D = np.rad2deg(theta)[:, np.newaxis] * np.column_stack([np.cos(phi), np.sin(phi)])
    centered = tilt2D - tilt2D.mean(axis=0)
    if len(centered) > 1:
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ Vt.T
        ranges = np.ptp(proj, axis=0)
        tiltRanges = (float(ranges[0]), float(ranges[1]) if len(ranges) > 1 else 0.)
    else:
        tiltRanges = (0., 0.)

    # twist: swing-twist decomposition of each pose relative to first sample, about shaft axis in tracker frame
    trackerToFirstTrackerTransfs = concatenateTransforms([transfs, invertTransform(transfs[0])])  # tracker_i -> tracker_0
    relRots = Rotation.from_matrix(decomposeTransform(trackerToFirstTrackerTransfs)[0])
    q = relRots.as_quat()  # (x, y, z, w)
    twists = 2 * np.arctan2(q[:, :3] @ s, q[:, 3])
    twistRange = float(np.rad2deg(_circularRange(twists)))

    return OrientationCoverage(tiltRanges=tiltRanges, twistRange=twistRange)


def _circularRange(angles: np.ndarray) -> float:
    """
    Length (in radians) of smallest arc containing all angles
    """
    if len(angles) < 2:
        return 0.
    a = np.sort(np.mod(angles, 2 * np.pi))
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
    return 2 * np.pi - gaps.max()


@attrs.frozen
class PointerCalibrationMetrics:
    nSamples: int
    tipInTracker: np.ndarray = attrs.field(repr=False)
    pivotPoint: np.ndarray = attrs.field(repr=False)
    """
    Estimated pivot point in camera space
    """
    tipResiduals: np.ndarray = attrs.field(repr=False)
    """
    (N,) distance of each sample's tip location from pivot point
    """
    tipUncertainty: float
    coverage: OrientationCoverage | None

    @property
    def rmsResidual(self) -> float:
        return float(np.sqrt(np.mean(self.tipResiduals ** 2)))

    @property
    def medianResidual(self) -> float:
        return float(np.median(self.tipResiduals))

    @property
    def maxResidual(self) -> float:
        return float(self.tipResiduals.max())

    @property
    def iMaxResidual(self) -> int:
        return int(np.argmax(self.tipResiduals))

    def calculateTipDistanceFromPivot(self, trackerToCameraTransf: np.ndarray) -> float:
        tip = applyTransform(trackerToCameraTransf, self.tipInTracker, doCheck=False)
        return float(np.linalg.norm(tip - self.pivotPoint))

    def summaryStr(self) -> str:
        s = (f'n={self.nSamples}, '
             f'residual RMS={self.rmsResidual:.2f} mm, median={self.medianResidual:.2f} mm, '
             f'max={self.maxResidual:.2f} mm (sample {self.iMaxResidual + 1}), '
             f'tip uncertainty={self.tipUncertainty:.2f} mm')
        if self.coverage is not None:
            s += (f', tilt range={self.coverage.tiltRanges[0]:.0f}x{self.coverage.tiltRanges[1]:.0f} deg'
                  f', twist range={self.coverage.twistRange:.0f} deg')
        return s


def calculatePointerCalibrationMetrics(trackerToCameraTransfs: tp.Sequence[np.ndarray] | np.ndarray,
                                       tipInTracker: np.ndarray,
                                       minShaftLength: float = 1.) -> PointerCalibrationMetrics:
    """
    :param trackerToCameraTransfs: (N, 4, 4) sampled tracker poses, with N >= 3
    :param tipInTracker: (3,) candidate tip location in tracker space
    :param minShaftLength: if least-squares tip estimate is closer than this to tracker origin, shaft direction is
        considered undefined and orientation coverage is not computed.
    """
    transfs = np.asarray(trackerToCameraTransfs, dtype=np.float64)
    tipInTracker = np.asarray(tipInTracker, dtype=np.float64).reshape(3)
    nSamples = transfs.shape[0]
    if nSamples < 3:
        raise ValueError('At least 3 samples required to compute pointer calibration metrics')

    tips = calculateSampledTipLocations(transfs, tipInTracker)
    pivot = estimatePivotPoint(tips)
    residualVectors = tips - pivot

    # shaft direction is estimated from the data (not the candidate calibration) so that coverage does not
    # depend on which calibration is being evaluated
    lsTip, _ = solvePivotCalibrationLinearLeastSquares(transfs)
    if np.linalg.norm(lsTip) >= minShaftLength:
        coverage = calculateOrientationCoverage(transfs, shaftAxisInTracker=-lsTip)
    else:
        coverage = None

    return PointerCalibrationMetrics(
        nSamples=nSamples,
        tipInTracker=tipInTracker,
        pivotPoint=pivot,
        tipResiduals=np.linalg.norm(residualVectors, axis=1),
        tipUncertainty=calculateTipUncertainty(transfs, residualVectors),
        coverage=coverage,
    )
