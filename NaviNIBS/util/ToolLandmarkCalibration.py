"""
Helpers for aligning tool / tracker meshes (or calibrating tools) from known landmark points on a mesh
that are sampled in physical space with a tracked pointer.

Frames:

- Landmarks are defined in raw mesh file ("STL") coordinates.
- Pointer samples are expressed in the *target tool's tracker frame* (i.e. the frame reported by the camera for
  the tool being calibrated), so that the target tool can move while sampling and so that samples remain valid
  regardless of which transform is being solved for.
"""

from __future__ import annotations

import enum
import typing as tp
from dataclasses import dataclass

import numpy as np

from NaviNIBS.util.Transforms import applyTransform, concatenateTransforms, estimateAligningTransform, invertTransform

if tp.TYPE_CHECKING:
    from NaviNIBS.Navigator.Model.Tools import Tool


class LandmarkAlignmentTarget(enum.Enum):
    TRACKER_STL_TO_TRACKER = 'trackerStlToTracker'
    """Align tracker mesh to reported tracker pose (visualization only). Landmarks are on tracker mesh."""

    TOOL_TO_TRACKER = 'toolToTracker'
    """Calibrate tool to tracker (keeping toolStlToTool fixed). Landmarks are on tool mesh."""

    TOOL_STL_TO_TOOL = 'toolStlToTool'
    """Align tool mesh to tool (visualization only, keeping toolToTracker fixed). Landmarks are on tool mesh."""

    @property
    def meshKey(self) -> tp.Literal['tool', 'tracker']:
        if self is LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER:
            return 'tracker'
        else:
            return 'tool'

    @property
    def transfAttr(self) -> str:
        """Name of the attribute on :class:`Tool` that this target solves for"""
        return self.value + 'Transf'

    @property
    def label(self) -> str:
        match self:
            case LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER:
                return 'Align tracker mesh to tracker (visual only)'
            case LandmarkAlignmentTarget.TOOL_TO_TRACKER:
                return 'Calibrate tool to tracker (from tool mesh points)'
            case LandmarkAlignmentTarget.TOOL_STL_TO_TOOL:
                return 'Align tool mesh to tool (visual only)'
            case _:
                raise NotImplementedError


def calculatePointerTipInTrackerSpace(
        pointerToolToTrackerTransf: np.ndarray,
        pointerTrackerToCameraTransf: np.ndarray,
        targetTrackerToCameraTransf: np.ndarray) -> np.ndarray:
    """
    Calculate the pointer tip location (origin of pointer tool space) in the target tool's tracker space.
    """
    return applyTransform([pointerToolToTrackerTransf,
                           pointerTrackerToCameraTransf,
                           invertTransform(targetTrackerToCameraTransf)],
                          np.zeros((3,)), doCheck=False)


def _getToolToTrackerTransf(tool: Tool) -> np.ndarray:
    transf = tool.toolToTrackerTransf
    if transf is None:
        # e.g. uncalibrated coil; assume identity
        transf = np.eye(4)
    return transf


def getStlToTrackerTransf(target: LandmarkAlignmentTarget,
                          tool: Tool,
                          candidateTransf: np.ndarray | None = None) -> np.ndarray:
    """
    Get transform mapping landmark (raw mesh) coordinates into the target tool's tracker space.

    If ``candidateTransf`` is specified, it is used in place of the tool's current value of the transform
    corresponding to ``target``.
    """
    match target:
        case LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER:
            trackerStlToTracker = tool.trackerStlToTrackerTransf if candidateTransf is None else candidateTransf
            return trackerStlToTracker
        case LandmarkAlignmentTarget.TOOL_TO_TRACKER:
            toolToTracker = _getToolToTrackerTransf(tool) if candidateTransf is None else candidateTransf
            return concatenateTransforms([tool.toolStlToToolTransf, toolToTracker])
        case LandmarkAlignmentTarget.TOOL_STL_TO_TOOL:
            toolStlToTool = tool.toolStlToToolTransf if candidateTransf is None else candidateTransf
            return concatenateTransforms([toolStlToTool, _getToolToTrackerTransf(tool)])
        case _:
            raise NotImplementedError


def fitLandmarkAlignment(target: LandmarkAlignmentTarget,
                         tool: Tool,
                         stlPts: np.ndarray,
                         sampledPts_trackerSpace: np.ndarray) -> np.ndarray:
    """
    Estimate the transform corresponding to ``target`` that best aligns the mesh landmarks to the sampled points
    (rigid, least squares).

    Args:
        target: which transform to solve for
        tool: tool whose other (fixed) transforms are used
        stlPts: Nx3 landmark coordinates in raw mesh space
        sampledPts_trackerSpace: Nx3 corresponding sampled coordinates in the tool's tracker space

    Returns:
        4x4 transform to be assigned to ``getattr(tool, target.transfAttr)``
    """
    stlPts = np.atleast_2d(np.asarray(stlPts, dtype=np.float64))
    sampledPts_trackerSpace = np.atleast_2d(np.asarray(sampledPts_trackerSpace, dtype=np.float64))
    if stlPts.shape != sampledPts_trackerSpace.shape or stlPts.shape[1] != 3:
        raise ValueError('Landmark and sampled points must both be Nx3 with matching N')
    if stlPts.shape[0] < 3:
        raise ValueError('At least 3 landmark/sample pairs are required')

    match target:
        case LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER:
            ptsA = stlPts
            ptsB = sampledPts_trackerSpace
        case LandmarkAlignmentTarget.TOOL_TO_TRACKER:
            ptsA = applyTransform(tool.toolStlToToolTransf, stlPts, doCheck=False)
            ptsB = sampledPts_trackerSpace
        case LandmarkAlignmentTarget.TOOL_STL_TO_TOOL:
            ptsA = stlPts
            ptsB = applyTransform(invertTransform(_getToolToTrackerTransf(tool)), sampledPts_trackerSpace,
                                  doCheck=False)
        case _:
            raise NotImplementedError

    return estimateAligningTransform(ptsA, ptsB)


def checkLandmarksDegenerate(pts: np.ndarray, minSpread: float = 1.) -> bool:
    """
    Returns True if the points are insufficient to define a unique rigid transform, i.e. fewer than 3 points,
    or (nearly) collinear points.

    Args:
        pts: Nx3 points
        minSpread: minimum second singular value (normalized by sqrt(N), i.e. approximately RMS spread
            perpendicular to principal axis, in same units as pts) for points to be considered non-collinear
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    if pts.shape[0] < 3:
        return True
    centered = pts - pts.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    return s[1] / np.sqrt(pts.shape[0]) < minSpread


@dataclass
class LandmarkAlignmentMetrics:
    residuals: np.ndarray
    """Per-point distance between mapped landmark and sample, in tracker space (mm)"""
    isDegenerate: bool

    @property
    def numPoints(self) -> int:
        return len(self.residuals)

    @property
    def rmsResidual(self) -> float:
        if len(self.residuals) == 0:
            return np.nan
        return float(np.sqrt(np.mean(self.residuals ** 2)))

    @property
    def maxResidual(self) -> float:
        if len(self.residuals) == 0:
            return np.nan
        return float(np.max(self.residuals))

    @property
    def iMaxResidual(self) -> int | None:
        if len(self.residuals) == 0:
            return None
        return int(np.argmax(self.residuals))

    def summaryStr(self) -> str:
        if self.numPoints == 0:
            return 'No sampled points'
        s = f'N={self.numPoints}, RMS={self.rmsResidual:.2f} mm, max={self.maxResidual:.2f} mm'
        if self.isDegenerate:
            s += ' (points degenerate: need ≥3 non-collinear points)'
        return s


def calculateLandmarkResiduals(target: LandmarkAlignmentTarget,
                               tool: Tool,
                               stlPts: np.ndarray,
                               sampledPts_trackerSpace: np.ndarray,
                               candidateTransf: np.ndarray | None = None) -> LandmarkAlignmentMetrics:
    """
    Calculate distances between landmarks (mapped into tracker space with the tool's current transforms, or with
    ``candidateTransf`` in place of the transform corresponding to ``target``) and their sampled positions.
    """
    stlPts = np.asarray(stlPts, dtype=np.float64).reshape((-1, 3))
    sampledPts_trackerSpace = np.asarray(sampledPts_trackerSpace, dtype=np.float64).reshape((-1, 3))
    if stlPts.shape != sampledPts_trackerSpace.shape:
        raise ValueError('Landmark and sampled points must have matching shapes')

    if stlPts.shape[0] == 0:
        return LandmarkAlignmentMetrics(residuals=np.zeros((0,)), isDegenerate=True)

    stlToTracker = getStlToTrackerTransf(target, tool, candidateTransf)
    mappedPts = applyTransform(stlToTracker, stlPts, doCheck=False)
    residuals = np.linalg.norm(mappedPts - sampledPts_trackerSpace, axis=1)
    return LandmarkAlignmentMetrics(residuals=residuals,
                                    isDegenerate=checkLandmarksDegenerate(stlPts))
