"""
Utilities for computing camera viewpoints and smoothly animating a (possibly remote) plotter's camera between them.
"""

from __future__ import annotations

import asyncio
import attrs
import logging
import numpy as np
import typing as tp

from NaviNIBS.util.Asyncio import asyncCreateTask

logger = logging.getLogger(__name__)


@attrs.frozen
class CameraState:
    focalPoint: np.ndarray
    position: np.ndarray
    up: np.ndarray

    @property
    def offset(self) -> np.ndarray:
        """Vector from focal point to camera position"""
        return self.position - self.focalPoint

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.offset))

    @classmethod
    def fromValues(cls, focalPoint, position, up) -> CameraState:
        return cls(focalPoint=np.asarray(focalPoint, dtype=np.float64),
                   position=np.asarray(position, dtype=np.float64),
                   up=np.asarray(up, dtype=np.float64))


def _normalized(vec: np.ndarray) -> np.ndarray:
    return vec / np.linalg.norm(vec)


def _orthogonalized(vec: np.ndarray, relTo: np.ndarray) -> np.ndarray:
    """
    Component of vec orthogonal to unit vector relTo, normalized.
    """
    vec = vec - np.dot(vec, relTo) * relTo
    return _normalized(vec)


def _anyOrthogonalUnitVector(vec: np.ndarray) -> np.ndarray:
    # cross with the axis least aligned with vec
    axis = np.zeros((3,))
    axis[np.argmin(np.abs(vec))] = 1.
    return _normalized(np.cross(vec, axis))


def angleBetween(vecA: np.ndarray, vecB: np.ndarray) -> float:
    """Angle between two vectors, in degrees"""
    cosAngle = np.dot(_normalized(vecA), _normalized(vecB))
    return float(np.rad2deg(np.arccos(np.clip(cosAngle, -1., 1.))))


def slerp(vecA: np.ndarray, vecB: np.ndarray, t: float, antipodalAxis: np.ndarray | None = None) -> np.ndarray:
    """
    Spherical linear interpolation between unit vectors vecA and vecB.

    If vectors are (nearly) opposite, the path is ambiguous; rotate about antipodalAxis (projected to be
    orthogonal to vecA) in that case, or an arbitrary orthogonal axis if not specified.
    """
    vecA = _normalized(np.asarray(vecA, dtype=np.float64))
    vecB = _normalized(np.asarray(vecB, dtype=np.float64))
    cosAngle = float(np.clip(np.dot(vecA, vecB), -1., 1.))
    angle = np.arccos(cosAngle)

    if angle < 1e-6:
        return vecB.copy()

    if np.pi - angle < 1e-3:
        # nearly antipodal; rotate vecA within plane spanned by vecA and a vector orthogonal to it
        orthoDir = None
        if antipodalAxis is not None:
            orthoDir = np.asarray(antipodalAxis, dtype=np.float64)
            orthoDir = orthoDir - np.dot(orthoDir, vecA) * vecA
            if np.linalg.norm(orthoDir) < 1e-6:
                orthoDir = None
        if orthoDir is None:
            orthoDir = _anyOrthogonalUnitVector(vecA)
        orthoDir = _normalized(orthoDir)
        theta = t * angle
        return _normalized(np.cos(theta) * vecA + np.sin(theta) * orthoDir)

    sinAngle = np.sin(angle)
    return _normalized((np.sin((1 - t) * angle) * vecA + np.sin(t * angle) * vecB) / sinAngle)


def smoothstep(t: float) -> float:
    t = min(max(t, 0.), 1.)
    return t * t * (3 - 2 * t)


def computeViewpointFacingPoint(point: np.ndarray,
                                center: np.ndarray,
                                distance: float,
                                superiorDir: np.ndarray,
                                anteriorDir: np.ndarray,
                                verticalThreshold: float = 0.9) -> CameraState:
    """
    Compute a camera state looking at `center` from the side of `point`, at the given distance from center.

    The camera up vector is set to the superior direction (orthogonalized relative to the view direction), unless
    the view direction is nearly parallel to the superior direction (i.e. looking from directly above or below), in
    which case the anterior direction is used instead.
    """
    point = np.asarray(point, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    superiorDir = _normalized(np.asarray(superiorDir, dtype=np.float64))
    anteriorDir = _normalized(np.asarray(anteriorDir, dtype=np.float64))

    viewDir = point - center
    if np.linalg.norm(viewDir) < 1e-6:
        # point is at center; arbitrarily look from anterior
        viewDir = anteriorDir
    viewDir = _normalized(viewDir)

    if abs(np.dot(viewDir, superiorDir)) > verticalThreshold:
        upHint = anteriorDir
    else:
        upHint = superiorDir
    up = upHint - np.dot(upHint, viewDir) * viewDir
    if np.linalg.norm(up) < 1e-6:
        up = _anyOrthogonalUnitVector(viewDir)
    up = _normalized(up)

    return CameraState(focalPoint=center,
                       position=center + viewDir * distance,
                       up=up)


def interpolateCameraState(start: CameraState, end: CameraState, t: float) -> CameraState:
    """
    Interpolate between camera states, orbiting about the (linearly interpolated) focal point.

    View direction and up vector are spherically interpolated, and distance and focal point are linearly interpolated.
    No easing is applied here (see `smoothstep`).
    """
    if t <= 0:
        return start
    if t >= 1:
        return end

    startDir = _normalized(start.offset)
    endDir = _normalized(end.offset)
    viewDir = slerp(startDir, endDir, t, antipodalAxis=start.up)

    distance = (1 - t) * start.distance + t * end.distance
    focalPoint = (1 - t) * start.focalPoint + t * end.focalPoint

    up = slerp(start.up, end.up, t, antipodalAxis=viewDir)
    up = up - np.dot(up, viewDir) * viewDir
    if np.linalg.norm(up) < 1e-6:
        up = _anyOrthogonalUnitVector(viewDir)
    up = _normalized(up)

    return CameraState(focalPoint=focalPoint,
                       position=focalPoint + viewDir * distance,
                       up=up)


@attrs.define
class CameraOrbitAnimator:
    """
    Smoothly animates a plotter's camera to a new state.

    Works with both local plotters and RemotePlotterProxy (camera updates are sent as non-blocking calls).
    """
    _plotter: tp.Any
    _duration: float = 0.4  # in s
    _frameInterval: float = 0.02  # in s
    _minAngleToAnimate: float = 2.  # in deg; smaller changes are applied immediately

    _task: asyncio.Task | None = attrs.field(init=False, default=None)

    @property
    def task(self) -> asyncio.Task | None:
        """Most recent animation task (may be done). Tests can await this to wait for animation to finish."""
        return self._task

    @property
    def isAnimating(self) -> bool:
        return self._task is not None and not self._task.done()

    def getCurrentState(self) -> CameraState:
        camera = self._plotter.camera
        return CameraState.fromValues(focalPoint=camera.focal_point,
                                      position=camera.position,
                                      up=camera.up)

    def cancel(self):
        if self.isAnimating:
            self._task.cancel()
        self._task = None

    def animateTo(self, target: CameraState):
        self.cancel()

        start = self.getCurrentState()

        doAnimate = self._duration > 0 \
            and start.distance > 0 \
            and (angleBetween(start.offset, target.offset) >= self._minAngleToAnimate
                 or angleBetween(start.up, target.up) >= self._minAngleToAnimate
                 or np.linalg.norm(start.focalPoint - target.focalPoint) > 1.)

        if not doAnimate:
            self._applyState(target)
            return

        self._task = asyncCreateTask(self._animate, start, target, asyncTaskName='CameraOrbitAnimator._animate')

    def _applyState(self, state: CameraState):
        with self._plotter.allowNonblockingCalls():
            camera = self._plotter.camera
            camera.focal_point = tuple(state.focalPoint.tolist())
            camera.position = tuple(state.position.tolist())
            camera.up = tuple(state.up.tolist())
            self._plotter.reset_camera_clipping_range()
            self._plotter.render()

    async def _animate(self, start: CameraState, target: CameraState):
        loop = asyncio.get_running_loop()
        startTime = loop.time()
        while True:
            t = (loop.time() - startTime) / self._duration
            if t >= 1:
                break
            self._applyState(interpolateCameraState(start, target, smoothstep(t)))
            await asyncio.sleep(self._frameInterval)
        self._applyState(target)
