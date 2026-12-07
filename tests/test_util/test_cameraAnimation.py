import asyncio
from contextlib import contextmanager

import numpy as np
import pytest

from NaviNIBS.Navigator.Model.MiscSettings import MiscSettings
from NaviNIBS.Navigator.Model.SubjectRegistration import SubjectRegistration, Fiducial
from NaviNIBS.util.pyvista.CameraAnimation import (
    CameraState,
    CameraOrbitAnimator,
    angleBetween,
    computeViewpointFacingPoint,
    interpolateCameraState,
    slerp,
    smoothstep,
)


superior = np.asarray([0., 0., 1.])
anterior = np.asarray([0., 1., 0.])


def _assertValidState(state: CameraState):
    assert np.all(np.isfinite(state.position))
    assert np.all(np.isfinite(state.focalPoint))
    assert np.all(np.isfinite(state.up))
    assert np.linalg.norm(state.up) == pytest.approx(1.)
    assert np.dot(state.up, state.offset / state.distance) == pytest.approx(0., abs=1e-9)


def test_viewpointFacingPoint_side():
    center = np.asarray([1., 2., 3.])
    point = center + np.asarray([-80., 0., 10.])
    state = computeViewpointFacingPoint(point=point, center=center, distance=500.,
                                        superiorDir=superior, anteriorDir=anterior)
    _assertValidState(state)
    assert np.allclose(state.focalPoint, center)
    assert state.distance == pytest.approx(500.)
    assert angleBetween(state.offset, point - center) == pytest.approx(0., abs=1e-6)
    # up should be roughly superior when viewing from the side
    assert np.dot(state.up, superior) > 0.95


def test_viewpointFacingPoint_vertexUsesAnteriorUp():
    center = np.zeros(3)
    point = np.asarray([1., 2., 90.])  # nearly directly above center
    state = computeViewpointFacingPoint(point=point, center=center, distance=300.,
                                        superiorDir=superior, anteriorDir=anterior)
    _assertValidState(state)
    assert np.dot(state.up, anterior) > 0.95


def test_viewpointFacingPoint_pointAtCenter():
    state = computeViewpointFacingPoint(point=np.zeros(3), center=np.zeros(3), distance=100.,
                                        superiorDir=superior, anteriorDir=anterior)
    _assertValidState(state)


def test_slerp():
    a = np.asarray([1., 0., 0.])
    b = np.asarray([0., 1., 0.])
    assert np.allclose(slerp(a, b, 0.), a)
    assert np.allclose(slerp(a, b, 1.), b)
    mid = slerp(a, b, 0.5)
    assert np.allclose(mid, np.asarray([1., 1., 0.]) / np.sqrt(2))

    # antipodal case rotates about specified axis and stays unit length
    mid = slerp(a, -a, 0.5, antipodalAxis=superior)
    assert np.linalg.norm(mid) == pytest.approx(1.)
    assert np.allclose(mid, superior)


def test_smoothstep():
    assert smoothstep(-1.) == 0.
    assert smoothstep(0.) == 0.
    assert smoothstep(0.5) == pytest.approx(0.5)
    assert smoothstep(1.) == 1.
    assert smoothstep(2.) == 1.


def test_interpolateCameraState():
    start = computeViewpointFacingPoint(point=np.asarray([-1., 0., 0.]), center=np.zeros(3), distance=400.,
                                        superiorDir=superior, anteriorDir=anterior)
    end = computeViewpointFacingPoint(point=np.asarray([0., 1., 0.]), center=np.asarray([0., 0., 10.]),
                                      distance=200., superiorDir=superior, anteriorDir=anterior)

    assert interpolateCameraState(start, end, 0.) is start
    assert interpolateCameraState(start, end, 1.) is end

    prevAngle = 0.
    for t in np.linspace(0.1, 0.9, 9):
        state = interpolateCameraState(start, end, t)
        _assertValidState(state)
        # distance should be linearly interpolated
        assert state.distance == pytest.approx((1 - t) * 400. + t * 200.)
        # should progress monotonically away from start direction
        angle = angleBetween(start.offset, state.offset)
        assert angle > prevAngle
        prevAngle = angle


def test_interpolateCameraState_antipodal():
    start = computeViewpointFacingPoint(point=np.asarray([-1., 0., 0.]), center=np.zeros(3), distance=400.,
                                        superiorDir=superior, anteriorDir=anterior)
    end = computeViewpointFacingPoint(point=np.asarray([1., 0., 0.]), center=np.zeros(3), distance=400.,
                                      superiorDir=superior, anteriorDir=anterior)
    for t in np.linspace(0.1, 0.9, 9):
        state = interpolateCameraState(start, end, t)
        _assertValidState(state)
        assert state.distance == pytest.approx(400.)


class _FakeCamera:
    def __init__(self):
        self.focal_point = (0., 0., 0.)
        self.position = (0., -500., 0.)
        self.up = (0., 0., 1.)


class _FakePlotter:
    def __init__(self):
        self.camera = _FakeCamera()
        self.numRenders = 0

    @contextmanager
    def allowNonblockingCalls(self):
        yield

    def reset_camera_clipping_range(self):
        pass

    def render(self):
        self.numRenders += 1


@pytest.mark.asyncio
async def test_cameraOrbitAnimator():
    plotter = _FakePlotter()
    animator = CameraOrbitAnimator(plotter=plotter, duration=0.1, frameInterval=0.01)
    target = computeViewpointFacingPoint(point=np.asarray([-1., 0., 0.]), center=np.zeros(3), distance=500.,
                                         superiorDir=superior, anteriorDir=anterior)
    animator.animateTo(target)
    assert animator.isAnimating
    await animator.task
    assert plotter.numRenders > 2  # should have rendered multiple intermediate frames
    assert np.allclose(plotter.camera.position, target.position)
    assert np.allclose(plotter.camera.up, target.up)

    # tiny change should be applied immediately without animating
    numRendersBefore = plotter.numRenders
    animator.animateTo(target)
    assert not animator.isAnimating
    assert plotter.numRenders == numRendersBefore + 1

    # starting a new animation cancels previous one
    target2 = computeViewpointFacingPoint(point=np.asarray([1., 0., 0.]), center=np.zeros(3), distance=500.,
                                          superiorDir=superior, anteriorDir=anterior)
    target3 = computeViewpointFacingPoint(point=np.asarray([0., 1., 0.]), center=np.zeros(3), distance=500.,
                                          superiorDir=superior, anteriorDir=anterior)
    animator.animateTo(target2)
    task2 = animator.task
    await asyncio.sleep(0.02)
    animator.animateTo(target3)
    await asyncio.sleep(0)
    assert task2.cancelled() or task2.done()
    await animator.task
    assert np.allclose(plotter.camera.position, target3.position)


def test_approxHeadCenterAndAxes():
    subReg = SubjectRegistration()
    assert subReg.approxHeadAxes is None

    for key, planned in (
            ('NAS', [0., 90., 0.]),
            ('LPA', [-70., 0., 0.]),
            ('RPA', [70., 0., 0.])):
        subReg.fiducials.addItem(Fiducial(key=key, plannedCoord=np.asarray(planned)))

    assert np.allclose(subReg.approxHeadCenter, [0., 0., 0.])

    center, anteriorDir, superiorDir = subReg.approxHeadAxes
    assert np.allclose(center, [0., 0., 0.])
    assert np.allclose(anteriorDir, [0., 1., 0.])
    assert np.allclose(superiorDir, [0., 0., 1.])

    # with tilted fiducial plane, axes should still be orthonormal and roughly anatomically oriented
    subReg.fiducials['NAS'].plannedCoord = np.asarray([0., 90., 20.])
    center, anteriorDir, superiorDir = subReg.approxHeadAxes
    assert np.linalg.norm(anteriorDir) == pytest.approx(1.)
    assert np.linalg.norm(superiorDir) == pytest.approx(1.)
    assert np.dot(anteriorDir, superiorDir) == pytest.approx(0., abs=1e-9)
    assert np.dot(anteriorDir, [0., 1., 0.]) > 0.9
    assert np.dot(superiorDir, [0., 0., 1.]) > 0.9


def test_miscSettingsRotateViewDefaults():
    settings = MiscSettings()
    assert settings.doRotateViewToLatestHeadPt is True
    assert settings.doRotateViewToLatestDigitizedLoc is True
    d = settings.asDict()
    assert 'doRotateViewToLatestHeadPt' not in d
    assert 'doRotateViewToLatestDigitizedLoc' not in d

    changes = []
    settings.sigAttribsChanged.connect(lambda whatChanged: changes.append(whatChanged))
    settings.doRotateViewToLatestHeadPt = False
    assert changes == [['doRotateViewToLatestHeadPt']]
    settings.doRotateViewToLatestHeadPt = False  # no change, no signal
    assert len(changes) == 1

    d = settings.asDict()
    assert d['doRotateViewToLatestHeadPt'] is False
    restored = MiscSettings.fromDict(d)
    assert restored.doRotateViewToLatestHeadPt is False
    assert restored.doRotateViewToLatestDigitizedLoc is True
