import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from NaviNIBS.Navigator.Model.Tools import Tool, CoilTool, SubjectTracker, Pointer
from NaviNIBS.util.numpy import dict_of_arrays_equalish
from NaviNIBS.util.ToolLandmarkCalibration import (
    LandmarkAlignmentTarget,
    calculatePointerTipInTrackerSpace,
    calculateLandmarkResiduals,
    checkLandmarksDegenerate,
    fitLandmarkAlignment,
    getStlToTrackerTransf,
)
from NaviNIBS.util.Transforms import applyTransform, composeTransform, concatenateTransforms, invertTransform


def _randomRigidTransf(rng: np.random.Generator, maxTranslation: float = 100.) -> np.ndarray:
    R = Rotation.random(random_state=rng).as_matrix()
    p = rng.uniform(-maxTranslation, maxTranslation, size=3)
    return composeTransform(R, p)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def stlPts(rng) -> np.ndarray:
    return rng.uniform(-50, 50, size=(5, 3))


def _makeTool(rng, target: LandmarkAlignmentTarget) -> Tool:
    tool = CoilTool(key='coil')
    # set "other" (fixed) transforms to something non-trivial
    tool.toolStlToToolTransf = _randomRigidTransf(rng)
    tool.toolToTrackerTransf = _randomRigidTransf(rng)
    tool.trackerStlToTrackerTransf = _randomRigidTransf(rng)
    return tool


@pytest.mark.parametrize('target', list(LandmarkAlignmentTarget))
@pytest.mark.parametrize('noiseStd', [0., 0.5])
def test_fitRecoversTransform(rng, stlPts, target, noiseStd):
    tool = _makeTool(rng, target)

    trueTransf = _randomRigidTransf(rng)
    trueStlToTracker = getStlToTrackerTransf(target, tool, candidateTransf=trueTransf)
    sampledPts = applyTransform(trueStlToTracker, stlPts) + rng.normal(0, noiseStd, size=stlPts.shape)

    fitTransf = fitLandmarkAlignment(target, tool, stlPts, sampledPts)

    if noiseStd == 0:
        assert np.allclose(fitTransf, trueTransf, atol=1e-6)
    else:
        # the fitted transform maps landmarks close to the true positions
        truePts = applyTransform(trueStlToTracker, stlPts)
        fitPts = applyTransform(getStlToTrackerTransf(target, tool, candidateTransf=fitTransf), stlPts)
        assert np.max(np.linalg.norm(truePts - fitPts, axis=1)) < 5 * noiseStd

    metrics = calculateLandmarkResiduals(target, tool, stlPts, sampledPts, candidateTransf=fitTransf)
    assert metrics.numPoints == len(stlPts)
    assert not metrics.isDegenerate
    if noiseStd == 0:
        assert metrics.maxResidual < 1e-6
    else:
        assert metrics.rmsResidual < 3 * noiseStd

    # residuals with current (wrong) transform should be large
    metricsCurrent = calculateLandmarkResiduals(target, tool, stlPts, sampledPts)
    assert metricsCurrent.rmsResidual > 1.

    # applying the fit to the tool should give the same residuals as the candidate
    setattr(tool, target.transfAttr, fitTransf)
    metricsApplied = calculateLandmarkResiduals(target, tool, stlPts, sampledPts)
    assert np.allclose(metricsApplied.residuals, metrics.residuals)


def test_fitOnlyChangesTargetTransf(rng, stlPts):
    tool = _makeTool(rng, LandmarkAlignmentTarget.TOOL_STL_TO_TOOL)
    origToolToTracker = tool.toolToTrackerTransf.copy()
    trueTransf = _randomRigidTransf(rng)
    sampled = applyTransform(getStlToTrackerTransf(LandmarkAlignmentTarget.TOOL_STL_TO_TOOL, tool, trueTransf), stlPts)
    fitTransf = fitLandmarkAlignment(LandmarkAlignmentTarget.TOOL_STL_TO_TOOL, tool, stlPts, sampled)
    assert np.allclose(fitTransf, trueTransf, atol=1e-6)
    assert np.allclose(tool.toolToTrackerTransf, origToolToTracker)


def test_uncalibratedCoil(rng, stlPts):
    """Uncalibrated coil has toolToTrackerTransf None; fitting should still work"""
    tool = CoilTool(key='coil')
    assert tool.toolToTrackerTransf is None
    trueTransf = _randomRigidTransf(rng)
    target = LandmarkAlignmentTarget.TOOL_TO_TRACKER
    sampled = applyTransform(getStlToTrackerTransf(target, tool, trueTransf), stlPts)
    fitTransf = fitLandmarkAlignment(target, tool, stlPts, sampled)
    assert np.allclose(fitTransf, trueTransf, atol=1e-6)
    # residuals with current (None -> identity) transform shouldn't raise
    calculateLandmarkResiduals(target, tool, stlPts, sampled)


def test_subjectTrackerMeshAlignment(rng, stlPts):
    tool = SubjectTracker(key='sub')
    target = LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER
    trueTransf = _randomRigidTransf(rng)
    sampled = applyTransform(trueTransf, stlPts)
    assert np.allclose(fitLandmarkAlignment(target, tool, stlPts, sampled), trueTransf, atol=1e-6)


def test_pointerTipInTrackerSpace(rng):
    pointerToolToTracker = composeTransform(np.eye(3), np.asarray([0., 0., -150.]))
    pointerTrackerToCamera = _randomRigidTransf(rng, 1000.)
    targetTrackerToCamera = _randomRigidTransf(rng, 1000.)

    tip = calculatePointerTipInTrackerSpace(pointerToolToTracker, pointerTrackerToCamera, targetTrackerToCamera)

    tipCamera = applyTransform(pointerTrackerToCamera, np.asarray([0., 0., -150.]))
    expected = applyTransform(invertTransform(targetTrackerToCamera), tipCamera)
    assert tip.shape == (3,)
    assert np.allclose(tip, expected)

    # mapping back to camera space should give original
    assert np.allclose(applyTransform(targetTrackerToCamera, tip), tipCamera)


def test_degenerate():
    assert checkLandmarksDegenerate(np.zeros((0, 3)))
    assert checkLandmarksDegenerate(np.asarray([[0., 0, 0], [1, 0, 0]]))
    collinear = np.asarray([[0., 0, 0], [10, 0, 0], [20, 0, 0], [30, 0.01, 0]])
    assert checkLandmarksDegenerate(collinear)
    assert not checkLandmarksDegenerate(np.asarray([[0., 0, 0], [10, 0, 0], [0, 10, 0]]))

    metrics = calculateLandmarkResiduals(LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER, Tool(key='t', usedFor=''),
                                         np.zeros((0, 3)), np.zeros((0, 3)))
    assert metrics.isDegenerate
    assert metrics.numPoints == 0
    assert 'No sampled' in metrics.summaryStr()

    with pytest.raises(ValueError):
        fitLandmarkAlignment(LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER, Tool(key='t', usedFor=''),
                             np.zeros((2, 3)), np.zeros((2, 3)))


def test_targetProperties():
    assert LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER.meshKey == 'tracker'
    assert LandmarkAlignmentTarget.TOOL_TO_TRACKER.meshKey == 'tool'
    assert LandmarkAlignmentTarget.TOOL_STL_TO_TOOL.meshKey == 'tool'
    tool = Tool(key='t', usedFor='')
    for target in LandmarkAlignmentTarget:
        assert hasattr(tool, target.transfAttr)


# region pick projection

@pytest.mark.parametrize('pickDepthFrac', [0.3, 0.9, 1.5])  # in front of, near, and behind the surface
def test_projectPickOntoMesh(rng, pickDepthFrac):
    import pyvista as pv
    from NaviNIBS.Navigator.GUI.EditWindows.ToolCalibrationWithPointerWindow import projectPickOntoMesh

    radius = 20.
    center_mesh = np.asarray([5., -3., 10.])
    mesh = pv.Sphere(radius=radius, center=center_mesh, theta_resolution=120, phi_resolution=120)
    meshToWorld = _randomRigidTransf(rng)
    center_world = applyTransform(meshToWorld, center_mesh)

    cameraPos = center_world + np.asarray([0., 0., 300.])
    # ray from camera toward a point offset from center (so it hits off-axis)
    target = center_world + np.asarray([8., -5., 0.])
    direction = (target - cameraPos) / np.linalg.norm(target - cameraPos)
    distToCenter = np.linalg.norm(target - cameraPos)
    pickedPt = cameraPos + direction * distToCenter * pickDepthFrac

    result_mesh = projectPickOntoMesh(mesh, meshToWorld, cameraPos, pickedPt)
    assert result_mesh is not None
    # result is on mesh surface
    assert abs(np.linalg.norm(result_mesh - center_mesh) - radius) < 0.5
    # result is on near side (facing camera)
    result_world = applyTransform(meshToWorld, result_mesh)
    assert np.linalg.norm(result_world - cameraPos) < np.linalg.norm(center_world - cameraPos)
    # result lies along view ray
    toResult = result_world - cameraPos
    perpDist = np.linalg.norm(toResult - np.dot(toResult, direction) * direction)
    assert perpDist < 0.5


def test_projectPickOntoMesh_miss(rng):
    import pyvista as pv
    from NaviNIBS.Navigator.GUI.EditWindows.ToolCalibrationWithPointerWindow import projectPickOntoMesh

    mesh = pv.Sphere(radius=10., center=(0., 0., 0.))
    cameraPos = np.asarray([0., 0., 300.])
    pickedPt = np.asarray([50., 0., 0.])  # ray passes well beside the sphere
    assert projectPickOntoMesh(mesh, np.eye(4), cameraPos, pickedPt) is None

# endregion


# region model / serialization

def test_landmarkMutators():
    tool = Tool(key='t', usedFor='')
    changes = []
    tool.sigItemChanged.connect(lambda key, attrs: changes.append(attrs))

    tool.setStlLandmark('tracker', 'A', [1, 2, 3])
    tool.setStlLandmark('tracker', 'B', [4, 5, 6])
    tool.setStlLandmark('tool', 'C', np.asarray([7., 8., 9.]))
    assert changes == [['trackerStlLandmarks'], ['trackerStlLandmarks'], ['toolStlLandmarks']]
    assert list(tool.trackerStlLandmarks.keys()) == ['A', 'B']
    assert np.allclose(tool.toolStlLandmarks['C'], [7, 8, 9])

    # no-op set doesn't emit
    tool.setStlLandmark('tracker', 'A', [1, 2, 3])
    assert len(changes) == 3

    # returned dict is a copy
    tool.trackerStlLandmarks['A'][0] = 100
    assert tool.trackerStlLandmarks['A'][0] == 1

    tool.renameStlLandmark('tracker', 'A', 'A2')
    assert list(tool.trackerStlLandmarks.keys()) == ['A2', 'B']  # order preserved
    with pytest.raises(KeyError):
        tool.renameStlLandmark('tracker', 'A2', 'B')

    tool.deleteStlLandmark('tracker', 'A2')
    assert list(tool.trackerStlLandmarks.keys()) == ['B']

    tool.setStlLandmarks('tracker', {'X': [0, 0, 0], 'Y': [1, 1, 1]})
    assert list(tool.getStlLandmarks('tracker').keys()) == ['X', 'Y']

    with pytest.raises(ValueError):
        tool.setStlLandmark('tool', 'bad', [1, 2])


def test_landmarkSerializationRoundtrip():
    tool = CoilTool(key='coil')
    d = tool.asDict()
    assert 'toolStlLandmarks' not in d
    assert 'trackerStlLandmarks' not in d

    tool.setStlLandmark('tool', 'front', [1.5, 2, 3])
    tool.setStlLandmark('tool', 'back', [-1, -2, -3])
    tool.setStlLandmark('tracker', 'M1', [10, 20, 30])

    d = tool.asDict()
    json.dumps(d)  # should be JSON-serializable
    assert d['toolStlLandmarks'] == {'front': [1.5, 2., 3.], 'back': [-1., -2., -3.]}

    tool2 = CoilTool.fromDict(json.loads(json.dumps(d)))
    assert dict_of_arrays_equalish(tool2.toolStlLandmarks, tool.toolStlLandmarks)
    assert dict_of_arrays_equalish(tool2.trackerStlLandmarks, tool.trackerStlLandmarks)
    assert list(tool2.toolStlLandmarks.keys()) == ['front', 'back']
    assert tool2.toolStlLandmarks['front'].dtype == np.float64


def test_historyEquality():
    """Regression test: history comparison previously only compared lengths"""
    a = {'1': np.eye(4), '2': None}
    b = {'1': np.eye(4), '2': None}
    c = {'1': np.eye(4), '2': 2 * np.eye(4)}
    d = {'1': np.eye(4), '3': None}
    assert dict_of_arrays_equalish(a, b)
    assert not dict_of_arrays_equalish(a, c)
    assert not dict_of_arrays_equalish(a, d)
    assert not dict_of_arrays_equalish(a, {'1': np.eye(4)})
    assert dict_of_arrays_equalish({}, {})

    # tool with non-empty history should serialize it
    tool = CoilTool(key='coil')
    tool.toolToTrackerTransf = 2 * np.eye(4)
    d = tool.asDict()
    assert len(d['toolToTrackerTransfHistory']) == 1

    # tool equality uses functional comparison (previously would raise on ndarray truthiness)
    tool2 = CoilTool.fromDict(json.loads(json.dumps(d)))
    assert dict_of_arrays_equalish(tool.toolToTrackerTransfHistory, tool2.toolToTrackerTransfHistory)

# endregion
