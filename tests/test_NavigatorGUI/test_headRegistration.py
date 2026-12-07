import asyncio
from datetime import datetime, timedelta
import logging
import numpy as np
import os
import pyperclip
import pytest
from qtpy import QtCore, QtWidgets
import shutil
import threading

from NaviNIBS.Navigator.GUI.NavigatorGUI import NavigatorGUI
import NaviNIBS.Navigator.GUI.ViewPanels.SubjectRegistrationPanel as SubjectRegistrationPanelModule
from NaviNIBS.Navigator.GUI.ViewPanels.SubjectRegistrationPanel import SubjectRegistrationPanel, HeadPointRefinementSummary
from NaviNIBS.Navigator.Model.SubjectRegistration import Fiducial
from NaviNIBS.util.Transforms import applyTransform, invertTransform, composeTransform, concatenateTransforms, ICPProgress
from NaviNIBS.util.numpy import array_equalish
from tests.test_NavigatorGUI import utils
from tests.test_NavigatorGUI.utils import (
    existingResourcesDataPath,
    navigatorGUIWithoutSession,
    workingDir,
    screenshotsDataSourcePath)

logger = logging.getLogger(__name__)


def _disableHeadPtsDensityOverlay(navigatorGUI: NavigatorGUI):
    """
    Head point density overlay defaults to auto mode, in which visibility depends on the real mouse cursor position
    and on timing since last sample, so disable it to keep screenshots deterministic.
    """
    navigatorGUI.subjectRegistrationPanel._showHeadPtsDensityCheckbox.setCheckState(QtCore.Qt.CheckState.Unchecked)


@pytest.fixture
def trackerToMRITransf():
    return np.asarray([
        [0.9678884219692884, 0.12098540650006323, 0.22035093381198817, 34.45752550020878],
        [-0.2511741588202068, 0.42996526829785314, 0.8672032114784379, 124.75547193939892],
        [0.010175684682725016, -0.8947024083300377, 0.4465468127415853, 47.33965520789809],
        [0.0, 0.0, 0.0, 1.0]
    ])


@pytest.fixture
def headPoints_trackerSpace_base():
    return np.asarray([
    [64.0190871872029, 35.45084207764229, -120.32860818725167],
    [62.71195490629869, 19.402026059320164, -96.90008195442515],
    [53.355707298042454, 14.135816926274018, -72.52813341903139],
    [31.517612027777027, 6.569108195420384, -47.320215165377604],
    [-2.1541286328227116, 8.86413373898742, -30.25787377311086],
    [51.41614038437579, -31.782544515105542, -70.32416418683191],
    [76.29000866760393, -13.063730550087058, -127.19245051948975],
    [77.79799283157087, -21.419066220949155, -178.76789853415954],
    [50.74345237639509, -26.482265136814767, -214.9609912118952],
    [69.11486279231013, -76.06053403136364, -144.92148445674525],
    [33.41363262851835, -87.17773802564173, -97.25031667972628],
    [13.629997814204565, -52.89662794049651, -48.79982850412496],
    [53.51480366242691, -70.88060238866768, -193.59468162810674],
    [21.851122661037046, -75.19129109490459, -212.97263213852392],
    [11.140614080704964, -111.9147693130316, -147.01343462904117],
    [11.25153502651954, -104.8460172769617, -176.6568438616626],
    [-23.59878923659098, -45.51709741932188, -224.1913838569758],
    [-56.6760605270695, -58.21119431118896, -196.3510338319589],
    [-48.88747950877281, -86.3096625997889, -168.94087173821958],
    [-43.437925765691915, -85.17144599416314, -115.07332573856611],
    [-77.62171147394733, -35.503627393463674, -132.89745778995712],
    [-82.1014520369893, 8.483862491455, -100.82959853067437],
    [-67.24793948872458, 3.604176538802335, -58.63497131707818],
    [-34.31197539669814, 5.018802843820623, -34.704941493661366],
    [-56.797536443315046, -27.512989876288053, -56.265942500960236],
    [-27.59011091127132, -40.40949328883741, -40.41224127823294],
    [-27.893236233532953, -65.07823257974566, -60.954764697468974],
    [-8.843036933936098, -95.44932283019462, -99.29752203028094],
    [-58.66228152110755, -55.134982389436296, -83.6700910871463],
    [-27.70122948245926, 57.554853037498944, -51.728502323420784],
    [-30.93679753035809, 72.15824845155983, -49.142756743883055],
    [-32.9113920815359, 83.72631739165799, -50.129642881821596]
  ])


@pytest.fixture
def headRefCoord_trackerSpace(headPoints_trackerSpace_base):
    return headPoints_trackerSpace_base[5] + np.asarray([0., 0., 5.])


@pytest.fixture
def headPoints_trackerSpace_3x(headPoints_trackerSpace_base: np.ndarray) -> np.ndarray:
    """
    Returns a 3x version of the head points, i.e. 3x as many points with some slight noise added to each point.

    Used for estimating scaling of head point refinement algorithm duration as a function of number of head points.
    """
    noise = np.random.normal(scale=1, size=(headPoints_trackerSpace_base.shape[0]*3, headPoints_trackerSpace_base.shape[1]))
    headPoints_trackerSpace_3x = np.repeat(headPoints_trackerSpace_base, 3, axis=0) + noise
    return headPoints_trackerSpace_3x


@pytest.fixture
def headPoints_trackerSpace_10x(headPoints_trackerSpace_base: np.ndarray) -> np.ndarray:
    """
    Returns a 10x version of the head points, i.e. 10x as many points with some slight noise added to each point.

    Used for estimating scaling of head point refinement algorithm duration as a function of number of head points.
    """
    noise = np.random.normal(scale=1, size=(headPoints_trackerSpace_base.shape[0]*10, headPoints_trackerSpace_base.shape[1]))
    headPoints_trackerSpace_10x = np.repeat(headPoints_trackerSpace_base, 10, axis=0) + noise
    return headPoints_trackerSpace_10x


@pytest.fixture
def headPoints_trackerSpace(headPoints_trackerSpace_base: np.ndarray) -> np.ndarray:
    return headPoints_trackerSpace_base

# @pytest.fixture
# def headPoints_trackerSpace(headPoints_trackerSpace_base: np.ndarray) -> np.ndarray:
#     return headPoints_trackerSpace_base


@pytest.mark.asyncio
@pytest.mark.order(after='test_tools.py::test_calibrateCoil')
async def test_initialFiducialRegistration(navigatorGUIWithoutSession: NavigatorGUI,
                                           workingDir: str,
                                           screenshotsDataSourcePath: str,
                                           trackerToMRITransf: np.ndarray):
    navigatorGUI = navigatorGUIWithoutSession

    sessionPath = utils.copySessionFolder(workingDir, 'CalibrateCoil', 'InitialFiducialRegistration')

    # open session
    navigatorGUI.manageSessionPanel.loadSession(sesFilepath=sessionPath)

    await asyncio.sleep(1.)

    # equivalent to clicking on tab
    navigatorGUI._activateView(navigatorGUI.subjectRegistrationPanel.key)

    # give time for initialization
    await navigatorGUI.subjectRegistrationPanel.finishedAsyncInitializationEvent.wait()
    _disableHeadPtsDensityOverlay(navigatorGUI)
    await asyncio.sleep(1.)

    assert navigatorGUI.activeViewKey == navigatorGUI.subjectRegistrationPanel.key

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_Empty',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    reg = navigatorGUI.session.subjectRegistration
    fids = reg.fiducials

    plannedFidCoords_MRISpace = {key: fid.plannedCoord for key, fid in fids.items() if 'Nose' not in key}
    assert len(plannedFidCoords_MRISpace) == 3

    MRIToTrackerTransf = invertTransform(trackerToMRITransf)

    toSampleFidCoords_trackerSpace = {key: applyTransform(MRIToTrackerTransf, coord)
                                      for key, coord in plannedFidCoords_MRISpace.items()}

    # TODO: set tracker and pointer positions, sample each fiducial
    logger.debug(f'Getting subject tracker pose')
    trackerKey = navigatorGUI.session.tools.subjectTracker.key
    trackerPose_worldSpace = navigatorGUI.subjectRegistrationPanel._positionsClient.getLatestTransf(trackerKey)

    pointerKey = navigatorGUI.session.tools.pointer.key
    for fidKey, coord in toSampleFidCoords_trackerSpace.items():
        logger.debug(f'Registering fiducial {fidKey}')
        pointerPose_trackerSpace = composeTransform(np.eye(3), coord)
        pointerPose_worldSpace = concatenateTransforms((pointerPose_trackerSpace,
                                                       trackerPose_worldSpace))
        await utils.setSimulatedToolPose(navigatorGUI=navigatorGUI,
                                   key=pointerKey,
                                   transf=pointerPose_worldSpace)

        await asyncio.sleep(1.)

        # equivalent to clicking on corresponding entry in table
        navigatorGUI.subjectRegistrationPanel._fidTblWdgt.currentCollectionItemKey = fidKey

        await asyncio.sleep(1.)

        # equivalent to clicking on sample button
        navigatorGUI.subjectRegistrationPanel._sampleFiducialBtn.click()

    await asyncio.sleep(1.)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_InitialFiducialsPreAlign',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # equivalent to clicking on align button
    navigatorGUI.subjectRegistrationPanel._alignToFiducialsBtn.click()

    await asyncio.sleep(1.)

    # dodge pointer position slightly to update distance readouts
    newPose = pointerPose_worldSpace.copy()
    newPose[2, 3] += 2
    await utils.setSimulatedToolPose(navigatorGUI=navigatorGUI,
                                     key=pointerKey,
                                     transf=newPose)

    await asyncio.sleep(1.)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_InitialFiducials',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # equivalent to clicking save button
    navigatorGUI.manageSessionPanel._onSaveSessionBtnClicked(checked=False)

    ses = utils.assertSavedSessionIsValid(sessionPath)

    # new transform should be identical(ish) to planned transform
    assert array_equalish(ses.subjectRegistration.trackerToMRITransf, trackerToMRITransf)


@pytest.mark.asyncio
@pytest.mark.skip(reason='For troubleshooting')
async def test_openHeadRegistrationSession(workingDir):
    await utils.openSessionForInteraction(workingDir, 'HeadPointAcquisition')

@pytest.mark.asyncio
@pytest.mark.order(after='test_initialFiducialRegistration')
async def test_acquireHeadPoints(navigatorGUIWithoutSession: NavigatorGUI,
                                   workingDir: str,
                                   screenshotsDataSourcePath: str,
                                   trackerToMRITransf: np.ndarray,
                                   headPoints_trackerSpace: np.ndarray):
    """
    Make this a separate test from later head point refinement test so that we have a deterministic output
    (i.e. without non-deterministic head point alignment) for use in later tests, e.g. basic navigation, while
    still displaying some acquired head points.
    """
    navigatorGUI = navigatorGUIWithoutSession

    sessionPath = utils.copySessionFolder(workingDir, 'InitialFiducialRegistration', 'HeadPointAcquisition')

    # open session
    navigatorGUI.manageSessionPanel.loadSession(sesFilepath=sessionPath)

    await asyncio.sleep(1.)

    # equivalent to clicking on tab
    navigatorGUI._activateView(navigatorGUI.subjectRegistrationPanel.key)

    # give time for initialization
    await navigatorGUI.subjectRegistrationPanel.finishedAsyncInitializationEvent.wait()
    assert navigatorGUI.subjectRegistrationPanel._showHeadPtsDensityCheckbox.checkState() \
           == QtCore.Qt.CheckState.PartiallyChecked, 'Density overlay should default to auto'
    _disableHeadPtsDensityOverlay(navigatorGUI)
    await asyncio.sleep(1.)

    assert navigatorGUI.activeViewKey == navigatorGUI.subjectRegistrationPanel.key

    # in auto mode, mouseover before any head points are sampled should not trigger density overlay
    panel = navigatorGUI.subjectRegistrationPanel
    assert len(navigatorGUI.session.subjectRegistration.sampledHeadPoints) == 0
    panel._showHeadPtsDensityCheckbox.setCheckState(QtCore.Qt.CheckState.PartiallyChecked)
    panel._onHeadPtsBoxHoverChanged(True)
    assert not panel._getHeadPtsDensityAutoState()[0]
    panel._onHeadPtsBoxHoverChanged(False)
    assert panel._headPtsBoxLastHoverTime is None, 'Hover before any head points were sampled should not be remembered'
    _disableHeadPtsDensityOverlay(navigatorGUI)

    offset_MRISpace = np.asarray([0., 0., 5.])  # add an offset to simulate fiducials having been slightly off, will be refined by head points
    transf_MRI1ToMRI2 = composeTransform(np.eye(3), offset_MRISpace)

    logger.debug(f'Getting subject tracker pose')
    trackerKey = navigatorGUI.session.tools.subjectTracker.key
    trackerPose_worldSpace = navigatorGUI.subjectRegistrationPanel._positionsClient.getLatestTransf(trackerKey)

    pointerKey = navigatorGUI.session.tools.pointer.key
    for iCoord, coord in enumerate(headPoints_trackerSpace):
        logger.debug(f'Sampling head point {iCoord}')
        adjCoord = applyTransform((trackerToMRITransf, transf_MRI1ToMRI2, invertTransform(trackerToMRITransf)), coord)
        pointerPose_trackerSpace = composeTransform(np.eye(3), adjCoord)
        pointerPose_worldSpace = concatenateTransforms((pointerPose_trackerSpace,
                                                        trackerPose_worldSpace))
        await utils.setSimulatedToolPose(navigatorGUI=navigatorGUI,
                                         key=pointerKey,
                                         transf=pointerPose_worldSpace)

        await asyncio.sleep(1.)

        # equivalent to clicking on sample head point button
        navigatorGUI.subjectRegistrationPanel._sampleHeadPtsBtn.click()

    # camera should have rotated to view head from side of latest sampled head point
    subReg = navigatorGUI.session.subjectRegistration
    await utils.assertFollowSampleCameraBehavior(
        followSampleCamera=navigatorGUI.subjectRegistrationPanel._followSampleCamera,
        session=navigatorGUI.session,
        settingKey='doRotateViewToLatestHeadPt',
        latestPoint_MRISpace=applyTransform(subReg.trackerToMRITransf, np.asarray(subReg.sampledHeadPoints)[-1]))

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_HeadPointAcquisition',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # show head point density overlay (forced on)
    panel = navigatorGUI.subjectRegistrationPanel
    densityCheckbox = panel._showHeadPtsDensityCheckbox
    assert densityCheckbox.checkState() == QtCore.Qt.CheckState.Unchecked
    assert not panel._headPtsDensitySigmaField.isEnabled()
    densityCheckbox.setCheckState(QtCore.Qt.CheckState.Checked)
    await asyncio.sleep(1.)
    assert panel._headPtsDensitySigmaField.isEnabled()
    assert not panel._headPtsDensityAutoTimeoutField.isEnabled()
    assert 'headPtsDensity' in panel._actors
    assert panel._headPtsDensityIsShown
    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_HeadPointDensity',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # changing overlay strength re-creates actor with new colormap; should still be shown
    origStrength = panel._headPtsDensityStrengthField.value()
    origActor = panel._actors['headPtsDensity']
    panel._headPtsDensityStrengthField.setValue(100)
    await asyncio.sleep(1.)
    assert panel._actors['headPtsDensity'] is not origActor
    assert panel._headPtsDensityIsShown
    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_HeadPointDensity_FullStrength',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)
    panel._headPtsDensityStrengthField.setValue(origStrength)
    await asyncio.sleep(0.5)

    # skewing color start re-creates actor with new colormap; should still be shown
    origActor = panel._actors['headPtsDensity']
    origColorStart = panel._headPtsDensityColorStartField.value()
    panel._headPtsDensityColorStartField.setValue(50)
    await asyncio.sleep(1.)
    assert panel._actors['headPtsDensity'] is not origActor
    assert panel._headPtsDensityIsShown
    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_HeadPointDensity_ColorStart50',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)
    panel._headPtsDensityColorStartField.setValue(origColorStart)
    await asyncio.sleep(0.5)

    # changing overlay color re-creates actor with new colormap; reset button restores default
    origActor = panel._actors['headPtsDensity']
    assert not panel._headPtsDensityColorResetBtn.isVisibleTo(panel._headPtsDensityColorResetBtn.parentWidget())
    panel._setHeadPtsDensityColor('#8e5cc4')
    await asyncio.sleep(1.)
    assert panel._actors['headPtsDensity'] is not origActor
    assert panel._headPtsDensityIsShown
    assert panel._headPtsDensityColorResetBtn.isVisibleTo(panel._headPtsDensityColorResetBtn.parentWidget())
    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_HeadPointDensity_Violet',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)
    panel._headPtsDensityColorResetBtn.click()
    await asyncio.sleep(0.5)
    assert panel._headPtsDensityColor == panel._headPtsDensityDefaultColor
    assert not panel._headPtsDensityColorResetBtn.isVisibleTo(panel._headPtsDensityColorResetBtn.parentWidget())

    # auto mode
    # (clear hover/focus state so result doesn't depend on where the real mouse cursor happens to be)
    panel._headPtsBoxIsHovered = False
    panel._headPtsBoxLastHoverTime = None
    panel._headPtsTblWdgt.tableView.clearFocus()
    # (use long timeout so "recently sampled" doesn't depend on how long the preceding screenshot steps took)
    origAutoTimeout = panel._headPtsDensityAutoTimeoutField.value()
    panel._headPtsDensityAutoTimeoutField.setValue(3600.)
    densityCheckbox.setCheckState(QtCore.Qt.CheckState.PartiallyChecked)
    await asyncio.sleep(0.5)
    assert panel._headPtsDensityAutoTimeoutField.isEnabled()
    assert panel._headPtsDensityIsShown, 'Should be shown in auto mode since head points were just sampled'

    panel._headPtsDensityAutoTimeoutField.setValue(1.)
    await asyncio.sleep(2.)
    assert not panel._headPtsDensityIsShown, 'Should be hidden after auto timeout since last sample'
    assert 'headPtsDensity' in panel._actors, 'Actor should be hidden, not removed, in auto mode'

    panel._onHeadPtsBoxHoverChanged(True)  # simulate mouse entering head points section
    await asyncio.sleep(0.5)
    assert panel._headPtsDensityIsShown, 'Should be shown while head points section is hovered'
    panel._onHeadPtsBoxHoverChanged(False)
    await asyncio.sleep(0.2)
    assert panel._headPtsDensityIsShown, 'Should still be shown shortly after mouse leaves'
    await asyncio.sleep(2.)
    assert not panel._headPtsDensityIsShown, 'Should be hidden after auto timeout since last hover'
    panel._headPtsDensityAutoTimeoutField.setValue(origAutoTimeout)

    # hide overlay so later screenshots are unaffected
    densityCheckbox.setCheckState(QtCore.Qt.CheckState.Unchecked)
    await asyncio.sleep(1.)
    assert 'headPtsDensity' not in panel._actors
    assert not panel._headPtsDensityIsShown
    assert 'surf' in panel._actors

    # equivalent to clicking save button
    navigatorGUI.manageSessionPanel._onSaveSessionBtnClicked(checked=False)

    ses = utils.assertSavedSessionIsValid(sessionPath)


@pytest.mark.asyncio
@pytest.mark.order(after='test_initialFiducialRegistration')
async def test_headPointRefinement(navigatorGUIWithoutSession: NavigatorGUI,
                                   workingDir: str,
                                   screenshotsDataSourcePath: str,
                                   trackerToMRITransf: np.ndarray,
                                   headPoints_trackerSpace: np.ndarray,
                                   monkeypatch: pytest.MonkeyPatch):
    navigatorGUI = navigatorGUIWithoutSession

    # Head points are sampled recently in this test, so re-aligning after resampling fiducials will ask whether
    # the tracker moved. Answer yes for this test (other responses are tested in test_headPointTrackerMoveHandling).
    askCalls = []
    def fakeAskWhetherTrackerMoved(self, numHeadPts, newestHeadPtTime):
        askCalls.append(numHeadPts)
        return True
    monkeypatch.setattr(SubjectRegistrationPanel, '_askWhetherTrackerMoved', fakeAskWhetherTrackerMoved)

    # capture refinement summaries, only showing the real (non-blocking) dialog when requested (for screenshots)
    refinementSummaries: list[HeadPointRefinementSummary] = []
    summaryDialogs: list[QtWidgets.QMessageBox] = []
    showRealSummaryDialog = False
    origShowHeadPointRefinementSummary = SubjectRegistrationPanel._showHeadPointRefinementSummary
    def fakeShowHeadPointRefinementSummary(self, summary):
        refinementSummaries.append(summary)
        if showRealSummaryDialog:
            summaryDialogs.append(origShowHeadPointRefinementSummary(self, summary))
    monkeypatch.setattr(SubjectRegistrationPanel, '_showHeadPointRefinementSummary', fakeShowHeadPointRefinementSummary)

    # optionally pause the ICP worker thread at its first iteration, so the progress dialog can be screenshotted in
    #  a consistent state
    icpPauseRequested = False
    icpPausedEvent = threading.Event()
    icpResumeEvent = threading.Event()
    origEstimateAligningTransform = SubjectRegistrationPanelModule.estimateAligningTransform
    def pausableEstimateAligningTransform(*args, progressCallback=None, **kwargs):
        if progressCallback is None or not icpPauseRequested:
            return origEstimateAligningTransform(*args, progressCallback=progressCallback, **kwargs)

        def pausingProgressCallback(progress: ICPProgress):
            progressCallback(progress)
            if progress.stage == 'Iterating' and progress.iteration == 1:
                icpPausedEvent.set()
                assert icpResumeEvent.wait(timeout=60.), 'Timed out waiting for test to resume ICP'

        return origEstimateAligningTransform(*args, progressCallback=pausingProgressCallback, **kwargs)
    monkeypatch.setattr(SubjectRegistrationPanelModule, 'estimateAligningTransform', pausableEstimateAligningTransform)

    sessionPath = utils.copySessionFolder(workingDir, 'InitialFiducialRegistration', 'HeadPointRefinement')

    # open session
    navigatorGUI.manageSessionPanel.loadSession(sesFilepath=sessionPath)

    await asyncio.sleep(1.)

    # equivalent to clicking on tab
    navigatorGUI._activateView(navigatorGUI.subjectRegistrationPanel.key)

    # give time for initialization
    await navigatorGUI.subjectRegistrationPanel.finishedAsyncInitializationEvent.wait()
    _disableHeadPtsDensityOverlay(navigatorGUI)
    await asyncio.sleep(1.)

    assert navigatorGUI.activeViewKey == navigatorGUI.subjectRegistrationPanel.key

    offset_MRISpace = np.asarray([0., 0., 5.])  # add an offset to simulate fiducials having been slightly off, will be refined by head points
    transf_MRI1ToMRI2 = composeTransform(np.eye(3), offset_MRISpace)

    logger.debug(f'Getting subject tracker pose')
    trackerKey = navigatorGUI.session.tools.subjectTracker.key
    trackerPose_worldSpace = navigatorGUI.subjectRegistrationPanel._positionsClient.getLatestTransf(trackerKey)

    pointerKey = navigatorGUI.session.tools.pointer.key
    for iCoord, coord in enumerate(headPoints_trackerSpace):
        logger.debug(f'Sampling head point {iCoord}')
        adjCoord = applyTransform((trackerToMRITransf, transf_MRI1ToMRI2, invertTransform(trackerToMRITransf)), coord)
        pointerPose_trackerSpace = composeTransform(np.eye(3), adjCoord)
        pointerPose_worldSpace = concatenateTransforms((pointerPose_trackerSpace,
                                                        trackerPose_worldSpace))
        await utils.setSimulatedToolPose(navigatorGUI=navigatorGUI,
                                         key=pointerKey,
                                         transf=pointerPose_worldSpace)

        await asyncio.sleep(0.2)

        # equivalent to clicking on sample head point button
        navigatorGUI.subjectRegistrationPanel._sampleHeadPtsBtn.click()

    await asyncio.sleep(1.)

    logger.debug('Setting refinement weights')
    navigatorGUI.subjectRegistrationPanel._refineWeightsField.setText('[0, 0.1]')
    navigatorGUI.subjectRegistrationPanel._refineWeightsField.editingFinished.emit()  # not emitted by programmatic changes
    await asyncio.sleep(1.)

    panel = navigatorGUI.subjectRegistrationPanel

    logger.debug('Starting then cancelling refinement with head points')
    preRefinementTransf = navigatorGUI.session.subjectRegistration.trackerToMRITransf.copy()
    panel._refineWithHeadpointsBtn.click()
    await asyncio.sleep(0.2)
    assert not panel._refineWithHeadpointsBtn.isEnabled(), 'Refine button should be disabled while refining'
    assert panel._refinementProgressDialog is not None, 'Progress dialog should be shown while refining'
    panel._refinementProgressDialog.canceled.emit()  # equivalent to clicking cancel
    await panel._refinementTask
    await asyncio.sleep(0.1)
    assert panel._refinementProgressDialog is None
    assert panel._refineWithHeadpointsBtn.isEnabled(), 'Refine button should be re-enabled after cancelling'
    assert np.array_equal(navigatorGUI.session.subjectRegistration.trackerToMRITransf, preRefinementTransf), \
        'Cancelled refinement should not change registration'
    assert len(refinementSummaries) == 0

    logger.debug('Refining with head points')
    icpPauseRequested = True
    showRealSummaryDialog = True
    panel._refineWithHeadpointsBtn.click()
    try:
        while not icpPausedEvent.is_set():
            assert not panel._refinementTask.done(), 'Refinement finished without pausing'
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.5)  # allow progress label update to be processed and painted
        assert panel._refinementProgressDialog is not None
        assert 'Iteration 1' in panel._refinementProgressDialog.labelText()
        await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                                sessionPath=sessionPath,
                                                screenshotName='HeadRegistration_HeadPointRefinementProgress',
                                                screenshotsDataSourcePath=screenshotsDataSourcePath,
                                                wdgt=panel._refinementProgressDialog)
    finally:
        icpResumeEvent.set()
        icpPauseRequested = False
    await panel._refinementTask

    assert len(summaryDialogs) == 1
    summaryDialog = summaryDialogs[0]
    await asyncio.sleep(0.5)  # allow dialog to be painted
    assert summaryDialog.isVisible()
    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_HeadPointRefinementSummary',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath,
                                            wdgt=summaryDialog)
    summaryDialog.accept()
    showRealSummaryDialog = False
    await asyncio.sleep(0.2)
    assert summaryDialog not in panel._nonBlockingDialogs

    assert len(refinementSummaries) == 1
    summary = refinementSummaries[0]
    assert summary.numHeadPts == len(headPoints_trackerSpace)
    assert np.array_equal(summary.origTrackerToMRITransf, preRefinementTransf)
    assert np.array_equal(summary.newTrackerToMRITransf, navigatorGUI.session.subjectRegistration.trackerToMRITransf)
    assert summary.distsToSkinAfter.mean() < summary.distsToSkinBefore.mean(), \
        'Refinement should bring head points closer to skin'
    assert summary.headPtDisplacements.mean() > 1., 'Expected refinement to correct for simulated offset'
    assert len(summary.fidErrorsBefore) >= 3 and summary.fidErrorsBefore.keys() == summary.fidErrorsAfter.keys()
    assert len(summary.toHTML()) > 0
    assert panel._refineWithHeadpointsBtn.isEnabled(), 'Refine button should be re-enabled after refining'

    await asyncio.sleep(1.)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_HeadPointRefinement',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # equivalent to clicking save button
    navigatorGUI.manageSessionPanel._onSaveSessionBtnClicked(checked=False)

    ses = utils.assertSavedSessionIsValid(sessionPath)

    # new transform after refinement should not be identical(ish) to planned transform
    refinedTrackerToMRITransf = ses.subjectRegistration.trackerToMRITransf
    assert not array_equalish(refinedTrackerToMRITransf, trackerToMRITransf)

    preMoveHeadPoints = navigatorGUI.session.subjectRegistration.sampledHeadPoints.asList()

    # re-aligning to fiducials should bring it back to planned transform
    # equivalent to clicking on align button
    navigatorGUI.subjectRegistrationPanel._alignToFiducialsBtn.click()

    await asyncio.sleep(1.)

    assert array_equalish(navigatorGUI.session.subjectRegistration.trackerToMRITransf, trackerToMRITransf)

    # unrefining should not have changed head points themselves
    postMoveHeadPoints = navigatorGUI.session.subjectRegistration.sampledHeadPoints.asList()
    assert array_equalish(np.asarray(preMoveHeadPoints), np.asarray(postMoveHeadPoints))
    assert len(askCalls) == 0, 'Should not ask about tracker movement when fiducials were not resampled'

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_Unrefined',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # re-refining should produce approximately same refined transform
    navigatorGUI.subjectRegistrationPanel._refineWithHeadpointsBtn.click()
    await navigatorGUI.subjectRegistrationPanel._refinementTask
    assert len(refinementSummaries) == 2

    await asyncio.sleep(1.0)

    assert not array_equalish(navigatorGUI.session.subjectRegistration.trackerToMRITransf, trackerToMRITransf)
    assert array_equalish(navigatorGUI.session.subjectRegistration.trackerToMRITransf, refinedTrackerToMRITransf)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_Rerefined',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # resamping fiducial(s) after head point refinement and then re-aligning should trigger transformation of head points
    pointerKey = navigatorGUI.session.tools.pointer.key
    fidKey = 'RPA'
    origSampledFidCoord_trackerSpace = navigatorGUI.session.subjectRegistration.fiducials[fidKey].sampledCoord
    newSampledFidCoord_trackerSpace = origSampledFidCoord_trackerSpace + np.asarray([0., 0., 20.])
    pointerPose_trackerSpace = composeTransform(np.eye(3), newSampledFidCoord_trackerSpace)
    pointerPose_worldSpace = concatenateTransforms((pointerPose_trackerSpace,
                                                        trackerPose_worldSpace))
    await utils.setSimulatedToolPose(navigatorGUI=navigatorGUI,
                                     key=pointerKey,
                                     transf=pointerPose_worldSpace)

    await asyncio.sleep(1.)

    # equivalent to clicking on corresponding entry in table
    navigatorGUI.subjectRegistrationPanel._fidTblWdgt.currentCollectionItemKey = fidKey

    await asyncio.sleep(1.)

    # equivalent to clicking on sample button
    navigatorGUI.subjectRegistrationPanel._sampleFiducialBtn.click()

    await asyncio.sleep(1.)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_RefinedThenFiducialSampled',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)
    assert not navigatorGUI.subjectRegistrationPanel._refineWithHeadpointsBtn.isEnabled(), 'Refine button should be disabled after fiducial resampling before alignment'

    preMoveHeadPoints = navigatorGUI.session.subjectRegistration.sampledHeadPoints.asList()

    # equivalent to clicking on align button
    navigatorGUI.subjectRegistrationPanel._alignToFiducialsBtn.click()

    await asyncio.sleep(1.)

    assert navigatorGUI.subjectRegistrationPanel._refineWithHeadpointsBtn.isEnabled(), 'Refine button should be enabled after alignment'

    postMoveHeadPoints = navigatorGUI.session.subjectRegistration.sampledHeadPoints.asList()

    assert len(askCalls) == 1, 'Should ask about tracker movement when recently sampled head points may be affected'
    assert not array_equalish(np.asarray(preMoveHeadPoints), np.asarray(postMoveHeadPoints))

    await asyncio.sleep(1.)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_RefinedThenRegistered',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)


@pytest.mark.asyncio
@pytest.mark.order(after='test_headPointRefinement')
async def test_headPointTrackerMoveHandling(navigatorGUIWithoutSession: NavigatorGUI,
                                            workingDir: str,
                                            monkeypatch: pytest.MonkeyPatch):
    """
    Check handling of previously sampled head points (in tracker space) when re-aligning to fiducials,
    under various conditions that may or may not indicate that the head tracker moved.
    """
    navigatorGUI = navigatorGUIWithoutSession

    sessionPath = utils.copySessionFolder(workingDir, 'HeadPointRefinement', 'HeadPointTrackerMove')

    navigatorGUI.manageSessionPanel.loadSession(sesFilepath=sessionPath)
    await asyncio.sleep(1.)
    navigatorGUI._activateView(navigatorGUI.subjectRegistrationPanel.key)
    await navigatorGUI.subjectRegistrationPanel.finishedAsyncInitializationEvent.wait()
    _disableHeadPtsDensityOverlay(navigatorGUI)
    await asyncio.sleep(1.)

    panel = navigatorGUI.subjectRegistrationPanel
    reg = navigatorGUI.session.subjectRegistration
    headPts = reg.sampledHeadPoints
    assert len(headPts) > 2

    askResponse = None
    askCalls = []

    def fakeAskWhetherTrackerMoved(self, numHeadPts, newestHeadPtTime):
        askCalls.append(numHeadPts)
        if askResponse == 'raise':
            raise AssertionError('Should not have asked whether tracker moved')
        return askResponse

    monkeypatch.setattr(SubjectRegistrationPanel, '_askWhetherTrackerMoved', fakeAskWhetherTrackerMoved)

    def getHeadPts() -> np.ndarray:
        return np.asarray(headPts.asList())

    def setHeadPtTimes(times: list[datetime]):
        headPts.replace(getHeadPts(), timesSampled=times)

    async def align():
        panel._alignToFiducialsBtn.click()
        await asyncio.sleep(0.5)

    async def resampleFiducial(fidKey: str, offset: np.ndarray):
        await asyncio.sleep(0.05)  # make sure history timestamps are distinct
        reg.fiducials[fidKey].sampledCoord = reg.fiducials[fidKey].sampledCoord + offset
        await asyncio.sleep(0.05)

    recentTime = datetime.today() - timedelta(minutes=1)
    oldTime = datetime.today() - timedelta(minutes=20)

    # start from a fresh fiducial alignment
    askResponse = 'raise'
    await align()
    setHeadPtTimes([recentTime] * len(headPts))

    # adding / removing a planned-only fiducial should not affect head points, and should not prompt
    origPts = getHeadPts()
    reg.fiducials.addItem(Fiducial(key='ExtraPlanned', plannedCoord=np.asarray([0., 0., 100.])))
    await asyncio.sleep(0.05)
    await align()
    reg.fiducials.deleteItem('ExtraPlanned')
    await asyncio.sleep(0.05)
    await align()
    assert len(askCalls) == 0
    assert array_equalish(getHeadPts(), origPts)

    # resampling with recently sampled head points should prompt; cancelling should abort alignment
    await resampleFiducial('RPA', np.asarray([0., 0., 5.]))
    origTransf = reg.trackerToMRITransf.copy()
    askResponse = None
    await align()
    assert len(askCalls) == 1
    assert array_equalish(reg.trackerToMRITransf, origTransf)
    assert array_equalish(getHeadPts(), origPts)

    # answering "no" should keep head points unchanged in tracker space, but still update registration
    askResponse = False
    await align()
    assert len(askCalls) == 2
    assert not array_equalish(reg.trackerToMRITransf, origTransf)
    assert array_equalish(getHeadPts(), origPts)

    # answering "yes" should transform head points to new tracker space
    await resampleFiducial('RPA', np.asarray([0., 0., 5.]))
    origTransf = reg.trackerToMRITransf.copy()
    askResponse = True
    await align()
    assert len(askCalls) == 3
    expectedPts = applyTransform([origTransf, invertTransform(reg.trackerToMRITransf)], origPts)
    assert array_equalish(getHeadPts(), expectedPts)

    # old head points should be transformed automatically without asking.
    # Head points sampled after the new fiducial samples should not be transformed.
    numOld = len(headPts) // 2
    setHeadPtTimes([oldTime] * len(headPts))
    origPts = getHeadPts()
    await resampleFiducial('LPA', np.asarray([0., 0., 5.]))
    newTimes = [oldTime] * numOld + [datetime.today()] * (len(headPts) - numOld)
    setHeadPtTimes(newTimes)
    origTransf = reg.trackerToMRITransf.copy()
    askResponse = 'raise'
    await align()
    assert len(askCalls) == 3
    expectedPts = origPts.copy()
    expectedPts[:numOld] = applyTransform([origTransf, invertTransform(reg.trackerToMRITransf)], origPts[:numOld])
    assert array_equalish(getHeadPts(), expectedPts)

    # head point sample times should be preserved through transformation and save/load
    assert all(abs(t - newT) < timedelta(milliseconds=1) for t, newT in zip(headPts.timesSampled, newTimes, strict=True))
    navigatorGUI.manageSessionPanel._onSaveSessionBtnClicked(checked=False)
    ses = utils.assertSavedSessionIsValid(sessionPath)
    assert ses.subjectRegistration.sampledHeadPoints.timesSampledAsList() == headPts.timesSampledAsList()


@pytest.mark.asyncio
@pytest.mark.order(after='test_headPointRefinement')
async def test_fiducialConversion(navigatorGUIWithoutSession: NavigatorGUI,
                                  workingDir: str,
                                  screenshotsDataSourcePath: str,
                                  trackerToMRITransf: np.ndarray,
                                  headRefCoord_trackerSpace: np.ndarray):
    navigatorGUI = navigatorGUIWithoutSession

    sessionPath = utils.copySessionFolder(workingDir, 'HeadPointRefinement', 'FiducialConversion')

    # open session
    navigatorGUI.manageSessionPanel.loadSession(sesFilepath=sessionPath)

    await asyncio.sleep(1.)

    # give time for initialization
    await navigatorGUI.subjectRegistrationPanel.finishedAsyncInitializationEvent.wait()
    _disableHeadPtsDensityOverlay(navigatorGUI)
    await asyncio.sleep(1.)

    assert navigatorGUI.activeViewKey == navigatorGUI.subjectRegistrationPanel.key

    reg = navigatorGUI.session.subjectRegistration
    fids = reg.fiducials

    # select existing fiducials
    navigatorGUI.subjectRegistrationPanel._fidTblWdgt.selectedCollectionItemKeys = ['NAS', 'LPA', 'RPA']

    # convert to planned
    navigatorGUI.subjectRegistrationPanel._newFidFromSampleBtn.click()

    navigatorGUI.subjectRegistrationPanel._fidTblWdgt.resizeColumnsToContents()

    await asyncio.sleep(1.)

    # equivalent to clicking save button
    navigatorGUI.manageSessionPanel._onSaveSessionBtnClicked(checked=False)

    ses = utils.assertSavedSessionIsValid(sessionPath)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_FiducialsConverted',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # add head reference point
    logger.debug(f'Getting subject tracker pose')
    trackerKey = navigatorGUI.session.tools.subjectTracker.key
    trackerPose_worldSpace = navigatorGUI.subjectRegistrationPanel._positionsClient.getLatestTransf(trackerKey)

    pointerKey = navigatorGUI.session.tools.pointer.key

    pointerPose_trackerSpace = composeTransform(np.eye(3), headRefCoord_trackerSpace)
    pointerPose_worldSpace = concatenateTransforms((pointerPose_trackerSpace,
                                                    trackerPose_worldSpace))
    await utils.setSimulatedToolPose(navigatorGUI=navigatorGUI,
                                     key=pointerKey,
                                     transf=pointerPose_worldSpace)

    await asyncio.sleep(1.)

    navigatorGUI.subjectRegistrationPanel._newFidFromPointerBtn.click()

    await asyncio.sleep(1.)

    fidKey = list(navigatorGUI.session.subjectRegistration.fiducials.keys())[-1]
    assert fidKey.startswith('SampledFiducial')
    newFidKey = 'HeadRef'
    navigatorGUI.session.subjectRegistration.fiducials[fidKey].key = newFidKey
    navigatorGUI.session.subjectRegistration.fiducials[newFidKey].alignmentWeight = 100.

    navigatorGUI.subjectRegistrationPanel._fidTblWdgt.resizeColumnsToContents()

    await asyncio.sleep(1.)

    # equivalent to clicking save button
    navigatorGUI.manageSessionPanel._onSaveSessionBtnClicked(checked=False)

    ses = utils.assertSavedSessionIsValid(sessionPath)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_WithHeadRef',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)

    # move pointer and re-sample head ref to demonstrate error indicator
    newHeadRefCoord_trackerSpace = headRefCoord_trackerSpace + np.asarray([5, -10, -17.])
    pointerPose_trackerSpace = composeTransform(np.eye(3), newHeadRefCoord_trackerSpace)
    pointerPose_worldSpace = concatenateTransforms((pointerPose_trackerSpace,
                                                    trackerPose_worldSpace))
    await utils.setSimulatedToolPose(navigatorGUI=navigatorGUI,
                                     key=pointerKey,
                                     transf=pointerPose_worldSpace)

    navigatorGUI.subjectRegistrationPanel._fidTblWdgt.selectedCollectionItemKeys = [newFidKey]

    await asyncio.sleep(1.)

    navigatorGUI.subjectRegistrationPanel._sampleFiducialBtn.click()

    await asyncio.sleep(1.)

    await utils.captureAndCompareScreenshot(navigatorGUI=navigatorGUI,
                                            sessionPath=sessionPath,
                                            screenshotName='HeadRegistration_WithHeadRefResampled',
                                            screenshotsDataSourcePath=screenshotsDataSourcePath)




@pytest.mark.asyncio
@pytest.mark.skip('For troubleshooting')
async def test_openFiducialConversion(workingDir):
    await utils.openSessionForInteraction(workingDir, 'FiducialConversion')
