from __future__ import annotations

import asyncio
import contextlib
import logging
import numpy as np
import os
import pyperclip
import pytest
import pytest_asyncio
import shutil
import time
import typing as tp

if tp.TYPE_CHECKING:
    from NaviNIBS.Navigator.GUI.NavigatorGUI import NavigatorGUI
from NaviNIBS.Navigator.Model.Session import Session
from NaviNIBS.util.testing.freshness import resolveTestWorkingDir

logger = logging.getLogger(__name__)


@pytest.fixture
def existingResourcesDataPath():
    """
    Where pre-generated test resource files are stored before being copied for tests
    :return:
    """
    return os.path.join(os.path.dirname(__file__), '..', '..', 'data')


@pytest.fixture
def screenshotsDataSourcePath(existingResourcesDataPath):
    return os.path.join(existingResourcesDataPath, 'testScreenshots')


@pytest.fixture(scope='session')
def workingDir(request):
    # note: path resolution lives in the freshness plugin so the test freshness registry/config land
    # in the same directory; this fixture delegates to keep a single source of truth.
    # (this directory is not auto-deleted)
    yield resolveTestWorkingDir(request.config)


@pytest_asyncio.fixture(scope='function')
async def navigatorGUIWithoutSession() -> NavigatorGUI:

    if True:
        # make sure specific globals are cleared between tests
        from NaviNIBS.Navigator.TargetingCoordinator import TargetingCoordinator
        TargetingCoordinator._resetSingleton()

    if True:
        # disable dark mode for consistent test screenshots
        os.environ['QT_QPA_PLATFORM'] = 'windows:darkmode=0'

    from NaviNIBS.Navigator.GUI.NavigatorGUI import NavigatorGUI

    navGUI = NavigatorGUI.createAndRunAsTask()
    if True:
        await raiseMainNavigatorGUI()
    yield navGUI

    logger.debug('Closing navigator GUI')

    navGUI._win.close()

    if True:
        # give time for cleanup between test runs
        counter = 0
        logger.debug('Cleaning up')
        while counter < 30 and navGUI._isRunning:
            await asyncio.sleep(1.)
        logger.debug('Done cleaning up')

async def openSessionForInteraction(workingDir, sessionKey: str):
    sessionPath = getSessionPath(workingDir, sessionKey)

    if True:
        # disable dark mode for consistent test screenshots
        os.environ['QT_QPA_PLATFORM'] = 'windows:darkmode=0'

    from NaviNIBS.Navigator.GUI.NavigatorGUI import NavigatorGUI

    app = NavigatorGUI.createAndRunAsTask(sesFilepath=sessionPath, offerAutosaveRestore=False)
    while True:
        await asyncio.sleep(1.)
        if not app._isRunning:
            break


async def raiseMainNavigatorGUI():
    logger.debug('Starting background process to raise NaviNIBS main window')
    import multiprocessing as mp
    proc = mp.Process(target=_raiseMainNavigatorGUIWindow)
    proc.start()
    while proc.is_alive():
        await asyncio.sleep(1.)


def _raiseMainNavigatorGUIWindow():
    logger.debug('Finding running NaviNIBS app')
    from pywinauto import Application as PWAApp
    app = PWAApp(backend="uia").connect(title="NaviNIBS")
    logger.debug('Finding NaviNIBS main window and raising to foreground')
    app.NaviNIBS.set_focus()
    logger.debug('Done raising NaviNIBS main window')


def test_copyWorkingDirToClipboard(workingDir):
    pyperclip.copy(workingDir)


def getSessionPath(workingDir: str, key: str, ext: str | None = None,
                   deleteIfExists: bool = False):
    sesPath = os.path.join(workingDir, f'Test_{key}.navinibsdir')
    if ext is not None:
        sesPath += ext

    if deleteIfExists and os.path.exists(sesPath):
        logger.debug(f'Deleting existing session at {sesPath}')
        shutil.rmtree(sesPath)

    return sesPath


def getNewSessionPath(workingDir: str, key: str, ext: str | None = None):
    sesPath = getSessionPath(workingDir, key)
    counter = 0
    while os.path.exists(sesPath):
        counter += 1
        sesPath = getSessionPath(workingDir, f'{key}_{counter}', ext)
    return sesPath


def copySessionFolder(workingDir: str, fromPathKey: str, toPathKey: str) -> str:
    """
    Copy session folder from one location to another, deleting the destination if it already exists.

    Returns destination path
    """
    fromPath = getSessionPath(workingDir, fromPathKey)
    toPath = getSessionPath(workingDir, toPathKey)
    if os.path.exists(toPath):
        shutil.rmtree(toPath)
    shutil.copytree(fromPath, toPath)

    return toPath


def assertSavedSessionIsValid(sessionPath: str) -> Session:
    if os.path.isfile(sessionPath):
        ses = Session.loadFromFile(filepath=sessionPath)
    else:
        ses = Session.loadFromFolder(folderpath=sessionPath)

    # load would have thrown exception if there was an issue

    # TODO: maybe do some jsonschema validation here

    return ses


async def waitForever():
    """
    For debug purposes only
    """
    while True:
        await asyncio.sleep(1.)


async def captureAndCompareScreenshot(navigatorGUI: NavigatorGUI, 
                                      sessionPath: str, 
                                      screenshotName: str, 
                                      screenshotsDataSourcePath: str,
                                      wdgt: tp.Any | None = None):
    await raiseMainNavigatorGUI()

    if wdgt is not None and wdgt.isWindow():
        # raising main window may have deactivated a separate (e.g. non-modal dialog) window, so re-activate it
        #  so that it doesn't appear inactive in the screenshot
        wdgt.raise_()
        wdgt.activateWindow()
        await asyncio.sleep(0.3)

    ext = '.png'
    screenshotPath = os.path.join(sessionPath, screenshotName + ext)
    captureScreenshot(navigatorGUI, screenshotPath, wdgt=wdgt)
    pyperclip.copy(screenshotPath)

    compareToPath = os.path.join(screenshotsDataSourcePath, screenshotName + ext)
    if not os.path.exists(compareToPath):
        logger.warning(f'No comparison screenshot found at {compareToPath}')
        return

    compareImages(screenshotPath,
                        compareToPath,
                        doAssertEqual=False)


def captureScreenshot(navigatorGUI: NavigatorGUI, saveToPath: str, wdgt: tp.Any | None = None):
    from PIL import ImageGrab

    if wdgt is None:
        wdgt = navigatorGUI._win
    pos = wdgt.frameGeometry()
    bbox = tuple(x * wdgt.devicePixelRatio() for x in (pos.left(), pos.top(), pos.right(), pos.bottom()))
    logger.info(f'Saving screenshot to {saveToPath}')
    ImageGrab.grab(bbox).save(saveToPath)


def compareImages(img1Path: str, img2Path: str, doAssertEqual: bool = True, diffAmtThreshold: int = 0):
    from PIL import ImageChops, Image
    with Image.open(img1Path) as im1, Image.open(img2Path) as im2:
        if im1.size != im2.size:
            # don't show comparison at all if sizes are different
            if doAssertEqual:
                assert False, 'Images are different sizes'
            else:
                logger.warning('Images are different sizes')
            return
        diff = ImageChops.difference(im1, im2)
        # for some reason first row is consistently very different, so don't include in quantification
        diffAmt = np.sum(np.asarray(diff)[1:, :])
        if diff.getbbox() and diffAmt > diffAmtThreshold:
            im3 = Image.new("RGB", im2.size, (255, 0, 0))
            mask = diff.convert("L").point(lambda x: 127 if x else 0)
            im4 = im2.copy()
            im4.paste(im3, (0, 0), mask)
            toJoin = (im1, im4, im2)
            imJoined = Image.new('RGB', (sum(im.width for im in toJoin), im1.height))
            xOffset = 0
            for im in toJoin:
                imJoined.paste(im, (xOffset, 0))
                xOffset += im.width
            imJoined.show()
        else:
            logger.info('Images are (approximately) equal')
        if doAssertEqual:
            assert diffAmt <= diffAmtThreshold, f'Images are different: {diffAmt}'


async def importSimulatedPositionsSnapshot(navigatorGUI: NavigatorGUI, positionsPath: str):
    from addons.NaviNIBS_Simulated_Tools.Navigator.GUI.ViewPanels.SimulatedToolsPanel import SimulatedToolsPanel
    simulatedToolsPanel: SimulatedToolsPanel = navigatorGUI._mainViewPanels['SimulatedToolsPanel']

    if not simulatedToolsPanel._hasInitialized:
        simulatedToolsPanel.finishInitialization()

    await simulatedToolsPanel.importPositionsSnapshot(positionsPath)


async def setSimulatedToolPose(navigatorGUI: NavigatorGUI, key: str, transf: np.ndarray | None):
    from addons.NaviNIBS_Simulated_Tools.Navigator.GUI.ViewPanels.SimulatedToolsPanel import SimulatedToolsPanel
    simulatedToolsPanel: SimulatedToolsPanel = navigatorGUI._mainViewPanels['SimulatedToolsPanel']

    from NaviNIBS.Devices import TimestampedToolPosition

    logger.info(f'Setting simulated tool pose: {key} {transf}')

    position = TimestampedToolPosition(
        time=time.time(),
        transf=transf)

    await simulatedToolsPanel.positionsClient.recordNewPosition_async(key=key, position=position)


@contextlib.contextmanager
def tracer(workingDir, sessionKey: str, doOpen: bool = True,
           maxStackDepth: int = -1,):
    from viztracer import VizTracer
    from datetime import datetime
    tracePath = os.path.join(workingDir, f'Test_{sessionKey}_time-%s_VizTraceResults.json' % datetime.today().strftime('%y%m%d%H%M%S'))
    try:
        with VizTracer(
                tracer_entries=5000000,
                output_file=tracePath,
                log_async=True,
                max_stack_depth=maxStackDepth,
        ) as tracer:
            yield tracer
    finally:
        logger.info(f'VizTrace results saved to {tracePath}')
        if doOpen:
            import subprocess
            subprocess.run(f'vizviewer {tracePath}')


async def assertFollowSampleCameraBehavior(followSampleCamera, session: Session, settingKey: str,
                                           latestPoint_MRISpace: np.ndarray, maxAngle: float = 3.):
    """
    Check that camera was rotated to face the most recently sampled point, and that the panel checkbox
    controls the corresponding (persistent) session setting and gates camera rotation.
    """
    from NaviNIBS.util.pyvista.CameraAnimation import angleBetween

    animator = followSampleCamera.animator
    if animator.task is not None:
        await animator.task

    assert getattr(session.miscSettings, settingKey) is True, 'Rotate-to-latest-sample should default to enabled'
    assert followSampleCamera.checkbox.isChecked()

    target = followSampleCamera.computeTargetCameraState(latestPoint_MRISpace)
    current = animator.getCurrentState()
    angle = angleBetween(current.offset, target.offset)
    assert angle < maxAngle, f'Camera should face latest sampled point, but was off by {angle:.1f} deg'

    # unchecking checkbox should update session setting and prevent further camera rotation
    followSampleCamera.checkbox.setChecked(False)
    assert getattr(session.miscSettings, settingKey) is False
    assert settingKey in session.miscSettings.asDict()
    otherPoint = 2 * target.focalPoint - np.asarray(latestPoint_MRISpace)  # opposite side of head
    followSampleCamera.onPointSampled(otherPoint)
    assert not animator.isAnimating
    assert np.allclose(animator.getCurrentState().position, current.position)

    # changing session setting directly should update checkbox
    setattr(session.miscSettings, settingKey, True)
    assert followSampleCamera.checkbox.isChecked()
