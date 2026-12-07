from __future__ import annotations

import asyncio

import attrs
from datetime import datetime, timedelta
import functools
import inspect
import json
import logging
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np
import os
import pathlib
import pyvista as pv
import qtawesome as qta
from qtpy import QtWidgets, QtGui, QtCore
import re
import shutil
import threading
import time
import typing as tp

from . import MainViewPanel
from NaviNIBS.Devices.ToolPositionsClient import ToolPositionsClient
from NaviNIBS.Navigator.GUI import headMeshDefaultKwargs, toolMeshDefaultKwargs
from NaviNIBS.Navigator.GUI.Widgets.MRIViews import MRISliceView
from NaviNIBS.Navigator.GUI.Widgets.SurfViews import Surf3DView
from NaviNIBS.Navigator.GUI.Widgets.TrackingStatusWidget import TrackingStatusWidget
from NaviNIBS.Navigator.GUI.Widgets.CollectionTableWidget import HeadPointsTableWidget, RegistrationFiducialsTableWidget
from NaviNIBS.Navigator.GUI.Widgets.FollowSampleCamera import FollowSampleCamera
from NaviNIBS.Navigator.Model.Session import Session
from NaviNIBS.Navigator.Model.SubjectRegistration import Fiducial, HeadPoints
from NaviNIBS.Navigator.Model.Tools import CoilTool, CalibrationPlate
if tp.TYPE_CHECKING:
    from NaviNIBS.util.pyvista import Actor
from NaviNIBS.util.pyvista import setActorUserTransform, RemotePlotterProxy, concatenateLineSegments
from NaviNIBS.util.Signaler import Signal
from NaviNIBS.util.Transforms import applyTransform, invertTransform, transformToString, stringToTransform, estimateAligningTransform, concatenateTransforms, ICPProgress
from NaviNIBS.util import makeStrUnique
from NaviNIBS.util import exceptionToStr
from NaviNIBS.util.GUI.ErrorDialog import asyncTryAndRaiseDialogOnError
from NaviNIBS.util.GUI.Icons import getIcon
from NaviNIBS.util.GUI.QCollapsibleSection import QCollapsibleSection
from NaviNIBS.util.GUI.QMouseWheelAdjustmentGuard import preventAnnoyingScrollBehaviour
from NaviNIBS.util.GUI.QFileSelectWidget import QFileSelectWidget
from NaviNIBS.util.GUI.QLineEdit import QLineEditWithValidationFeedback
from NaviNIBS.util.GUI.QTableWidgetDragRows import QTableWidgetDragRows
from NaviNIBS.util.numpy import array_equalish
from NaviNIBS.util.pyvista import DefaultBackgroundPlotter
from NaviNIBS.util.pyvista.dataset import find_closest_point, find_closest_cell
from NaviNIBS.util.GUI.QueuedRedrawMixin import QueuedRedrawMixin
from NaviNIBS.util.HeadPointCoverage import computeHeadPointCoverage, makeCoverageColormap

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class _HoverWatcher(QtCore.QObject):
    """
    Small event filter that invokes a callback with True / False when the mouse enters / leaves a watched widget.
    """
    def __init__(self, callback: tp.Callable[[bool], None], parent: QtCore.QObject | None = None):
        super().__init__(parent)
        self._callback = callback

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        match event.type():
            case QtCore.QEvent.Type.Enter:
                self._callback(True)
            case QtCore.QEvent.Type.Leave:
                self._callback(False)
        return False


@attrs.define
class _PointerDistanceReadout:
    _label: str
    _parentLayout: QtWidgets.QFormLayout
    _units: str = ' mm'
    _value: float = np.nan
    _doHideWhenNaN: bool = False

    _wdgt: tp.Optional[QtWidgets.QLabel] = attrs.field(init=False, default=None)

    def __attrs_post_init__(self):
        self.update()

    def update(self):
        if self._doHideWhenNaN and np.isnan(self._value):
            if self._wdgt is not None:
                labelWdgt = self._parentLayout.labelForField(self._wdgt)
                assert isinstance(labelWdgt, QtWidgets.QLabel)
                labelWdgt.setText('')
                self._wdgt.setText('')
            return

        text = f"{self._value:.1f}{self._units}"
        if self._wdgt is None:
            self._wdgt = QtWidgets.QLabel(text)
            self._parentLayout.addRow(self._label, self._wdgt)
        else:
            self._wdgt.setText(text)

    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, newLabel: str):
        self._label = newLabel
        if self._wdgt is not None:
            labelWdgt = self._parentLayout.labelForField(self._wdgt)
            assert isinstance(labelWdgt, QtWidgets.QLabel)
            labelWdgt.setText(self._label)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, newVal: float):
        self._value = newVal
        self.update()


@attrs.define
class _PointerDistanceReadouts(QueuedRedrawMixin):
    _session: Session = attrs.field(repr=False)
    _positionsClient: ToolPositionsClient
    _title: str = 'Current pointer position'

    _wdgt: QtWidgets.QGroupBox = attrs.field(init=False)
    _layout: QtWidgets.QFormLayout = attrs.field(init=False)

    _distToSkinReadout: _PointerDistanceReadout = attrs.field(init=False)
    _distToPlannedFidReadout: _PointerDistanceReadout = attrs.field(init=False)
    _distToSampledFidReadout: _PointerDistanceReadout = attrs.field(init=False)

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        self._wdgt = QtWidgets.QGroupBox(self._title)
        self._layout = QtWidgets.QFormLayout()
        self._wdgt.setLayout(self._layout)

        self._distToSkinReadout = _PointerDistanceReadout(
            label='Dist to skin',
            parentLayout=self._layout,
            doHideWhenNaN=False
        )

        self._distToPlannedFidReadout = _PointerDistanceReadout(
            label='Dist to planned fid',
            parentLayout=self._layout,
            doHideWhenNaN=True
        )

        self._distToSampledFidReadout = _PointerDistanceReadout(
            label='Dist to sampled fid',
            parentLayout=self._layout,
            doHideWhenNaN=True
        )

        self._positionsClient.sigLatestPositionsChanged.connect(
            lambda *_: self._queueRedraw(which='update'))
        self._session.subjectRegistration.fiducials.sigItemsChanged.connect(
            lambda *_: self._queueRedraw(which='update'))
        self._session.subjectRegistration.sigTrackerToMRITransfChanged.connect(
            lambda *_: self._queueRedraw(which='update'))

    @property
    def wdgt(self):
        return self._wdgt

    @property
    def session(self):
        return self._session

    @session.setter
    def session(self, newSes: Session):
        self._session = newSes

    def _redraw(self, which: str = 'update', **kwargs):
        super()._redraw(which=which, **kwargs)
        if which == 'update':
            self._update()

    def _update(self):
        pointerToCameraTransf = self._positionsClient.getLatestTransf(self.session.tools.pointer.trackerKey, None)
        subjectTrackerToCameraTransf = self._positionsClient.getLatestTransf(self.session.tools.subjectTracker.trackerKey, None)

        if pointerToCameraTransf is None or subjectTrackerToCameraTransf is None:
            # TODO: report NaNs for all distances
            return

        pointerCoord_relToSubTracker = applyTransform([self.session.tools.pointer.toolToTrackerTransf,
                                                       pointerToCameraTransf,
                                                       invertTransform(subjectTrackerToCameraTransf)
                                                       ], np.zeros((3,)), doCheck=False)

        subjectTrackerToMRITransf = self.session.subjectRegistration.trackerToMRITransf
        if subjectTrackerToMRITransf is None:
            # TODO: report NaNS for all distances
            return

        pointerCoord_MRISpace = applyTransform(subjectTrackerToMRITransf, pointerCoord_relToSubTracker, doCheck=False)

        # find distance to skin
        if False:
            # find closest point, constrained to vertices in surf
            closestPtIndex = find_closest_point(self.session.headModel.skinSurf, pointerCoord_MRISpace)
            closestPt = self.session.headModel.skinSurf.points[closestPtIndex, :]
        else:
            # find closest point, anywhere in surf
            _, closestPt = find_closest_cell(self.session.headModel.skinSurf, point=pointerCoord_MRISpace, return_closest_point=True)
        dist = np.linalg.norm(closestPt - pointerCoord_MRISpace)
        self._distToSkinReadout.value = dist

        # determine which fiducial to compare to
        plannedFiducialCoords = self.session.subjectRegistration.fiducials.plannedFiducials
        sampledFiducialCoords = self.session.subjectRegistration.fiducials.sampledFiducials

        # look at both planned and sampled fiducials to choose single closest, then use that for both planned and sampled

        whichFidClosest: tp.Optional[str] = None
        closestDist = np.inf

        for whichType, coords in (('planned', plannedFiducialCoords), ('sampled', sampledFiducialCoords)):
            for whichFid, coord in coords.items():
                if coord is None:  # e.g. fiducial not yet sampled
                    continue
                if whichType == 'sampled':
                    # must do extra coordinate conversion from head tracker space to MRI space
                    coord = applyTransform(subjectTrackerToMRITransf, coord, doCheck=False)
                dist = np.linalg.norm(coord - pointerCoord_MRISpace)
                if dist < closestDist:
                    closestDist = dist
                    whichFidClosest = whichFid

        if False:
            # TODO: debug, delete
            whichFidClosest = list(sampledFiducialCoords.keys())[-1]

        if closestDist > 50:
            # don't show any fiducial distance feedback if not close to any fiducials
            whichFidClosest = None

        if whichFidClosest is None:
            # hide fiducial distance readouts
            self._distToPlannedFidReadout.value = np.nan
            self._distToSampledFidReadout.value = np.nan

        else:
            coord = plannedFiducialCoords[whichFidClosest]
            if coord is None:
                self._distToPlannedFidReadout.value = np.nan
            else:
                self._distToPlannedFidReadout.value = np.linalg.norm(coord - pointerCoord_MRISpace)
                self._distToPlannedFidReadout.label = f'Dist to planned {whichFidClosest}'

            coord = sampledFiducialCoords.get(whichFidClosest, None)
            if coord is None:
                self._distToSampledFidReadout.value = np.nan
            else:
                # must do extra coordinate conversion from head tracker space to MRI space
                coord = applyTransform(subjectTrackerToMRITransf, coord, doCheck=False)

                self._distToSampledFidReadout.value = np.linalg.norm(coord - pointerCoord_MRISpace)
                self._distToSampledFidReadout.label = f'Dist to sampled {whichFidClosest}'


class _HeadPointRefinementCancelled(Exception):
    pass


def _distsToSurf(surf: pv.PolyData, pts: np.ndarray) -> np.ndarray:
    _, closestPts = find_closest_cell(surf, point=pts, return_closest_point=True)
    closestPts = np.atleast_2d(closestPts)
    return np.linalg.norm(pts - closestPts, axis=1)


def _fiducialErrors(fiducials: tp.Iterable[Fiducial], trackerToMRITransf: np.ndarray) -> dict[str, float]:
    """
    Distance between each planned fiducial and corresponding sampled fiducial, after transforming the sampled fiducial
    into MRI space with the given transform.
    """
    errors = dict()
    for fid in fiducials:
        if fid.plannedCoord is None or fid.sampledCoord is None:
            continue
        sampledCoord_MRISpace = applyTransform(trackerToMRITransf, fid.sampledCoord, doCheck=False)
        errors[fid.key] = float(np.linalg.norm(sampledCoord_MRISpace - fid.plannedCoord))
    return errors


@attrs.define(kw_only=True)
class HeadPointRefinementSummary:
    """
    Summary of results of refining subject registration with sampled head points.

    All distances are in mm, in MRI space.
    """
    numHeadPts: int
    alignmentWeights: np.ndarray | None
    duration: float
    """Duration of the ICP computation, in seconds"""
    numIterations: int | None
    converged: bool | None
    origTrackerToMRITransf: np.ndarray
    newTrackerToMRITransf: np.ndarray
    rotationAngle: float
    """Magnitude of rotation component of registration change, in degrees"""
    headPtDisplacements: np.ndarray
    """Distance each head point moved (in MRI space) due to the registration change"""
    distsToSkinBefore: np.ndarray | None
    distsToSkinAfter: np.ndarray | None
    fidErrorsBefore: dict[str, float]
    """Distances between planned and registered sampled fiducials before refinement"""
    fidErrorsAfter: dict[str, float]

    @classmethod
    def compute(cls, *,
                headPts_trackerSpace: np.ndarray,
                origTrackerToMRITransf: np.ndarray,
                newTrackerToMRITransf: np.ndarray,
                skinSurf: pv.PolyData | None,
                fiducials: tp.Iterable[Fiducial],
                alignmentWeights: np.ndarray | None,
                duration: float,
                latestProgress: ICPProgress | None) -> HeadPointRefinementSummary:

        headPtsBefore = applyTransform(origTrackerToMRITransf, headPts_trackerSpace, doCheck=False)
        headPtsAfter = applyTransform(newTrackerToMRITransf, headPts_trackerSpace, doCheck=False)

        extraTransf = concatenateTransforms([invertTransform(origTrackerToMRITransf), newTrackerToMRITransf])
        R = extraTransf[:3, :3]
        rotationAngle = float(np.rad2deg(np.arccos(np.clip((np.trace(R) - 1) / 2, -1., 1.))))

        if skinSurf is not None:
            distsToSkinBefore = _distsToSurf(skinSurf, headPtsBefore)
            distsToSkinAfter = _distsToSurf(skinSurf, headPtsAfter)
        else:
            distsToSkinBefore = None
            distsToSkinAfter = None

        fiducials = list(fiducials)

        return cls(
            numHeadPts=headPts_trackerSpace.shape[0],
            alignmentWeights=alignmentWeights,
            duration=duration,
            numIterations=latestProgress.iteration if latestProgress is not None else None,
            converged=latestProgress.converged if latestProgress is not None else None,
            origTrackerToMRITransf=origTrackerToMRITransf,
            newTrackerToMRITransf=newTrackerToMRITransf,
            rotationAngle=rotationAngle,
            headPtDisplacements=np.linalg.norm(headPtsAfter - headPtsBefore, axis=1),
            distsToSkinBefore=distsToSkinBefore,
            distsToSkinAfter=distsToSkinAfter,
            fidErrorsBefore=_fiducialErrors(fiducials, origTrackerToMRITransf),
            fidErrorsAfter=_fiducialErrors(fiducials, newTrackerToMRITransf),
        )

    def toHTML(self) -> str:
        def mm(val: float | np.floating) -> str:
            return f'{val:.1f} mm'

        def row(label: str, before: str, after: str, bold: bool = False) -> str:
            cells = [label, before, '&rarr;', after]
            if bold:
                cells = [f'<b>{cell}</b>' for cell in cells]
            return '<tr>' + ''.join(f'<td style="padding: 0 6px;">{cell}</td>' for cell in cells) + '</tr>'

        iterStr = ''
        if self.numIterations is not None:
            iterStr = f'{self.numIterations} iteration{"s" if self.numIterations != 1 else ""}'
            if self.converged is False:
                iterStr += ', did not converge'
            iterStr = f', {iterStr}'

        html = (f'<p>Refined registration using <b>{self.numHeadPts}</b> head points '
                f'({self.duration:.1f} s{iterStr}).</p>')

        if self.alignmentWeights is not None:
            weightsStr = ', '.join(f'{weight:g}' for weight in np.asarray(self.alignmentWeights).ravel())
            html += f'<p>Refinement weights: [{weightsStr}]</p>'

        html += (f'<p>Registration change moved head points by <b>{mm(self.headPtDisplacements.mean())}</b> '
                 f'on average (max {mm(self.headPtDisplacements.max())}), '
                 f'with {self.rotationAngle:.1f}&deg; rotation.</p>')

        rows = []
        if self.distsToSkinBefore is not None and self.distsToSkinAfter is not None:
            rows.append('<tr><td colspan="4"><i>Head point distance to skin</i></td></tr>')
            rows.append(row('Mean', mm(self.distsToSkinBefore.mean()), mm(self.distsToSkinAfter.mean()), bold=True))
            rows.append(row('Median', mm(np.median(self.distsToSkinBefore)), mm(np.median(self.distsToSkinAfter))))
            rows.append(row('Max', mm(self.distsToSkinBefore.max()), mm(self.distsToSkinAfter.max())))

        commonFidKeys = [key for key in self.fidErrorsBefore if key in self.fidErrorsAfter]
        if len(commonFidKeys) > 0:
            rows.append('<tr><td colspan="4"><i>Fiducial error (planned vs. sampled)</i></td></tr>')
            for key in commonFidKeys:
                rows.append(row(key, mm(self.fidErrorsBefore[key]), mm(self.fidErrorsAfter[key])))
            if len(commonFidKeys) > 1:
                rows.append(row('Mean',
                                mm(np.mean([self.fidErrorsBefore[key] for key in commonFidKeys])),
                                mm(np.mean([self.fidErrorsAfter[key] for key in commonFidKeys])),
                                bold=True))

        if len(rows) > 0:
            html += '<table>' + ''.join(rows) + '</table>'

        return html


@attrs.define
class SubjectRegistrationPanel(MainViewPanel):
    """
    SubjectRegistrationPanel

    Note: need to carefully manage sequencing / interaction between fiducials and head points.
    Example scenario:
    1. Plan fiducials
    2. Sample planned fiducials
    3. Align fiducials
    4. Sample head points
    5. Refine alignment with head points
    6. Convert sampled fiducials to planned
    7. Create another fiducial from pointer position (e.g. head ref)
    Some time later, tracker moves and we must reregister:
    8. Re-sample (sampled-converted-to-planned) fiducials and head ref
    9. Align fiducials
    10. Don't resample head points, but expect them to update their alignment
    This last point is what requires careful attention in sequencing.
    Head points are defined in tracker space. If the tracker moves, the old points
    are no longer valid (but we may want to update them for the new alignment for display purposes).

    Another example scenario, not using sample->planned fiducial conversion:
    1. Plan fiducials
    2. Sample planned fiducials
    3. Align fiducials
    4. Sample head points
    5. Refine alignment with head points
    Some time later, tracker moves and we must reregister:
    8. Re-sample planned fiducials
    9. Align fiducials
    10. Don't resample head points, but expect them to update their alignment(?)

    But also must allow this scenario:
    1. Plan fiducials
    2. Sample planned fiducials
    3. Align fiducials
    4. Sample head points
    5. Refine alignment with head points
    6. Align to fiducials again to "undo" head point refinement
    7. Change a refinement setting (e.g. weight) and refine again, without needing to resample head points

    Less common scenario that would also be nice to support:
    1. Plan fiducials
    2. Sample planned fiducials
    3. Align fiducials
    4. Sample head points
    5. Refine alignment with head points
    6. Edit a *planned* fiducial to make it align better with reality.
    7. Align fiducials.
    8. Refine alignment with head points, without needing to resample.

    So, if re-aligning to fiducials but *sampled* fiducials haven't actually changed, we should assume that tracker position hasn't changed, and so head points don't need to be adjusted.

    But if fiducials have changed, and then we re-align to those fiducials, then we should assume
        that the tracker position did change. If we do nothing, head points will then be
        incorrect/nonnsensical. We must either convert head points into the new tracker space,
        or delete them.

    To convert head points into new tracker space, can we assume that previous tracker to MRI
    transform was "correct", and go through that?

    Current approach: when aligning to fiducials, if new fiducial samples were acquired since the last
    registration (see `SubjectRegistration.timeOfFirstNewFiducialSampleSinceLastRegistration`), the head points
    sampled before those new fiducial samples are candidates for conversion into the new tracker space.
    However, resampling fiducials does not necessarily mean the tracker moved (e.g. a fiducial may just have been
    resampled more accurately). So if the candidate head points were sampled recently (within
    `_headPtRecentThreshold`), the user is asked whether the tracker moved. Otherwise, it is assumed that the
    tracker moved and the head points are converted.
    """
    _headPtRecentThreshold: tp.ClassVar[timedelta] = timedelta(minutes=20)

    _key: str = 'Register'
    _icon: QtGui.QIcon = attrs.field(init=False, factory=lambda: getIcon('mdi6.head-snowflake'))
    _surfKey: str = 'skinDisplaySurf'

    _skinColor: tp.ClassVar[str] = '#d9a5b2'
    # density colormap starts at normal skin color so that overlay doesn't dominate the view, ramps to a
    #  user-selectable color, then ends in a darker shade of that color
    _headPtsDensityDefaultColor: tp.ClassVar[str] = '#e66180'
    _headPtsDensityDarkShadeFactor: tp.ClassVar[float] = 0.35  # high end of colormap is selected color scaled by this
    _headPtsDensityScalarBarTitle: tp.ClassVar[str] = 'Head pt density'

    _trackingStatusWdgt: TrackingStatusWidget = attrs.field(init=False)
    _fidTblWdgt: RegistrationFiducialsTableWidget = attrs.field(init=False)
    _headPtsTblWdgt: HeadPointsTableWidget = attrs.field(init=False)
    _sampleFiducialBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _sampleFiducialMultipleBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _clearFiducialBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _newFidFromPointerBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _newFidFromSampleBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _alignToFiducialsBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _sampleHeadPtsBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _clearHeadPtsBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _showHeadPtDistToSkinCheckbox: QtWidgets.QCheckBox = attrs.field(init=False)
    _showHeadPtsDensityCheckbox: QtWidgets.QCheckBox = attrs.field(init=False)
    _headPtsDensitySigmaField: QtWidgets.QDoubleSpinBox = attrs.field(init=False)
    _headPtsDensityColorMaxLowerField: QtWidgets.QDoubleSpinBox = attrs.field(init=False)
    _headPtsDensityColorMaxUpperField: QtWidgets.QDoubleSpinBox = attrs.field(init=False)
    _headPtsDensityColor: str = attrs.field(init=False, default='#e66180')  # see _headPtsDensityDefaultColor
    _headPtsDensityColorBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _headPtsDensityColorResetBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _headPtsDensityStrengthField: QtWidgets.QSpinBox = attrs.field(init=False)
    _headPtsDensityColorStartField: QtWidgets.QSpinBox = attrs.field(init=False)
    _headPtsDensityAutoTimeoutField: QtWidgets.QDoubleSpinBox = attrs.field(init=False)
    _headPtsVizSection: QCollapsibleSection = attrs.field(init=False)
    _headPtsDensityAutoTimer: QtCore.QTimer = attrs.field(init=False)
    _headPtsBoxHoverWatcher: _HoverWatcher = attrs.field(init=False)
    _headPtsBoxIsHovered: bool = attrs.field(init=False, default=False)
    _headPtsBoxLastHoverTime: float | None = attrs.field(init=False, default=None)  # from time.monotonic()
    _headPtsDensityIsShown: bool | None = attrs.field(init=False, default=None)  # last applied visibility, None if unknown
    _headPtsDensityMesh: pv.PolyData | None = attrs.field(init=False, default=None)  # may be a RemotePolyDataProxy
    _refineWeightsField: QLineEditWithValidationFeedback = attrs.field(init=False)
    _refineWithHeadpointsBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _isRefiningWithHeadPoints: bool = attrs.field(init=False, default=False)
    _refinementTask: asyncio.Task | None = attrs.field(init=False, default=None)
    """Most recent head point refinement task. Tests can await this to wait for refinement to finish."""
    _refinementProgressDialog: QtWidgets.QProgressDialog | None = attrs.field(init=False, default=None)
    _nonBlockingDialogs: list[QtWidgets.QMessageBox] = attrs.field(init=False, factory=list)
    """References to open non-blocking dialogs, to prevent them from being garbage collected"""
    _plotter: DefaultBackgroundPlotter = attrs.field(init=False)
    _followSampleCamera: FollowSampleCamera = attrs.field(init=False)
    _actors: tp.Dict[str, tp.Optional[Actor]] = attrs.field(init=False, factory=dict)
    _pointerDistanceReadouts: _PointerDistanceReadouts = attrs.field(init=False)

    _positionsClient: tp.Optional[ToolPositionsClient] = attrs.field(init=False, default=None)

    finishedAsyncInitializationEvent: asyncio.Event = attrs.field(init=False, factory=asyncio.Event)

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

    def canBeEnabled(self) -> tuple[bool, str | None]:
        if self.session is None:
            return False, 'No session set'
        if not self.session.MRI.isSet:
            return False, 'No MRI set'
        if not self.session.headModel.skinSurfIsSet:
            return False, 'No skin surface set'
        if self.session.tools.subjectTracker is None:
            return False, 'No active subject tracker configured'
        if self.session.tools.pointer is None:
            return False, 'No active pointer tool configured'
        if not self.session.subjectRegistration.hasMinimumPlannedFiducials:
            return False, 'Missing planned fiducials'
        return True, None

    def _finishInitialization(self):
        super()._finishInitialization()

        self._positionsClient = ToolPositionsClient()
        self._positionsClient.sigLatestPositionsChanged.connect(lambda: self._redraw(which=['pointerPosition', 'sampleBtns']))

        self._wdgt.setLayout(QtWidgets.QHBoxLayout())
        self._wdgt.layout().setContentsMargins(0, 0, 0, 0)

        sidebar = QtWidgets.QWidget()
        sidebar.setLayout(QtWidgets.QVBoxLayout())
        sidebar.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding)
        self._wdgt.layout().addWidget(sidebar)

        self._trackingStatusWdgt = TrackingStatusWidget(session=self.session,
                                                        hideToolTypes=[CoilTool, CalibrationPlate])
        sidebar.layout().addWidget(self._trackingStatusWdgt.wdgt)

        fiducialsBox = QtWidgets.QGroupBox('Fiducials')
        fiducialsBox.setLayout(QtWidgets.QVBoxLayout())
        sidebar.layout().addWidget(fiducialsBox)

        btnContainer = QtWidgets.QWidget()
        btnContainer.setLayout(QtWidgets.QGridLayout())
        btnContainer.layout().setContentsMargins(0, 0, 0, 0)
        fiducialsBox.layout().addWidget(btnContainer)

        btn = QtWidgets.QPushButton('Sample fiducial (single)')
        btn.clicked.connect(self._onSampleFidBtnClicked)
        self._sampleFiducialBtn = btn
        btnContainer.layout().addWidget(btn, 0, 0, )

        btn = QtWidgets.QPushButton('Sample fiducial (multiple)')
        btn.clicked.connect(self._onSampleFidMultipleBtnClicked)
        self._sampleFiducialMultipleBtn = btn
        btnContainer.layout().addWidget(btn, 1, 0, )

        btn = QtWidgets.QPushButton('Clear fiducial')
        btn.clicked.connect(self._onClearFidBtnClicked)
        btnContainer.layout().addWidget(btn, 0, 1)
        # TODO: change this to "clear fiducials" when multiple selected
        self._clearFiducialBtn = btn

        btn = QtWidgets.QPushButton('New planned fiducial from pointer')
        btn.clicked.connect(self._onNewFidFromPointerClicked)
        btnContainer.layout().addWidget(btn, 2, 0, 1, 2)
        btn.setEnabled(False)
        self._newFidFromPointerBtn = btn

        btn = QtWidgets.QPushButton('New planned fiducial from sample')
        btn.clicked.connect(self._onNewFidFromSampleClicked)
        btnContainer.layout().addWidget(btn, 3, 0, 1, 2)
        self._newFidFromSampleBtn = btn

        # TODO: add prev/next fiducial buttons for mapping to foot pedal actions
        # (i.e. without requiring click in fidTbl to select different fiducial)

        self._fidTblWdgt = RegistrationFiducialsTableWidget()
        self._fidTblWdgt.sigSelectionChanged.connect(self._onSelectedFiducialsChanged)
        self._fidTblWdgt.wdgt.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        fiducialsBox.layout().addWidget(self._fidTblWdgt.wdgt)

        # TODO: separate fiducials and samples into an adjustable splitter

        btnContainer = QtWidgets.QWidget()
        btnContainer.setLayout(QtWidgets.QGridLayout())
        btnContainer.layout().setContentsMargins(0, 0, 0, 0)
        fiducialsBox.layout().addWidget(btnContainer)

        btn = QtWidgets.QPushButton('Align to sampled fiducials')
        btn.clicked.connect(self._onAlignToFidBtnClicked)
        self._alignToFiducialsBtn = btn
        btnContainer.layout().addWidget(btn, 0, 0, 1, 2)

        headPtsBox = QtWidgets.QGroupBox('Head shape points')
        headPtsBox.setLayout(QtWidgets.QVBoxLayout())
        sidebar.layout().addWidget(headPtsBox)

        btnContainer = QtWidgets.QWidget()
        btnContainer.setLayout(QtWidgets.QGridLayout())
        btnContainer.layout().setContentsMargins(0, 0, 0, 0)
        headPtsBox.layout().addWidget(btnContainer)

        btn = QtWidgets.QPushButton('Sample head point')
        btn.clicked.connect(self._onSampleHeadPtsBtnClicked)
        self._sampleHeadPtsBtn = btn
        btnContainer.layout().addWidget(btn, 0, 0)

        btn = QtWidgets.QPushButton('Delete selected point')
        btn.clicked.connect(self._onClearHeadPtsBtnClicked)
        btnContainer.layout().addWidget(btn, 0, 1)
        btn.setEnabled(False)
        self._clearHeadPtsBtn = btn

        self._headPtsTblWdgt = HeadPointsTableWidget(doAdjustSizeToContents=False)
        self._headPtsTblWdgt.sigSelectionChanged.connect(self._onSelectedHeadPointsChanged)
        self._headPtsTblWdgt.wdgt.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Expanding)

        headPtsBox.layout().addWidget(self._headPtsTblWdgt.wdgt)

        container = QtWidgets.QWidget()
        container.setLayout(QtWidgets.QFormLayout())
        container.layout().setContentsMargins(0, 0, 0, 0)
        headPtsBox.layout().addWidget(container)

        # visualization options, in a collapsible section (collapsed by default)
        self._headPtsVizSection = QCollapsibleSection('Visualization options', doStartCollapsed=True)
        vizLayout = QtWidgets.QFormLayout()
        self._headPtsVizSection.innerWdgt.setLayout(vizLayout)
        headPtsBox.layout().insertWidget(headPtsBox.layout().indexOf(container), self._headPtsVizSection.outerWdgt)

        self._showHeadPtDistToSkinCheckbox = QtWidgets.QCheckBox()
        self._showHeadPtDistToSkinCheckbox.setChecked(True)
        self._showHeadPtDistToSkinCheckbox.setToolTip(
            'Show lines from each sampled head point to the closest point on the skin surface')
        self._showHeadPtDistToSkinCheckbox.stateChanged.connect(
            lambda *_: self._redraw(which='headPtsDistToSkin'))
        vizLayout.addRow('Show dist to skin', self._showHeadPtDistToSkinCheckbox)

        # note: plotter is not created until later, so create camera follower before adding its checkbox here
        self._plotter = DefaultBackgroundPlotter()
        self._followSampleCamera = FollowSampleCamera(
            plotter=self._plotter,
            settingKey='doRotateViewToLatestHeadPt',
            checkboxToolTip='After sampling a head point, rotate the 3D view around the head to view the head '
                            'from the side of the newly sampled point')
        vizLayout.addRow('Rotate view to latest pt', self._followSampleCamera.checkbox)

        self._showHeadPtsDensityCheckbox = QtWidgets.QCheckBox()
        self._showHeadPtsDensityCheckbox.setTristate(True)
        self._showHeadPtsDensityCheckbox.setCheckState(QtCore.Qt.CheckState.PartiallyChecked)  # auto
        self._showHeadPtsDensityCheckbox.setToolTip(inspect.cleandoc(
            """
            Color the skin surface by Gaussian-smoothed head point density, to help identify where more head
            points are needed (low density) or where a region has been disproportionately sampled (high density).
            Clusters of points have disproportionate influence on head point-based registration refinement.

            Density at each skin location is the sum over head points of exp(-d^2 / (2 sigma^2)), so is
            approximately the number of head points within ~sigma.

            Unchecked: never show. Checked: always show.
            Partially checked (auto): show only when the head shape points section was recently moused over,
            a head point was recently sampled, or the head points table is focused with a row selected.
            """))
        self._showHeadPtsDensityCheckbox.stateChanged.connect(lambda *_: self._onShowHeadPtsDensityChanged())
        vizLayout.addRow('Show pt density', self._showHeadPtsDensityCheckbox)

        self._headPtsDensitySigmaField = QtWidgets.QDoubleSpinBox()
        preventAnnoyingScrollBehaviour(self._headPtsDensitySigmaField)
        self._headPtsDensitySigmaField.setRange(1., 100.)
        self._headPtsDensitySigmaField.setSingleStep(1.)
        self._headPtsDensitySigmaField.setDecimals(1)
        self._headPtsDensitySigmaField.setSuffix(' mm')
        self._headPtsDensitySigmaField.setValue(20.)
        self._headPtsDensitySigmaField.setKeyboardTracking(False)
        self._headPtsDensitySigmaField.setToolTip(
            'Standard deviation of Gaussian kernel used to smooth head point density')
        self._headPtsDensitySigmaField.valueChanged.connect(lambda *_: self._redraw(which='headPtsDensity'))
        vizLayout.addRow('Density sigma', self._headPtsDensitySigmaField)

        densityColorContainer = QtWidgets.QWidget()
        densityColorLayout = QtWidgets.QHBoxLayout()
        densityColorLayout.setContentsMargins(0, 0, 0, 0)
        densityColorContainer.setLayout(densityColorLayout)
        self._headPtsDensityColorBtn = QtWidgets.QPushButton()
        self._headPtsDensityColorBtn.setFixedWidth(48)
        self._headPtsDensityColorBtn.setToolTip(
            'Density overlay color. Colorscale ramps from normal skin color to this color, '
            'then to a darker shade of this color at the highest densities.')
        self._headPtsDensityColorBtn.clicked.connect(lambda *_: self._onHeadPtsDensityColorBtnClicked())
        densityColorLayout.addWidget(self._headPtsDensityColorBtn)
        self._headPtsDensityColorResetBtn = QtWidgets.QPushButton('Default')
        self._headPtsDensityColorResetBtn.setToolTip('Reset to default density overlay color')
        self._headPtsDensityColorResetBtn.clicked.connect(
            lambda *_: self._setHeadPtsDensityColor(self._headPtsDensityDefaultColor))
        densityColorLayout.addWidget(self._headPtsDensityColorResetBtn)
        densityColorLayout.addStretch()
        vizLayout.addRow('Density color', densityColorContainer)
        self._updateHeadPtsDensityColorBtn()

        self._headPtsDensityStrengthField = QtWidgets.QSpinBox()
        preventAnnoyingScrollBehaviour(self._headPtsDensityStrengthField)
        self._headPtsDensityStrengthField.setRange(0, 100)
        self._headPtsDensityStrengthField.setSingleStep(10)
        self._headPtsDensityStrengthField.setSuffix(' %')
        self._headPtsDensityStrengthField.setValue(80)
        self._headPtsDensityStrengthField.setKeyboardTracking(False)
        self._headPtsDensityStrengthField.setToolTip(
            'Strength of density overlay colors. Lower values blend density colors toward normal skin color, '
            'to make head points and fiducials easier to see.')
        self._headPtsDensityStrengthField.valueChanged.connect(lambda *_: self._onHeadPtsDensityCmapChanged())
        vizLayout.addRow('Density overlay strength', self._headPtsDensityStrengthField)

        self._headPtsDensityColorStartField = QtWidgets.QSpinBox()
        preventAnnoyingScrollBehaviour(self._headPtsDensityColorStartField)
        self._headPtsDensityColorStartField.setRange(0, 95)
        self._headPtsDensityColorStartField.setSingleStep(5)
        self._headPtsDensityColorStartField.setSuffix(' %')
        self._headPtsDensityColorStartField.setValue(25)
        self._headPtsDensityColorStartField.setKeyboardTracking(False)
        self._headPtsDensityColorStartField.setToolTip(
            'Fraction of the density colorscale range below which the skin is shown in normal skin color, with '
            'overlay colors spread over the remaining range. Higher values focus the overlay on denser regions.')
        self._headPtsDensityColorStartField.valueChanged.connect(lambda *_: self._onHeadPtsDensityCmapChanged())
        vizLayout.addRow('Density color start', self._headPtsDensityColorStartField)

        colorMaxTooltip = inspect.cleandoc(
            """
            Range within which the upper limit of the density colorscale is constrained. If the maximum density
            falls within this range, the upper limit is autoset to the maximum density. Otherwise, it is clamped
            to this range.
            """)
        self._headPtsDensityColorMaxLowerField = QtWidgets.QDoubleSpinBox()
        self._headPtsDensityColorMaxUpperField = QtWidgets.QDoubleSpinBox()
        for field, val in ((self._headPtsDensityColorMaxLowerField, 1.),
                           (self._headPtsDensityColorMaxUpperField, 20.)):
            preventAnnoyingScrollBehaviour(field)
            field.setRange(0.1, 1000.)
            field.setSingleStep(0.5)
            field.setDecimals(1)
            field.setValue(val)
            field.setKeyboardTracking(False)
            field.setToolTip(colorMaxTooltip)
            field.valueChanged.connect(lambda *_: self._onHeadPtsDensityColorMaxRangeChanged())
        self._onHeadPtsDensityColorMaxRangeChanged(doRedraw=False)  # set initial constraints between fields
        colorMaxContainer = QtWidgets.QWidget()
        colorMaxContainer.setLayout(QtWidgets.QHBoxLayout())
        colorMaxContainer.layout().setContentsMargins(0, 0, 0, 0)
        colorMaxContainer.layout().addWidget(self._headPtsDensityColorMaxLowerField)
        colorMaxContainer.layout().addWidget(QtWidgets.QLabel('to'))
        colorMaxContainer.layout().addWidget(self._headPtsDensityColorMaxUpperField)
        colorMaxContainer.setToolTip(colorMaxTooltip)
        vizLayout.addRow('Density color max range', colorMaxContainer)

        self._headPtsDensityAutoTimeoutField = QtWidgets.QDoubleSpinBox()
        preventAnnoyingScrollBehaviour(self._headPtsDensityAutoTimeoutField)
        self._headPtsDensityAutoTimeoutField.setRange(1., 3600.)
        self._headPtsDensityAutoTimeoutField.setSingleStep(5.)
        self._headPtsDensityAutoTimeoutField.setDecimals(0)
        self._headPtsDensityAutoTimeoutField.setSuffix(' s')
        self._headPtsDensityAutoTimeoutField.setValue(30.)
        self._headPtsDensityAutoTimeoutField.setKeyboardTracking(False)
        self._headPtsDensityAutoTimeoutField.setToolTip(
            'In auto mode, how long to keep showing density after the head shape points section was last '
            'moused over or a head point was last sampled')
        self._headPtsDensityAutoTimeoutField.valueChanged.connect(
            lambda *_: self._redraw(which='headPtsDensityVisibility'))
        vizLayout.addRow('Density auto timeout', self._headPtsDensityAutoTimeoutField)

        self._onShowHeadPtsDensityChanged(doRedraw=False)  # set initial enabled state of density fields

        # triggers for auto density visibility
        self._headPtsDensityAutoTimer = QtCore.QTimer()
        self._headPtsDensityAutoTimer.setSingleShot(True)
        self._headPtsDensityAutoTimer.timeout.connect(lambda: self._redraw(which='headPtsDensityVisibility'))
        self._headPtsBoxHoverWatcher = _HoverWatcher(callback=self._onHeadPtsBoxHoverChanged, parent=headPtsBox)
        headPtsBox.installEventFilter(self._headPtsBoxHoverWatcher)
        QtWidgets.QApplication.instance().focusChanged.connect(self._onAppFocusChanged)

        self._refineWeightsField = QLineEditWithValidationFeedback()
        container.layout().addRow('Refine weights', self._refineWeightsField)
        self._refineWeightsField.setToolTip(
            inspect.cleandoc(
                """
                Optional weights used for headpoint-based registration refinement, in format expected by 
                simpleicp's `rbp_observation_weights` argument (i.e. rot_x, rot_y, rot_z, t_x, t_y, t_z). 
                Can alternatively specify as a single scalar to apply the same weight to all terms, or as 
                two scalars to apply the first weight to all rotation term, the second weights to all
                translation terms.
                
                Note that values will be inverted (weightArg = 1 / weight) so that higher input values 
                correspond to greater weighting of head points, rather than greater weighting of fiducials.
                
                Note that these weights are different in definition and usage than `Fiducial.alignmentWeight`.
                """
            )
        )
        self._refineWeightsField.setPlaceholderText('Optional')
        self._refineWeightsField.editingFinished.connect(self._onHeadPointsWeightsFieldChanged)

        class RefineWeightsValidator(QtGui.QValidator):
            def __init__(self):
                super().__init__()
                self._invalidRegex = re.compile(r'(\[\[)|([a-zA-Z]+)|(\d+ +[\d.]+)|(]])|(,,)|(\.\.)|(] +\[)')

            def validate(self, inputStr: str, pos: int) -> QtGui.QValidator.State:
                if len(inputStr) == 0:
                    return self.State.Acceptable, inputStr, pos
                try:
                    listOrScalarVal = json.loads(inputStr)
                    if not isinstance(listOrScalarVal, (list, float, int)):
                        raise ValueError('Expected list or scalar')
                    arrayVal = np.asarray(listOrScalarVal, dtype=np.float64)  # raises value error if problem
                except ValueError as e:
                    if self._invalidRegex.search(inputStr):
                        return self.State.Invalid, inputStr, pos
                    else:
                        return self.State.Intermediate, inputStr, pos
                else:
                    return self.State.Acceptable, inputStr, pos

        self._refineWeightsField.setValidator(RefineWeightsValidator())

        btnContainer = QtWidgets.QWidget()
        btnContainer.setLayout(QtWidgets.QGridLayout())
        btnContainer.layout().setContentsMargins(0, 0, 0, 0)
        headPtsBox.layout().addWidget(btnContainer)

        btn = QtWidgets.QPushButton('Refine with sampled head points')
        btn.clicked.connect(self._onAlignToHeadPtsBtnClicked)
        btn.setEnabled(False)
        self._refineWithHeadpointsBtn = btn
        btnContainer.layout().addWidget(btn, 0, 0, 1, 2)

        self._pointerDistanceReadouts = _PointerDistanceReadouts(
            session=self.session,
            positionsClient=self._positionsClient,
        )
        sidebar.layout().addWidget(self._pointerDistanceReadouts.wdgt)

        self._wdgt.layout().addWidget(self._plotter)  # (plotter was created above)

        asyncio.create_task(asyncTryAndRaiseDialogOnError(
            self._finishInitialization_async), 
            name='SubjectRegistrationPanel async initialization')

    async def _finishInitialization_async(self):
        if isinstance(self._plotter, RemotePlotterProxy):
            await self._plotter.isReadyEvent.wait()

        self._plotter.enable_depth_peeling(4)

        if self.session is not None:
            self._onPanelInitializedAndSessionSet()

        self.finishedAsyncInitializationEvent.set()

    def _onSessionSet(self):
        super()._onSessionSet()
        # TODO: connect relevant session changed signals to _redraw calls

        if self._hasInitialized:
            self._onPanelInitializedAndSessionSet()

    def _onPanelInitializedAndSessionSet(self):
        self.session.headModel.sigDataChanged.connect(self._onHeadModelDataChanged)
        self.session.subjectRegistration.fiducials.sigItemsChanged.connect(self._onFiducialsChanged)
        self.session.subjectRegistration.sampledHeadPoints.sigHeadpointsChanged.connect(self._onHeadpointsChanged)
        self.session.subjectRegistration.sampledHeadPoints.sigAttribsChanged.connect(self._onHeadPointAttribsChanged)
        self.session.subjectRegistration.sigTrackerToMRITransfChanged.connect(lambda: self._redraw(which=[
            'initSampledFids', 'initHeadPts', 'initSubjectTracker', 'initPointer', 'pointerPosition', 'sampleBtns']))
        self.session.tools.sigItemsChanged.connect(self._onToolsChanged)
        self._updateHeadPointsWeightsField()

        self._trackingStatusWdgt.session = self.session

        self._fidTblWdgt.session = self.session
        self._fidTblWdgt.currentRow = 0
        self._headPtsTblWdgt.session = self.session

        self._pointerDistanceReadouts.session = self.session

        self._followSampleCamera.session = self.session

        self._redraw(which='all')

    _toolMeshAttribs: tp.ClassVar[frozenset[str]] = frozenset({
        'toolStlFilepath', 'trackerStlFilepath', 'filepathsRelToKey', 'sessionPath',
        'toolColor', 'trackerColor'})
    _toolPositionAttribs: tp.ClassVar[frozenset[str]] = frozenset({
        'toolToTrackerTransf', 'toolStlToToolTransf', 'trackerStlToTrackerTransf', 'trackerKey'})

    def _onToolsChanged(self, toolKeys: list[str], attribs: tp.Optional[list[str]] = None):
        if attribs is None or 'isActive' in attribs:
            # tools added/removed/replaced or active roles changed; can't rely on matching keys
            # against current subjectTracker/pointer (e.g. old tracker may no longer be active)
            self._redraw(which=['initSubjectTracker', 'initPointer', 'sampleBtns'])
            return

        doReinitMesh = not self._toolMeshAttribs.isdisjoint(attribs)
        doUpdatePosition = not self._toolPositionAttribs.isdisjoint(attribs)
        if not (doReinitMesh or doUpdatePosition):
            return

        subjectTracker = self.session.tools.subjectTracker
        if subjectTracker is not None and subjectTracker.key in toolKeys:
            self._redraw(which='initSubjectTracker' if doReinitMesh else 'subjectTrackerPosition')

        pointer = self.session.tools.pointer
        if pointer is not None and pointer.key in toolKeys:
            self._redraw(which='initPointer' if doReinitMesh else 'pointerPosition')

    def _onFiducialsChanged(self, fidKeys: list[str], attribs: tp.Optional[list[str]] = None):
        # TODO: pass fidKeys to redraw below to only redraw changed fiducials
        if attribs is None or 'plannedCoord' in attribs:
            self._redraw(which='initPlannedFids')
        if attribs is None or 'sampledCoord' in attribs or 'sampledCoords' in attribs:
            self._redraw(which=['initSampledFids', 'alignBtn'])
        if attribs is None or 'timeLastSampled' in attribs:
            self._redraw(which='refineWithHeadPtsBtn')

    def _onHeadModelDataChanged(self, which):
        self._headPtsDensityMesh = None  # surface may have changed, so force rebuild of density mesh
        if 'headPtsDensity' in self._actors:
            self._plotter.remove_actor('headPtsDensity')
            self._actors.pop('headPtsDensity')
        self._redraw(which=['initSurf', 'headPtsDistToSkin', 'headPtsDensity'])

    def _onShowHeadPtsDensityChanged(self, doRedraw: bool = True):
        state = self._showHeadPtsDensityCheckbox.checkState()
        isEnabled = state != QtCore.Qt.CheckState.Unchecked
        for field in (self._headPtsDensitySigmaField,
                      self._headPtsDensityColorBtn,
                      self._headPtsDensityColorResetBtn,
                      self._headPtsDensityStrengthField,
                      self._headPtsDensityColorStartField,
                      self._headPtsDensityColorMaxLowerField,
                      self._headPtsDensityColorMaxUpperField):
            field.setEnabled(isEnabled)
        self._headPtsDensityAutoTimeoutField.setEnabled(state == QtCore.Qt.CheckState.PartiallyChecked)
        if doRedraw:
            self._redraw(which='headPtsDensity')

    def _getHeadPtsDensityCmap(self) -> LinearSegmentedColormap:
        """
        Density colormap, with colors blended toward skin color according to configured overlay strength, and
        skin color held up to configured color start fraction.
        """
        color = np.asarray(to_rgb(self._headPtsDensityColor))
        return makeCoverageColormap(
            colors=(self._skinColor, tuple(color), tuple(color * self._headPtsDensityDarkShadeFactor)),
            baseColor=self._skinColor,
            strength=self._headPtsDensityStrengthField.value() / 100,
            startFraction=self._headPtsDensityColorStartField.value() / 100,
            name='headPtsDensity')

    def _updateHeadPtsDensityColorBtn(self):
        self._headPtsDensityColorBtn.setStyleSheet(
            f'QPushButton {{ background-color: {self._headPtsDensityColor}; }}')
        self._headPtsDensityColorResetBtn.setVisible(
            self._headPtsDensityColor.lower() != self._headPtsDensityDefaultColor.lower())

    def _onHeadPtsDensityColorBtnClicked(self):
        newColor = QtWidgets.QColorDialog.getColor(QtGui.QColor(self._headPtsDensityColor), self._wdgt,
                                                   'Choose head point density color')
        if newColor.isValid():
            self._setHeadPtsDensityColor(newColor.name())

    def _setHeadPtsDensityColor(self, color: str):
        if color.lower() == self._headPtsDensityColor.lower():
            return
        logger.info(f'Changing head point density color to {color}')
        self._headPtsDensityColor = color
        self._updateHeadPtsDensityColorBtn()
        self._onHeadPtsDensityCmapChanged()

    def _onHeadPtsDensityCmapChanged(self):
        # colormap can't be changed on existing actor, so remove it to force re-creation with new colormap
        if 'headPtsDensity' in self._actors:
            self._plotter.remove_actor('headPtsDensity')
            self._actors.pop('headPtsDensity')
            self._headPtsDensityIsShown = None
        self._redraw(which='headPtsDensity')

    def _onHeadPtsDensityColorMaxRangeChanged(self, doRedraw: bool = True):
        # keep lower limit <= upper limit
        self._headPtsDensityColorMaxUpperField.setMinimum(self._headPtsDensityColorMaxLowerField.value())
        self._headPtsDensityColorMaxLowerField.setMaximum(self._headPtsDensityColorMaxUpperField.value())
        if doRedraw:
            self._redraw(which='headPtsDensity')

    @property
    def _isHeadPtsDensityAuto(self) -> bool:
        return self._hasInitialized \
            and self._showHeadPtsDensityCheckbox.checkState() == QtCore.Qt.CheckState.PartiallyChecked

    @property
    def _hasSampledHeadPts(self) -> bool:
        return self.session is not None and len(self.session.subjectRegistration.sampledHeadPoints) > 0

    def _onHeadPtsBoxHoverChanged(self, isHovered: bool):
        self._headPtsBoxIsHovered = isHovered
        if self._hasSampledHeadPts:
            # only remember hovers that happened after at least one head point was sampled
            self._headPtsBoxLastHoverTime = time.monotonic()
        if self._isHeadPtsDensityAuto:
            self._redraw(which='headPtsDensityVisibility')

    def _onAppFocusChanged(self, old: QtWidgets.QWidget | None, new: QtWidgets.QWidget | None):
        if self._isHeadPtsDensityAuto:
            self._redraw(which='headPtsDensityVisibility')

    def _getHeadPtsDensityAutoState(self) -> tuple[bool, float | None]:
        """
        Whether head point density should currently be shown in auto mode, and (if shown only due to
        time-limited triggers) number of seconds until those triggers expire.
        """
        if not self._hasSampledHeadPts:
            # nothing to show, and mouseover before any points were sampled shouldn't trigger overlay
            return False, None

        tableView = self._headPtsTblWdgt.tableView
        focusWdgt = QtWidgets.QApplication.focusWidget()
        isTableActive = focusWdgt is not None \
                        and (focusWdgt is tableView or tableView.isAncestorOf(focusWdgt)) \
                        and len(self._headPtsTblWdgt.selectedCollectionItemKeys) > 0
        if self._headPtsBoxIsHovered or isTableActive:
            return True, None

        timeout = self._headPtsDensityAutoTimeoutField.value()
        remaining = []
        if self._headPtsBoxLastHoverTime is not None:
            remaining.append(self._headPtsBoxLastHoverTime + timeout - time.monotonic())
        timesSampled = [t for t in self.session.subjectRegistration.sampledHeadPoints.timesSampled
                        if t is not None]
        if len(timesSampled) > 0:
            remaining.append(timeout - (datetime.today() - max(timesSampled)).total_seconds())
        remaining = [r for r in remaining if r > 0]
        if len(remaining) > 0:
            return True, max(remaining)
        return False, None

    def _onHeadpointsChanged(self, ptIndices: list[int], attribs: tp.Optional[list[str]] = None):
        self._redraw(which='initHeadPts')  # TODO: pass which indices to redraw to not entirely redraw each time there's a change
        self._onSelectedHeadPointsChanged(self._headPtsTblWdgt.selectedCollectionItemKeys)

    def _onHeadPointAttribsChanged(self, attribKeys: list[str]):
        """
        Called when an attribute of the headpoints instance changes other than the head points themselves.

        For now, this is just the alignmentWeights, but could be something else in the future.
        """
        if 'alignmentWeights' in attribKeys:
            self._updateHeadPointsWeightsField()

    def _updateHeadPointsWeightsField(self):
        if self.session is None:
            self._refineWeightsField.setText('')
        else:
            weights = self.session.subjectRegistration.sampledHeadPoints.alignmentWeights
            if weights is None:
                self._refineWeightsField.setText('')
            else:
                newText = json.dumps(weights.tolist())
                if self._refineWeightsField.text() != newText:
                    self._refineWeightsField.setText(newText)

    def _onHeadPointsWeightsFieldChanged(self):
        try:
            weightsStr = self._refineWeightsField.text()
            if len(weightsStr)==0:
                weights = None
            else:
                weights = json.loads(weightsStr)
                weights = np.atleast_1d(np.asarray(weights)).astype(np.float64)
            self.session.subjectRegistration.sampledHeadPoints.alignmentWeights = weights
        except Exception as e:
            # revert text
            logger.warning(f'Error trying to set weights from str {weightsStr}: {exceptionToStr(e)}')
            self._updateHeadPointsWeightsField()

    def _currentFidTblFidKey(self) -> tp.Optional[str]:
        return self._fidTblWdgt.currentCollectionItemKey

    def _getPointerCoordRelToSubTracker(self) -> tp.Optional[np.ndarray]:
        # TODO: spin-wait update positionsClient.latestPositions to make sure we have the most up to date position

        pointerToCameraTransf = self._positionsClient.getLatestTransf(self.session.tools.pointer.trackerKey, None)
        subjectTrackerToCameraTransf = self._positionsClient.getLatestTransf(self.session.tools.subjectTracker.trackerKey, None)

        if pointerToCameraTransf is None or subjectTrackerToCameraTransf is None:
            logger.warning('Tried to sample, but do not have valid positions. Returning.')
            return None

        #logger.info('Sampled fiducial:\npointer: {}\ntracker: {}'.format(pointerToCameraTransf, subjectTrackerToCameraTransf))

        pointerCoord_relToSubTracker = applyTransform([self.session.tools.pointer.toolToTrackerTransf,
                                                       pointerToCameraTransf,
                                                       invertTransform(subjectTrackerToCameraTransf)
                                                       ], np.zeros((3,)), doCheck=False)

        return pointerCoord_relToSubTracker

    def _onSampleFidBtnClicked(self):
        fidKey = self._currentFidTblFidKey()

        pointerCoord_relToSubTracker = self._getPointerCoordRelToSubTracker()
        if pointerCoord_relToSubTracker is None:
            return

        logger.info(f'Sampled fiducial relative to tracker: {pointerCoord_relToSubTracker}')

        self.session.subjectRegistration.fiducials[fidKey].sampledCoord = pointerCoord_relToSubTracker

        if True:
            currentRow = self._fidTblWdgt.currentRow
            if currentRow == self._fidTblWdgt.rowCount - 1:
                # already at end of table
                # TODO: auto-advance to prompt about aligning
                pass
            else:
                # advance to next fiducial in table
                self._fidTblWdgt.currentRow += 1

    def _onSampleFidMultipleBtnClicked(self):
        fidKey = self._currentFidTblFidKey()

        pointerCoord_relToSubTracker = self._getPointerCoordRelToSubTracker()
        if pointerCoord_relToSubTracker is None:
            return

        logger.info(f'Sampled fiducial relative to tracker: {pointerCoord_relToSubTracker}')

        coords = self.session.subjectRegistration.fiducials[fidKey].sampledCoords
        if coords is None:
            coords = pointerCoord_relToSubTracker[np.newaxis, :]
        else:
            coords = np.vstack((coords, pointerCoord_relToSubTracker[np.newaxis, :]))
        self.session.subjectRegistration.fiducials[fidKey].sampledCoords = coords

        # don't auto-advance to allow additional samples of this fiducial

    def _onClearFidBtnClicked(self):
        fidKeys = self._getSelectedFiducialKeys()
        logger.info(f'Clearing sampled fiducials {fidKeys}')
        for fidKey in fidKeys:
            self.session.subjectRegistration.fiducials[fidKey].sampledCoords = None

    def _onNewFidFromPointerClicked(self):
        sampledCoord = self._getPointerCoordRelToSubTracker()
        if sampledCoord is None:
            logger.warning('Cannot create fiducial from pointer when pointer is not visible')
            return

        if self.session.subjectRegistration.trackerToMRITransf is None:
            logger.warning('Cannot create fiducial from pointer when trackerToMRITransf is unknown')
            return

        plannedCoord = applyTransform(self.session.subjectRegistration.trackerToMRITransf, sampledCoord)

        newFidKey = makeStrUnique('SampledFiducial',
                                  existingStrs=self.session.subjectRegistration.fiducials.keys(),
                                  delimiter='')

        logger.info(f'Creating new fiducial {newFidKey} from current pointer position: {sampledCoord}; {plannedCoord}')

        self.session.subjectRegistration.fiducials.addItem(
            Fiducial(
                key=newFidKey,
                plannedCoord=plannedCoord,
                sampledCoords=sampledCoord,
            )
        )

    def _onNewFidFromSampleClicked(self):

        if self.session.subjectRegistration.trackerToMRITransf is None:
            logger.warning('Cannot create fiducial from pointer when trackerToMRITransf is unknown')
            return

        selFidKeys = self._getSelectedFiducialKeys()

        for selFidKey in selFidKeys:
            sampledCoord = self.session.subjectRegistration.fiducials[selFidKey].sampledCoord
            if sampledCoord is None:
                # this fiducial doesn't have a sampled coordinate
                continue

            plannedCoord = applyTransform(self.session.subjectRegistration.trackerToMRITransf, sampledCoord)

            newFidKey = makeStrUnique(f'Sampled{selFidKey}',
                                      existingStrs=self.session.subjectRegistration.fiducials.keys(),
                                      delimiter='')

            logger.info(f'Creating new fiducial {newFidKey} from sampled fiducial {selFidKey} position')

            self.session.subjectRegistration.fiducials.addItem(
                Fiducial(
                    key=newFidKey,
                    plannedCoord=plannedCoord,
                    sampledCoords=sampledCoord,
                    timeLastSampled=self.session.subjectRegistration.fiducials[selFidKey].timeLastSampled
                )
            )

            # clear sampled positions of previously selected fiducials so that they're not automatically used for future alignments
            self.session.subjectRegistration.fiducials[selFidKey].sampledCoords = None


    def _onFidTblCurrentCellChanged(self, currentRow: int, currentCol: int, previousRow: int, previousCol: int):
        if previousRow == currentRow:
            return  # no change in row selection

        self._redraw(which=['sampleBtns'])

        fidKey = self._currentFidTblFidKey()

        if fidKey is None:
            # no selection (perhaps table was temporarily cleared)
            return

        subReg = self.session.subjectRegistration
        if fidKey in subReg.fiducials and subReg.fiducials[fidKey].plannedCoord is not None:
            lookAt = subReg.fiducials[fidKey].plannedCoord
        elif fidKey in subReg.fiducials and subReg.fiducials[fidKey].sampledCoord is not None and subReg.trackerToMRITransf is not None:
            lookAt = applyTransform(subReg.trackerToMRITransf, subReg.fiducials[fidKey].sampledCoord)
        else:
            lookAt = None
        if lookAt is not None:
            self._plotter.camera.focal_point = lookAt
            vec = lookAt - subReg.approxHeadCenter
            self._plotter.camera.position = lookAt + vec*10
            self._plotter.reset_camera()

    def _getSelectedFiducialKeys(self):
        return self._fidTblWdgt.selectedCollectionItemKeys

    def _onSelectedFiducialsChanged(self, selKeys: list[str]):
        if len(selKeys) == 0:
            self._clearFiducialBtn.setEnabled(False)
            self._clearFiducialBtn.setText('Clear fiducial')
            self._newFidFromSampleBtn.setEnabled(False)
            self._newFidFromSampleBtn.setText('New planned fiducial from sample')
        else:
            numSelFiducialsWithSamples = sum(self.session.subjectRegistration.fiducials[key].sampledCoord is not None for key in selKeys)

            if len(selKeys) == 1:
                self._clearFiducialBtn.setEnabled(True)
                self._clearFiducialBtn.setText('Clear fiducial')
            else:
                self._clearFiducialBtn.setEnabled(True)
                self._clearFiducialBtn.setText('Clear fiducials')

            if numSelFiducialsWithSamples == 0:
                self._newFidFromSampleBtn.setEnabled(False)
            elif numSelFiducialsWithSamples == 1:
                self._newFidFromSampleBtn.setEnabled(True)
                self._newFidFromSampleBtn.setText('New planned fiducial from sample')
            else:
                self._newFidFromSampleBtn.setEnabled(True)
                self._newFidFromSampleBtn.setText('New planned fiducials from samples')

    def _onFidTblCellDoubleClicked(self):
        raise NotImplementedError()  # TODO

    def _onAlignToFidBtnClicked(self):

        subReg = self.session.subjectRegistration
        assert subReg.hasMinimumSampledFiducials

        validPlannedFidKeys = {key for key, fid in subReg.fiducials.items() if fid.plannedCoord is not None}
        validSampledFidKeys = {key for key, fid in subReg.fiducials.items() if fid.sampledCoord is not None}
        commonKeys = validPlannedFidKeys & validSampledFidKeys
        assert len(commonKeys) >= 3

        plannedPts_mriSpace = np.vstack([subReg.fiducials[key].plannedCoord for key in commonKeys])
        sampledPts_subSpace = np.vstack([subReg.fiducials[key].sampledCoord for key in commonKeys])

        alignmentWeights = np.asarray([subReg.fiducials[key].alignmentWeight for key in commonKeys])

        if all(alignmentWeights == 1.):
            alignmentWeights = None

        logger.info('Estimating transform aligning sampled fiducials to planned fiducials')
        newTrackerToMRITransf = estimateAligningTransform(
            sampledPts_subSpace,
            plannedPts_mriSpace,
            weights=alignmentWeights)

        if len(subReg.sampledHeadPoints) > 0 and subReg.trackerToMRITransf is not None:
            # Head points are stored in tracker space. If the tracker moved relative to the head since the head
            # points were sampled, they need to be converted into the new tracker space (assuming the previous
            # registration was correct). A new fiducial sample since the last registration is a hint that the
            # tracker may have moved, but fiducials may also just have been resampled (e.g. to correct a poor
            # sample) without the tracker moving.
            cutoffTime = subReg.timeOfFirstNewFiducialSampleSinceLastRegistration()

            if cutoffTime is not None:
                headPtsTransf = concatenateTransforms([subReg.trackerToMRITransf, invertTransform(newTrackerToMRITransf)])

                if array_equalish(headPtsTransf, np.eye(4)):
                    logger.debug('Registration did not change meaningfully, not updating head points')
                else:
                    timesSampled = subReg.sampledHeadPoints.timesSampled
                    # only head points sampled before the new fiducial samples could be relative to an old tracker position
                    candidateIndices = [i for i, t in enumerate(timesSampled) if t is None or t < cutoffTime]

                    if len(candidateIndices) > 0:
                        knownTimes = [timesSampled[i] for i in candidateIndices if timesSampled[i] is not None]
                        newestTime = max(knownTimes) if len(knownTimes) > 0 else None
                        if newestTime is not None and datetime.today() - newestTime < self._headPtRecentThreshold:
                            response = self._askWhetherTrackerMoved(numHeadPts=len(candidateIndices),
                                                                    newestHeadPtTime=newestTime)
                            if response is None:
                                logger.info('Alignment to fiducials cancelled by user')
                                return
                            doTransformHeadPts = response
                        else:
                            logger.info(f'Head points were sampled more than {self._headPtRecentThreshold} ago '
                                        f'(or have unknown sample times), assuming tracker moved since then')
                            doTransformHeadPts = True

                        if doTransformHeadPts:
                            logger.info(f'Applying transform to align {len(candidateIndices)} previously sampled '
                                        f'head points to new tracker position: {headPtsTransf}')
                            subReg.sampledHeadPoints.transform(headPtsTransf, indices=candidateIndices)
                        else:
                            logger.info('Not transforming previously sampled head points')

        subReg.trackerToMRITransf = newTrackerToMRITransf

    def _askWhetherTrackerMoved(self, numHeadPts: int, newestHeadPtTime: datetime) -> bool | None:
        """
        Ask user whether the head tracker moved relative to the head since head points were sampled.

        Returns True if tracker moved (head points should be transformed), False if not (head points should be
        left unchanged), or None to cancel alignment.

        Note: tests may monkeypatch this to avoid blocking on a modal dialog.
        """
        minutesAgo = (datetime.today() - newestHeadPtTime).total_seconds() / 60
        result = QtWidgets.QMessageBox.question(
            self._wdgt,
            'Did head tracker move?',
            f'Fiducials were resampled after {numHeadPts} head point{"s were" if numHeadPts != 1 else " was"} '
            f'sampled (most recently {minutesAgo:.0f} min ago).\n\n'
            f'Did the head tracker move relative to the head since then?\n\n'
            f'Yes: transform head points to follow the new tracker position.\n'
            f'No: keep head points unchanged relative to the tracker.',
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if result == QtWidgets.QMessageBox.StandardButton.Yes:
            return True
        elif result == QtWidgets.QMessageBox.StandardButton.No:
            return False
        else:
            return None

    def _onSampleHeadPtsBtnClicked(self):

        pointerCoord_relToSubTracker = self._getPointerCoordRelToSubTracker()
        if pointerCoord_relToSubTracker is None:
            return

        logger.info(f'Sampled head pt relative to tracker: {pointerCoord_relToSubTracker}')

        self.session.subjectRegistration.sampledHeadPoints.append(pointerCoord_relToSubTracker)

        trackerToMRITransf = self.session.subjectRegistration.trackerToMRITransf
        if trackerToMRITransf is not None:
            self._followSampleCamera.onPointSampled(
                applyTransform(trackerToMRITransf, pointerCoord_relToSubTracker, doCheck=False))

    def _onClearHeadPtsBtnClicked(self):
        self.session.subjectRegistration.sampledHeadPoints.remove(self._headPtsTblWdgt.selectedCollectionItemKeys)

    def _onSelectedHeadPointsChanged(self, selectedIndices: list[int]):
        numSelHeadPts = len(self._headPtsTblWdgt.selectedCollectionItemKeys)
        if numSelHeadPts > 0:
            self._clearHeadPtsBtn.setEnabled(True)
            if numSelHeadPts == 1:
                self._clearHeadPtsBtn.setText('Delete selected point')
            else:
                self._clearHeadPtsBtn.setText('Delete selected points')
        else:
            self._clearHeadPtsBtn.setEnabled(False)

        self._redraw(which='initHeadPts')  # TODO: redraw just previously and currently selected points instead of all

    def _onAlignToHeadPtsBtnClicked(self):
        if self._isRefiningWithHeadPoints:
            logger.warning('Head point refinement already in progress, ignoring new request')
            return

        self._isRefiningWithHeadPoints = True
        self._redraw(which='refineWithHeadPtsBtn')
        self._refinementTask = asyncio.create_task(self._refineWithHeadPointsAndRaiseDialogOnError_async(),
                                                   name='Refine registration with head points')

    async def _refineWithHeadPointsAndRaiseDialogOnError_async(self):
        try:
            await asyncTryAndRaiseDialogOnError(self._refineWithHeadPoints_async)
        finally:
            self._isRefiningWithHeadPoints = False
            self._redraw(which='refineWithHeadPtsBtn')

    @staticmethod
    def _convertHeadPtAlignmentWeightsForICP(alignmentWeights: np.ndarray | None) -> np.ndarray | None:
        if alignmentWeights is not None:
            match len(alignmentWeights):
                case 1:
                    alignmentWeights = np.tile(alignmentWeights, (6,))
                case 2:
                    assert alignmentWeights.ndim == 1
                    alignmentWeights = np.tile(alignmentWeights, (3, 1)).T.flatten()
                case 6:
                    pass  # no changes
                case _:
                    raise NotImplementedError('Unexpected size of alignmentWeights')

            # Invert weights so that larger input weights correspond to less trusting of initial values.
            #  Also, convert input zero values to inf values in output.
            icpObservationWeights = np.divide(1, alignmentWeights,
                                              out=np.full_like(alignmentWeights, np.inf),
                                              where=alignmentWeights != 0)

        else:
            icpObservationWeights = None

        return icpObservationWeights

    async def _refineWithHeadPoints_async(self):
        logger.info('Refining registration with head points')

        session = self.session
        subReg = session.subjectRegistration

        # copy inputs so the computation (in a worker thread) is unaffected by any concurrent changes
        origTrackerToMRITransf = subReg.trackerToMRITransf.copy()
        sampledHeadPts_trackerSpace = np.array(subReg.sampledHeadPoints, dtype=np.float64)
        sampledHeadPts_MRISpace = applyTransform(origTrackerToMRITransf, sampledHeadPts_trackerSpace)
        meshHeadPts_MRISpace = np.array(session.headModel.skinSurf.points, dtype=np.float64)
        alignmentWeights = subReg.sampledHeadPoints.alignmentWeights
        if alignmentWeights is not None:
            alignmentWeights = np.array(alignmentWeights)
        icpObservationWeights = self._convertHeadPtAlignmentWeightsForICP(alignmentWeights)

        loop = asyncio.get_running_loop()
        cancelEvent = threading.Event()
        latestProgress: ICPProgress | None = None

        progressDialog = self._createRefinementProgressDialog(numHeadPts=sampledHeadPts_trackerSpace.shape[0],
                                                              cancelEvent=cancelEvent)

        def onProgress_mainThread(progress: ICPProgress):
            nonlocal latestProgress
            latestProgress = progress
            if not cancelEvent.is_set() and progressDialog is self._refinementProgressDialog:
                progressDialog.setLabelText(self._formatRefinementProgress(
                    numHeadPts=sampledHeadPts_trackerSpace.shape[0],
                    progress=progress))

        def onProgress_workerThread(progress: ICPProgress):
            if cancelEvent.is_set():
                raise _HeadPointRefinementCancelled()
            loop.call_soon_threadsafe(onProgress_mainThread, progress)

        startTime = time.perf_counter()
        try:
            extraTransf = await loop.run_in_executor(None, functools.partial(
                estimateAligningTransform,
                sampledHeadPts_MRISpace, meshHeadPts_MRISpace,
                method='ICP',
                weights=icpObservationWeights,
                progressCallback=onProgress_workerThread))
        except _HeadPointRefinementCancelled:
            logger.info('Head point refinement cancelled by user')
            return
        finally:
            self._closeRefinementProgressDialog(progressDialog)
        duration = time.perf_counter() - startTime

        await asyncio.sleep(0)  # let any queued progress callbacks run so latestProgress is up to date

        if cancelEvent.is_set():
            logger.info('Head point refinement cancelled by user after computation finished; discarding result')
            return

        logger.info(f'Extra transf from refining head points: {extraTransf}')

        if self.session is not session \
                or subReg.trackerToMRITransf is None \
                or not np.array_equal(subReg.trackerToMRITransf, origTrackerToMRITransf) \
                or not np.array_equal(np.asarray(subReg.sampledHeadPoints), sampledHeadPts_trackerSpace):
            logger.warning('Registration or head points changed while refinement was running; discarding result')
            self._showNonBlockingMessage(
                icon=QtWidgets.QMessageBox.Icon.Warning,
                title='Head point refinement discarded',
                text='The registration or sampled head points changed while refinement was running, so the '
                     'refinement result was discarded. Try refining again.')
            return

        newTrackerToMRITransf = concatenateTransforms([origTrackerToMRITransf, extraTransf])
        subReg.trackerToMRITransf = newTrackerToMRITransf

        summary = HeadPointRefinementSummary.compute(
            headPts_trackerSpace=sampledHeadPts_trackerSpace,
            origTrackerToMRITransf=origTrackerToMRITransf,
            newTrackerToMRITransf=newTrackerToMRITransf,
            skinSurf=session.headModel.skinSurf if session.headModel.skinSurfIsSet else None,
            fiducials=subReg.fiducials.values(),
            alignmentWeights=alignmentWeights,
            duration=duration,
            latestProgress=latestProgress)

        self._showHeadPointRefinementSummary(summary)

    @staticmethod
    def _formatRefinementProgress(numHeadPts: int, progress: ICPProgress | None) -> str:
        text = f'Refining registration with {numHeadPts} head points...'
        if progress is not None:
            if progress.stage == 'Iterating' and progress.iteration:
                text += f'\nIteration {progress.iteration}'
                if progress.residualStd is not None:
                    text += f' (residual std: {progress.residualStd:.2f} mm)'
            else:
                text += f'\n{progress.stage}'
        return text

    def _createRefinementProgressDialog(self, numHeadPts: int, cancelEvent: threading.Event) -> QtWidgets.QProgressDialog:
        dialog = QtWidgets.QProgressDialog(
            self._formatRefinementProgress(numHeadPts=numHeadPts, progress=None),
            'Cancel',
            0, 0,  # min == max == 0 shows a busy indicator, since number of ICP iterations is not known in advance
            self._wdgt)
        dialog.setWindowTitle('Refining registration')
        # block interaction with the rest of the window (e.g. re-aligning, editing head points) while running
        dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setMinimumWidth(350)

        def onCanceled():
            logger.info('User requested cancellation of head point refinement')
            cancelEvent.set()

        dialog.canceled.connect(onCanceled)
        dialog.show()
        self._refinementProgressDialog = dialog
        return dialog

    def _closeRefinementProgressDialog(self, dialog: QtWidgets.QProgressDialog):
        if self._refinementProgressDialog is dialog:
            self._refinementProgressDialog = None
        dialog.canceled.disconnect()  # closing would otherwise emit canceled
        dialog.close()
        dialog.deleteLater()

    def _showNonBlockingMessage(self, icon: QtWidgets.QMessageBox.Icon, title: str, text: str,
                                extraButtons: tp.Sequence[tuple[str, QtWidgets.QMessageBox.ButtonRole, tp.Callable[[], None]]] = ()
                                ) -> QtWidgets.QMessageBox:
        msgBox = QtWidgets.QMessageBox(icon, title, text, QtWidgets.QMessageBox.StandardButton.Ok, self._wdgt)
        msgBox.setTextFormat(QtCore.Qt.TextFormat.RichText)
        msgBox.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        msgBox.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)

        for btnText, btnRole, btnCallback in extraButtons:
            btn = msgBox.addButton(btnText, btnRole)
            btn.clicked.connect(lambda *_, cb=btnCallback: cb())

        self._nonBlockingDialogs.append(msgBox)
        msgBox.finished.connect(lambda *_: self._nonBlockingDialogs.remove(msgBox) if msgBox in self._nonBlockingDialogs else None)
        msgBox.show()
        return msgBox

    def _showHeadPointRefinementSummary(self, summary: HeadPointRefinementSummary) -> QtWidgets.QMessageBox:
        """
        Show (non-blocking) dialog summarizing head point refinement results.

        Note: tests may monkeypatch this to capture summary without showing a dialog.
        """
        logger.info(f'Head point refinement summary: '
                    f'mean head pt displacement {summary.headPtDisplacements.mean():.2f} mm, '
                    f'rotation {summary.rotationAngle:.2f} deg, '
                    + (f'mean dist to skin {summary.distsToSkinBefore.mean():.2f} -> {summary.distsToSkinAfter.mean():.2f} mm, '
                       if summary.distsToSkinBefore is not None else '')
                    + f'fiducial errors {summary.fidErrorsBefore} -> {summary.fidErrorsAfter}')

        return self._showNonBlockingMessage(
            icon=QtWidgets.QMessageBox.Icon.Information,
            title='Head point refinement results',
            text=summary.toHTML(),
            extraButtons=[('Revert refinement', QtWidgets.QMessageBox.ButtonRole.ResetRole,
                           lambda: self._revertHeadPointRefinement(summary))])

    def _revertHeadPointRefinement(self, summary: HeadPointRefinementSummary):
        subReg = self.session.subjectRegistration
        if subReg.trackerToMRITransf is None \
                or not np.array_equal(subReg.trackerToMRITransf, summary.newTrackerToMRITransf):
            logger.warning('Registration changed since refinement, not reverting')
            self._showNonBlockingMessage(
                icon=QtWidgets.QMessageBox.Icon.Warning,
                title='Cannot revert refinement',
                text='The registration has changed since this refinement, so it was not reverted.')
            return

        logger.info('Reverting head point refinement')
        subReg.trackerToMRITransf = summary.origTrackerToMRITransf

    def _redraw(self, which: tp.Union[str, tp.List[str,...]]):

        logger.debug('redraw {}'.format(which))

        if isinstance(self._plotter, RemotePlotterProxy) and not self._plotter.isReadyEvent.is_set():
            # plotter not ready yet
            return

        if isinstance(which, list):
            for subWhich in which:
                self._redraw(which=subWhich)
            return

        if which == 'all':
            which = ['initSurf', 'initSubjectTracker', 'initPointer', 'initPlannedFids', 'initSampledFids', 'initHeadPts',
                     'sampleBtns', 'alignBtn']
            self._redraw(which=which)
            return

        elif which == 'initSurf':
            actorKey = 'surf'
            self._actors[actorKey] = self._plotter.add_mesh(mesh=getattr(self.session.headModel, self._surfKey),
                                                          color=self._skinColor,
                                                          opacity=0.8,  # TODO: make GUI-configurable
                                                          name=actorKey,
                                                          **headMeshDefaultKwargs)
            self._headPtsDensityIsShown = None  # force re-applying visibility to new surf actor
            self._redraw(which='headPtsDensityVisibility')

        elif which == 'initSubjectTracker':

            subjectTracker = self.session.tools.subjectTracker
            doShowSubjectTracker = self.session.subjectRegistration.trackerToMRITransf is not None \
                                and subjectTracker is not None \
                                and subjectTracker.trackerSurf is not None
            actorKey = 'subjectTracker'
            if not doShowSubjectTracker:
                if actorKey in self._actors:
                    self._plotter.remove_actor(self._actors[actorKey])
                    self._actors.pop(actorKey)

            else:
                self._actors[actorKey] = self._plotter.addMesh(mesh=self.session.tools.subjectTracker.trackerSurf,
                                                               color=self.session.tools.subjectTracker.trackerColor,
                                                               defaultMeshColor='#aaaaaa',
                                                               opacity=0.6,
                                                               name=actorKey,
                                                               **toolMeshDefaultKwargs)
                self._redraw(which='subjectTrackerPosition')

        elif which in ('sampleBtns',):
            pointer = self.session.tools.pointer
            subjectTracker = self.session.tools.subjectTracker

            allowSampling = False
            if pointer is not None and subjectTracker is not None:
                if self._fidTblWdgt.currentCollectionItemKey is not None:
                    allowSampling = not any(self._positionsClient.getLatestTransf(key, None) is None for key in (pointer.trackerKey, subjectTracker.trackerKey))

            allowHeadpointSampling = allowSampling and self.session.subjectRegistration.trackerToMRITransf is not None

            if self._sampleFiducialBtn.isEnabled() != allowSampling:
                self._sampleFiducialBtn.setEnabled(allowSampling)
            if self._sampleFiducialMultipleBtn.isEnabled() != allowSampling:
                self._sampleFiducialMultipleBtn.setEnabled(allowSampling)
            if self._sampleHeadPtsBtn.isEnabled() != allowHeadpointSampling:
                self._sampleHeadPtsBtn.setEnabled(allowHeadpointSampling)
            if self._newFidFromPointerBtn.isEnabled() != allowSampling:
                self._newFidFromPointerBtn.setEnabled(allowSampling)

        elif which in ('alignBtn',):
            self._alignToFiducialsBtn.setEnabled(self.session.subjectRegistration.hasMinimumSampledFiducials)

        elif which in ('initPointer', 'pointerPosition'):
            pointer = self.session.tools.pointer
            subjectTracker = self.session.tools.subjectTracker

            doShowPointer = self.session.subjectRegistration.trackerToMRITransf is not None \
                            and pointer is not None \
                            and (pointer.trackerSurf is not None or pointer.toolSurf is not None) \
                            and subjectTracker is not None

            if not doShowPointer:
                for toolOrTracker in ('tool', 'tracker'):
                    actorKey = 'pointer' + '_' + toolOrTracker
                    if actorKey in self._actors:
                        self._plotter.remove_actor(self._actors[actorKey])
                        self._actors.pop(actorKey)
                return

            if which == 'initPointer':
                for toolOrTracker in ('tool', 'tracker'):
                    actorKey = 'pointer' + '_' + toolOrTracker
                    tool = self.session.tools.pointer
                    actorSurf = getattr(tool, toolOrTracker + 'Surf')
                    meshColor = getattr(tool, toolOrTracker + 'Color')
                    if actorSurf is None:
                        if actorKey in self._actors:
                            self._plotter.remove_actor(self._actors[actorKey])
                            self._actors.pop(actorKey)
                        continue
                    self._actors[actorKey] = self._plotter.addMesh(mesh=actorSurf,
                                                                   color=meshColor,
                                                                   defaultMeshColor='#999999',
                                                                   opacity=0.6,
                                                                   name=actorKey,
                                                                   **toolMeshDefaultKwargs)
                self._redraw(which='pointerPosition')

            elif which == 'pointerPosition':
                if not self.isVisible:
                    return  # don't do frequent updates when not even visible

                for toolOrTracker in ('tool', 'tracker'):
                    actorKey = 'pointer' + '_' + toolOrTracker

                    if actorKey not in self._actors:
                        # assume this was because we don't have enough info to show
                        continue

                    pointerToCameraTransf = self._positionsClient.getLatestTransf(pointer.trackerKey, None)
                    subjectTrackerToCameraTransf = self._positionsClient.getLatestTransf(subjectTracker.trackerKey, None)

                    if pointerToCameraTransf is None or subjectTrackerToCameraTransf is None:
                        # don't have valid info for determining pointer position relative to head tracker
                        if self._actors[actorKey].GetVisibility():
                            self._actors[actorKey].VisibilityOff()
                        continue

                    if not self._actors[actorKey].GetVisibility():
                        self._actors[actorKey].VisibilityOn()

                    if toolOrTracker == 'tool':
                        pointerStlToSubjectTrackerTransf = concatenateTransforms([
                            pointer.toolStlToToolTransf,
                            pointer.toolToTrackerTransf,
                            pointerToCameraTransf,
                            invertTransform(subjectTrackerToCameraTransf)
                        ])
                    elif toolOrTracker == 'tracker':
                        pointerStlToSubjectTrackerTransf = concatenateTransforms([
                            pointer.trackerStlToTrackerTransf,
                            pointerToCameraTransf,
                            invertTransform(subjectTrackerToCameraTransf)
                        ])
                    else:
                        raise NotImplementedError()

                    with self._plotter.allowNonblockingCalls():
                        setActorUserTransform(
                            self._actors[actorKey],
                            concatenateTransforms([
                                pointerStlToSubjectTrackerTransf,
                                self.session.subjectRegistration.trackerToMRITransf
                            ])
                        )
                        self._plotter.render()

            else:
                raise NotImplementedError()

        elif which == 'subjectTrackerPosition':
            # note: not skipped when panel is hidden, since this is only triggered by infrequent changes
            # (registration, tool calibration) rather than live tracking updates, and nothing would
            # re-apply a skipped update when the panel is later shown

            actorKey = 'subjectTracker'
            if actorKey not in self._actors:
                # subject tracker hasn't been initialized, maybe due to missing information
                return

            with self._plotter.allowNonblockingCalls():
                setActorUserTransform(
                    self._actors[actorKey],
                    self.session.subjectRegistration.trackerToMRITransf @ self.session.tools.subjectTracker.trackerStlToTrackerTransf
                )
                self._plotter.render()

        elif which == 'initPlannedFids':

            actorKey = 'plannedFids'

            labels = []
            coords = np.full((len(self.session.subjectRegistration.fiducials), 3), np.nan)
            for iFid, (label, fid) in enumerate(self.session.subjectRegistration.fiducials.items()):
                labels.append(label)
                if fid.plannedCoord is not None:
                    coords[iFid, :] = fid.plannedCoord

            if actorKey in self._actors:
                self._plotter.remove_actor(self._actors[actorKey])
                self._actors.pop(actorKey)

            self._actors[actorKey] = self._plotter.add_point_labels(
                name=actorKey,
                points=coords,
                labels=labels,
                point_color='blue',
                text_color='blue',
                point_size=12,
                shape=None,
                render_points_as_spheres=True,
                reset_camera=False,
                render=True
            )

        elif which == 'initSampledFids':

            actorKeys = ('sampledFids', 'repeatedSampledFids', 'sampledToPlannedFidLines')

            sampledFidKeys = [key for key, fid in self.session.subjectRegistration.fiducials.items() if fid.sampledCoord is not None]
            doShowSampledFids = len(sampledFidKeys) > 0 \
                                and self.session.subjectRegistration.trackerToMRITransf is not None

            if not doShowSampledFids:
                # no sampled fiducials or necessary transform for plotting (yet)
                for actorKey in actorKeys:
                    if actorKey in self._actors:
                        self._plotter.remove_actor(actorKey)
                        self._actors.pop(actorKey)
                return

            labels = []
            coords = np.full((len(self.session.subjectRegistration.fiducials), 3), np.nan)
            repeatedCoords = np.zeros((0, 3))

            for iFid, (label, fid) in enumerate(self.session.subjectRegistration.fiducials.items()):
                labels.append(label)
                if fid.sampledCoord is not None:
                    coords[iFid, :] = fid.sampledCoord
                if fid.sampledCoords is not None and fid.sampledCoords.shape[0] > 1:
                    repeatedCoords = np.vstack((repeatedCoords, fid.sampledCoords))

            coords = applyTransform(self.session.subjectRegistration.trackerToMRITransf, coords)
            if repeatedCoords.shape[0] > 0:
                repeatedCoords = applyTransform(self.session.subjectRegistration.trackerToMRITransf, repeatedCoords)

            self._actors[actorKeys[0]] = self._plotter.add_point_labels(
                name=actorKeys[0],
                points=coords,
                labels=labels,
                point_color='green',
                text_color='green',
                point_size=15,
                shape=None,
                render_points_as_spheres=True,
                reset_camera=False,
                render=True
            )

            if repeatedCoords.shape[0] > 0:
                self._actors[actorKeys[1]] = self._plotter.add_points(
                    name=actorKeys[1],
                    points=repeatedCoords,
                    color='green',
                    opacity=0.7,
                    point_size=10,
                    render_points_as_spheres=True,
                    reset_camera=False,
                    render=True
                )
            else:
                actorKey = actorKeys[1]
                if actorKey in self._actors:
                    self._plotter.remove_actor(actorKey)
                    self._actors.pop(actorKey)

            # lines from sampled to planned fiducials
            lines = []
            for fidKey in sampledFidKeys:
                fid = self.session.subjectRegistration.fiducials[fidKey]
                if fid.plannedCoord is not None:
                    sampledCoord_mriSpace = applyTransform(self.session.subjectRegistration.trackerToMRITransf, fid.sampledCoord)
                    linePts = np.vstack((sampledCoord_mriSpace, fid.plannedCoord))
                    lines.append(pv.lines_from_points(linePts))
            if len(lines) > 0:
                self._actors[actorKeys[2]] = self._plotter.addLineSegments(
                    name=actorKeys[2],
                    lines=concatenateLineSegments(lines),
                    color='teal',
                    width=5
                )
            else:
                actorKey = actorKeys[2]
                if actorKey in self._actors:
                    self._plotter.remove_actor(actorKey)
                    self._actors.pop(actorKey)

        elif which == 'refineWithHeadPtsBtn':
            if self._isRefiningWithHeadPoints:
                self._refineWithHeadpointsBtn.setEnabled(False)
                self._refineWithHeadpointsBtn.setText('Refining with head points...')
                self._refineWithHeadpointsBtn.setToolTip('Refinement in progress')
                return

            self._refineWithHeadpointsBtn.setText('Refine with sampled head points')

            if len(self.session.subjectRegistration.sampledHeadPoints) > 4 \
                    and self.session.subjectRegistration.trackerToMRITransf is not None:
                timeOfLastReg = self.session.subjectRegistration.timeOfLastRegistration
                timesOfLastSamples = [fid.timeLastSampled for fid in self.session.subjectRegistration.fiducials.values() if fid.timeLastSampled is not None]
                if timeOfLastReg is None or (len(timesOfLastSamples) > 0 and timeOfLastReg < max(timesOfLastSamples)):
                    # new sampled fiducials since last registration
                    enableBtn = False
                else:
                    enableBtn = True
            else:
                enableBtn = False

            if enableBtn:
                toolTipStr = ''
            else:
                toolTipStr = 'Cannot refine with head points until after aligning to fiducials'

            self._refineWithHeadpointsBtn.setEnabled(enableBtn)
            self._refineWithHeadpointsBtn.setToolTip(toolTipStr)

        elif which == 'initHeadPts':
            self._redraw('refineWithHeadPtsBtn')

            actorKeys = ['headPts', 'headPts_selected']

            doShowHeadPts = len(self.session.subjectRegistration.sampledHeadPoints) > 0 \
                            and self.session.subjectRegistration.trackerToMRITransf is not None

            if not doShowHeadPts:
                # no sampled head points or necessary transform (yet)
                for actorKey in actorKeys:
                    if actorKey in self._actors:
                        self._plotter.remove_actor(actorKey)
                        self._actors.pop(actorKey)
                self._redraw(which=['headPtsDistToSkin', 'headPtsDensity'])
                return

            self._redraw(which=['headPtsDistToSkin', 'headPtsDensity'])

            coords = applyTransform(self.session.subjectRegistration.trackerToMRITransf, np.asarray(self.session.subjectRegistration.sampledHeadPoints))

            # color selected points differently
            actorKey = actorKeys[1]
            selectedIndices = self._headPtsTblWdgt.selectedCollectionItemKeys

            if len(selectedIndices) > 0:
                selectedCoords = coords[selectedIndices, :]

                self._actors[actorKey] = self._plotter.add_points(
                    name=actorKey,
                    points=selectedCoords,
                    color='orange',
                    point_size=15,
                    render_points_as_spheres=True,
                    reset_camera=False,
                    render=False
                )

                unselectedIndices = list(range(coords.shape[0]))
                for index in reversed(sorted(selectedIndices)):
                    del unselectedIndices[index]
                coords = coords[unselectedIndices, :]
            else:
                if actorKey in self._actors:
                    self._plotter.remove_actor(actorKey)
                    self._actors.pop(actorKey)

            actorKey = actorKeys[0]
            if coords.shape[0] > 0:
                self._actors[actorKey] = self._plotter.add_points(
                    name=actorKey,
                    points=coords,
                    color='red',
                    point_size=10,
                    render_points_as_spheres=True,
                    reset_camera=False,
                    render=False
                )
            else:
                if actorKey in self._actors:
                    self._plotter.remove_actor(actorKey)
                    self._actors.pop(actorKey)

        elif which == 'headPtsDistToSkin':
            # match colors of head points (see 'initHeadPts')
            actorKeysAndColors = {
                'headPtsToSkinLines': 'red',
                'headPtsToSkinLines_selected': 'orange',
            }

            subReg = self.session.subjectRegistration
            doShowLines = self._showHeadPtDistToSkinCheckbox.isChecked() \
                          and len(subReg.sampledHeadPoints) > 0 \
                          and subReg.trackerToMRITransf is not None \
                          and self.session.headModel.skinSurfIsSet

            linesByActorKey: dict[str, list[pv.PolyData]] = {key: [] for key in actorKeysAndColors}
            if doShowLines:
                coords = applyTransform(subReg.trackerToMRITransf, np.asarray(subReg.sampledHeadPoints), doCheck=False)
                _, closestPts = find_closest_cell(self.session.headModel.skinSurf, point=coords,
                                                  return_closest_point=True)
                closestPts = np.atleast_2d(closestPts)
                selectedIndices = set(self._headPtsTblWdgt.selectedCollectionItemKeys)
                for iPt, (coord, closestPt) in enumerate(zip(coords, closestPts)):
                    if np.linalg.norm(coord - closestPt) < 1e-3:
                        continue  # skip degenerate zero-length segments
                    actorKey = 'headPtsToSkinLines_selected' if iPt in selectedIndices else 'headPtsToSkinLines'
                    linesByActorKey[actorKey].append(pv.lines_from_points(np.vstack((coord, closestPt))))

            for actorKey, color in actorKeysAndColors.items():
                lines = linesByActorKey[actorKey]
                if len(lines) > 0:
                    self._actors[actorKey] = self._plotter.addLineSegments(
                        name=actorKey,
                        lines=concatenateLineSegments(lines),
                        color=color,
                        width=3
                    )
                else:
                    if actorKey in self._actors:
                        self._plotter.remove_actor(actorKey)
                        self._actors.pop(actorKey)

        elif which == 'headPtsDensity':
            actorKey = 'headPtsDensity'
            scalarsKey = 'headPtDensity'
            scalarBarTitle = self._headPtsDensityScalarBarTitle

            # TODO: consider fading vertices below the plane through planned NAS/LPA/RPA fiducials (lowered by
            #  some margin to keep nose/cheeks) back to normal skin color, since regions like the neck and
            #  underside of the mesh can't be sampled and will otherwise always look like coverage gaps.

            subReg = self.session.subjectRegistration
            doShow = self._showHeadPtsDensityCheckbox.checkState() != QtCore.Qt.CheckState.Unchecked \
                     and len(subReg.sampledHeadPoints) > 0 \
                     and subReg.trackerToMRITransf is not None \
                     and self.session.headModel.skinSurfIsSet

            if not doShow:
                if actorKey in self._actors:
                    self._plotter.remove_actor(actorKey)  # also removes associated scalar bar
                    self._actors.pop(actorKey)
                    self._headPtsDensityIsShown = None
                    self._redraw(which='headPtsDensityVisibility')  # restore plain surface
                return

            coords = applyTransform(subReg.trackerToMRITransf, np.asarray(subReg.sampledHeadPoints), doCheck=False)
            srcSurf = getattr(self.session.headModel, self._surfKey)
            scalars = computeHeadPointCoverage(
                vertices=srcSurf.points,
                points=coords,
                metric='density',
                densitySigma=self._headPtsDensitySigmaField.value())

            # autoset upper limit to max density, constrained to configured range
            clim = (0., float(np.clip(np.max(scalars),
                                      self._headPtsDensityColorMaxLowerField.value(),
                                      self._headPtsDensityColorMaxUpperField.value())))

            if self._headPtsDensityMesh is None:
                mesh = pv.PolyData(srcSurf, deep=True)
                mesh[scalarsKey] = scalars
                if isinstance(self._plotter, RemotePlotterProxy):
                    mesh = self._plotter.registerPolyData(polyData=mesh, id='SubjectRegistration_headPtsDensityMesh')
                self._headPtsDensityMesh = mesh
            else:
                # only send updated scalars rather than whole mesh, to keep live updates during sampling cheap
                with self._plotter.allowNonblockingCalls():
                    self._headPtsDensityMesh[scalarsKey] = scalars

            if actorKey not in self._actors:
                self._actors[actorKey] = self._plotter.addMesh(
                    mesh=self._headPtsDensityMesh,
                    scalars=scalarsKey,
                    rgb=False,
                    cmap=self._getHeadPtsDensityCmap(),
                    clim=clim,
                    opacity=0.8,
                    scalar_bar_args=dict(title=scalarBarTitle),
                    name=actorKey,
                    reset_camera=False,
                    **headMeshDefaultKwargs)
                self._headPtsDensityIsShown = None  # force applying visibility to new actor
            else:
                with self._plotter.allowNonblockingCalls():
                    self._plotter.update_scalar_bar_range(clim, name=scalarBarTitle)

            self._redraw(which='headPtsDensityVisibility')

        elif which == 'headPtsDensityVisibility':
            # Show either density overlay or plain skin surface (toggling visibility rather than re-adding actors,
            # so that frequent changes in auto mode are cheap)
            self._headPtsDensityAutoTimer.stop()

            densityActor = self._actors.get('headPtsDensity', None)
            if densityActor is None:
                doShow = False
            else:
                match self._showHeadPtsDensityCheckbox.checkState():
                    case QtCore.Qt.CheckState.PartiallyChecked:
                        doShow, secUntilExpiry = self._getHeadPtsDensityAutoState()
                        if secUntilExpiry is not None:
                            self._headPtsDensityAutoTimer.start(int(secUntilExpiry * 1000) + 50)
                    case QtCore.Qt.CheckState.Checked:
                        doShow = True
                    case _:
                        doShow = False

            if doShow == self._headPtsDensityIsShown:
                return  # no change

            surfActor = self._actors.get('surf', None)
            with self._plotter.allowNonblockingCalls():
                if densityActor is not None:
                    densityActor.SetVisibility(doShow)
                    self._plotter.setScalarBarVisibility(self._headPtsDensityScalarBarTitle, doShow)
                if surfActor is not None:
                    # hide plain surface while overlay is shown to avoid z-fighting
                    surfActor.SetVisibility(not doShow)
            self._headPtsDensityIsShown = doShow

        else:
            raise NotImplementedError('Unexpected redraw key: {}'.format(which))

        with self._plotter.allowNonblockingCalls():
            self._plotter.render()
