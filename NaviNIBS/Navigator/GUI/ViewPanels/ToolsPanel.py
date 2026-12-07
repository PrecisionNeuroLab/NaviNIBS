from __future__ import annotations

import asyncio
from datetime import datetime

import attrs
import json
import logging
import numpy as np
import os
import pathlib
import pyvista as pv
import qtawesome as qta
from qtpy import QtWidgets, QtGui, QtCore
import shutil
import time
import typing as tp

from NaviNIBS.util.numpy import array_equalish
from . import MainViewPanel
from NaviNIBS.Devices.ToolPositionsClient import ToolPositionsClient, TimestampedToolPosition
from NaviNIBS.Navigator.GUI import toolMeshDefaultKwargs
from NaviNIBS.Navigator.GUI.EditWindows.CoilCalibrationWindow import CoilCalibrationWithPlateWindow
from NaviNIBS.Navigator.GUI.EditWindows.PointerCalibrationWindow import PointerCalibrationWindow
from NaviNIBS.Navigator.GUI.EditWindows.ToolCalibrationWindow import ToolCalibrationWindow
from NaviNIBS.Navigator.GUI.EditWindows.ToolCalibrationWithPointerWindow import ToolCalibrationWithPointerWindow
from NaviNIBS.Navigator.GUI.Widgets.TrackingStatusWidget import TrackingStatusWidget
from NaviNIBS.Navigator.GUI.Widgets.CollectionTableWidget import ToolsTableWidget
from NaviNIBS.Navigator.Model.Session import Session, Tools, Tool, CoilTool, Pointer
from NaviNIBS.util import makeStrUnique
from NaviNIBS.util.Asyncio import asyncCreateTask
if tp.TYPE_CHECKING:
    from NaviNIBS.util.pyvista import Actor
from NaviNIBS.util.pyvista import setActorUserTransform, RemotePlotterProxy
from NaviNIBS.util.Signaler import Signal
from NaviNIBS.util.ToolLandmarkCalibration import LandmarkAlignmentTarget
from NaviNIBS.util.Transforms import transformToString, stringToTransform, concatenateTransforms, invertTransform
from NaviNIBS.util.GUI.Icons import getIcon
from NaviNIBS.util.GUI.QFileSelectWidget import QFileSelectWidget
from NaviNIBS.util.GUI.QFlowLayout import QFlowLayout
from NaviNIBS.util.GUI.QLineEdit import QLineEditWithValidationFeedback
from NaviNIBS.util.GUI.QueuedRedrawMixin import QueuedRedrawMixin
from NaviNIBS.util.GUI.QTableWidgetDragRows import QTableWidgetDragRows
from NaviNIBS.util.GUI.QValidators import OptionalTransformValidator
from NaviNIBS.util.GUI.SpatialTransformWidget import SpatialTransformDisplayWidget
from NaviNIBS.util.pyvista import DefaultBackgroundPlotter
from NaviNIBS.util.pyvista.plotting import BackgroundPlotter


logger = logging.getLogger(__name__)


CalibrationWindowHook = tp.Callable[[ToolCalibrationWindow], None]


@attrs.define(kw_only=True)
class ToolWidget(QueuedRedrawMixin):
    _tool: Tool
    _session: Session = attrs.field(repr=False)  # only used for cross-tool references like coil calibration
    _toolSpacePlotter: DefaultBackgroundPlotter
    _trackerSpacePlotter: DefaultBackgroundPlotter

    _wdgt: QtWidgets.QWidget = attrs.field(factory=QtWidgets.QWidget)
    _formLayout: QtWidgets.QFormLayout = attrs.field(init=False)
    _key: QtWidgets.QLineEdit = attrs.field(init=False)
    _trackerKey: QtWidgets.QLineEdit = attrs.field(init=False)
    _label: QtWidgets.QLineEdit = attrs.field(init=False)
    _usedFor: QtWidgets.QComboBox = attrs.field(init=False)
    _isActive: QtWidgets.QCheckBox = attrs.field(init=False)
    _romFilepath: QFileSelectWidget = attrs.field(init=False)
    _trackerStlFilepath: QFileSelectWidget = attrs.field(init=False)
    _toolStlFilepath: QFileSelectWidget = attrs.field(init=False)
    _toolToTrackerTransf: SpatialTransformDisplayWidget = attrs.field(init=False)
    _toolStlToToolTransf: SpatialTransformDisplayWidget = attrs.field(init=False)
    _trackerStlToTrackerTransf: SpatialTransformDisplayWidget = attrs.field(init=False)

    _asyncInitTask: asyncio.Task = attrs.field(init=False)
    finishedAsyncInit: asyncio.Event = attrs.field(init=False, factory=asyncio.Event)
    _isClosed: bool = attrs.field(init=False, default=False)

    _toolSpaceActors: dict[str, Actor] = attrs.field(init=False, factory=dict)
    _trackerSpaceActors: dict[str, Actor] = attrs.field(init=False, factory=dict)

    _calibrationWindow: ToolCalibrationWindow | None = attrs.field(init=False, default=None)
    _calibrationWindowHooks: dict[str, CalibrationWindowHook] = attrs.field(factory=dict, repr=False)
    """
    Hooks called with each newly created calibration window (before it is shown). Typically shared by reference with
    the parent ToolsPanel; see ToolsPanel.registerCalibrationWindowHook.
    """

    _doShowAlignWithPointerBtn: tp.ClassVar[bool] = True

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        self._formLayout = QtWidgets.QFormLayout()
        self._formLayout.setContentsMargins(0, 0, 0, 0)
        self._wdgt.setLayout(self._formLayout)

        self._tool.sigItemChanged.connect(self._onToolChanged)

        self._key = QtWidgets.QLineEdit()
        self._key.editingFinished.connect(self._onKeyEdited)
        self._formLayout.addRow('Key', self._key)

        self._trackerKey = QtWidgets.QLineEdit()
        self._trackerKey.editingFinished.connect(self._onTrackerKeyEdited)
        self._formLayout.addRow('TrackerKey', self._trackerKey)

        self._label = QtWidgets.QLineEdit()
        self._label.editingFinished.connect(self._onLabelEdited)
        self._formLayout.addRow('Label', self._label)

        self._usedFor = QtWidgets.QComboBox()
        self._usedFor.insertItems(0, ['coil', 'subject', 'pointer', 'calibration', 'visualization'])
        if len(self._tool.usedFor) > 0:
            index = self._usedFor.findText(self._tool.usedFor)
            assert index != -1, 'Unexpected tool type: {}'.format(self._tool.usedFor)
        else:
            index = -1
        self._usedFor.setCurrentIndex(index)
        self._usedFor.currentIndexChanged.connect(lambda index: self._onUsedForEdited())
        self._formLayout.addRow('Type', self._usedFor)

        self._isActive = QtWidgets.QCheckBox('')
        self._isActive.setChecked(self._tool.isActive)
        self._isActive.stateChanged.connect(lambda state: self._onIsActiveEdited())
        self._formLayout.addRow('Is active', self._isActive)

        self._romFilepath = QFileSelectWidget(
            browseMode='getOpenFilename',
            filepath=self._tool.romFilepath,
            showRelativeTo=self._tool.filepathsRelTo,
            showRelativePrefix=self._tool.filepathsRelToKey,
            extFilters='ROM (*.rom)',
            browseCaption='Choose tracker definition file',
        )
        self._romFilepath.sigFilepathChanged.connect(lambda filepath: self._onRomFilepathEdited())
        self._formLayout.addRow('ROM filepath', self._romFilepath)

        self._trackerStlFilepath = QFileSelectWidget(
            browseMode='getOpenFilename',
            filepath=self._tool.trackerStlFilepath,
            showRelativeTo=self._tool.filepathsRelTo,
            showRelativePrefix=self._tool.filepathsRelToKey,
            extFilters='STL (*.stl);;PLY (*.ply)',
            browseCaption='Choose 3D model for tracker visualization'
        )
        self._trackerStlFilepath.sigFilepathChanged.connect(lambda filepath: self._onTrackerStlFilepathEdited())
        self._formLayout.addRow('Tracker STL filepath', self._trackerStlFilepath)

        self._toolStlFilepath = QFileSelectWidget(
            browseMode='getOpenFilename',
            filepath=self._tool.toolStlFilepath,
            showRelativeTo=self._tool.filepathsRelTo,
            showRelativePrefix=self._tool.filepathsRelToKey,
            extFilters='STL (*.stl);;PLY (*.ply)',
            browseCaption='Choose 3D model for tool visualization'
        )
        self._toolStlFilepath.sigFilepathChanged.connect(lambda filepath: self._onToolStlFilepathEdited())
        self._formLayout.addRow('Tool STL filepath', self._toolStlFilepath)

        transformsContainer = QtWidgets.QWidget()
        transformsContainer.setLayout(QFlowLayout(layoutMode=QFlowLayout.LayoutMode.minimum))
        transformsContainer.layout().setContentsMargins(0, 0, 0, 0)
        self._formLayout.addRow('Transforms', transformsContainer)

        label = 'Tool STL to tool'
        self._toolStlToToolTransf = SpatialTransformDisplayWidget(
            transform=self._tool.toolStlToToolTransf,
            transformLabel=label,
            doShowEditButton=True)
        self._toolStlToToolTransf.sigTransformChanged.connect(self._onToolStlToToolTransfEdited)
        wdgt = QtWidgets.QGroupBox(label)
        wdgt.setLayout(QtWidgets.QVBoxLayout())
        wdgt.layout().addWidget(self._toolStlToToolTransf)
        wdgt.layout().setContentsMargins(2, 2, 2, 2)
        transformsContainer.layout().addWidget(wdgt)

        label = 'Tracker STL to tracker'
        self._trackerStlToTrackerTransf = SpatialTransformDisplayWidget(
            transform=self._tool.trackerStlToTrackerTransf,
            transformLabel=label,
            doShowEditButton=True)
        self._trackerStlToTrackerTransf.sigTransformChanged.connect(self._onTrackerStlToTrackerTransfEdited)
        wdgt = QtWidgets.QGroupBox(label)
        wdgt.setLayout(QtWidgets.QVBoxLayout())
        wdgt.layout().addWidget(self._trackerStlToTrackerTransf)
        wdgt.layout().setContentsMargins(2, 2, 2, 2)
        transformsContainer.layout().addWidget(wdgt)

        label = 'Tool to tracker'
        self._toolToTrackerTransf = SpatialTransformDisplayWidget(
            transform=self._tool.toolToTrackerTransf,
            transformLabel=label,
            doShowEditButton=True)
        self._toolToTrackerTransf.sigTransformChanged.connect(self._onToolToTrackerTransfEdited)
        wdgt = QtWidgets.QGroupBox(label)
        wdgt.setLayout(QtWidgets.QVBoxLayout())
        wdgt.layout().addWidget(self._toolToTrackerTransf)
        wdgt.layout().setContentsMargins(2, 2, 2, 2)
        transformsContainer.layout().addWidget(wdgt)

        if self._doShowAlignWithPointerBtn:
            btn = QtWidgets.QPushButton('Align meshes with pointer...')
            btn.setToolTip('Define known points on the tracker / tool mesh and point to them with the pointer to align '
                           'mesh visualizations (or calibrate the tool)')
            self._formLayout.addRow('', btn)
            btn.clicked.connect(lambda _: self._openCalibrationWithPointerWindow())

        self._asyncInitTask = asyncCreateTask(self._finishInitialization_async)

        QtCore.QTimer.singleShot(0, lambda: self._onToolChanged(self._tool.key, attribsChanged=None))

    async def _finishInitialization_async(self):
        if isinstance(self._toolSpacePlotter, RemotePlotterProxy):
            await self._toolSpacePlotter.isReadyEvent.wait()

        if isinstance(self._trackerSpacePlotter, RemotePlotterProxy):
            await self._trackerSpacePlotter.isReadyEvent.wait()

        self.finishedAsyncInit.set()

        self._queueRedraw(which='all')

    def _redraw(self, which: str | list[str] | None = None, **kwargs):
        super()._redraw(which=which, **kwargs)

        if not self.finishedAsyncInit.is_set():
            return

        if not isinstance(which, str):
            # list[str] case is handled by _queueRedraw recursing per item;
            # the (which is None) case maps to 'all'
            if which is None:
                which = 'all'
            else:
                return

        if which == 'all':
            self._redraw(which='tool')
            self._redraw(which='tracker')
            return

        if which == 'tool':
            actorKey = 'tool'
            if actorKey in self._toolSpaceActors:
                with self._toolSpacePlotter.allowNonblockingCalls():
                    self._toolSpacePlotter.remove_actor(self._toolSpaceActors.pop(actorKey))
            if actorKey in self._trackerSpaceActors:
                with self._trackerSpacePlotter.allowNonblockingCalls():
                    self._trackerSpacePlotter.remove_actor(self._trackerSpaceActors.pop(actorKey))

            defaultGridKwargs = dict(
                bold=False,
            )

            try:
                toolSurf = self._tool.toolSurf
            except FileNotFoundError as e:
                logger.error(f'Tool mesh file not found: {self._tool.toolStlFilepath}')
                toolSurf = None

            if toolSurf is not None:
                meshColor = self._tool.toolColor
                meshColor_tool = meshColor
                actor = self._toolSpacePlotter.addMesh(
                    name=actorKey,
                    mesh=self._tool.toolSurf,
                    color=meshColor,
                    defaultMeshColor='#444444',
                    opacity=0.8,
                    **toolMeshDefaultKwargs
                )
                self._toolSpaceActors[actorKey] = actor
                with self._toolSpacePlotter.allowNonblockingCalls():
                    setActorUserTransform(actor, self._tool.toolStlToToolTransf)
                    self._toolSpacePlotter.showGrid(
                        color=self._toolSpacePlotter.palette().color(QtGui.QPalette.Text).name(),
                        **defaultGridKwargs)

            if self._tool.toolToTrackerTransf is not None and self._tool.toolSurf is not None:
                actor = self._trackerSpacePlotter.addMesh(
                    mesh=self._tool.toolSurf,
                    color=meshColor_tool,  # noqa
                    defaultMeshColor='#444444',
                    opacity=0.8,
                    name=actorKey,
                    **toolMeshDefaultKwargs
                )
                self._trackerSpaceActors[actorKey] = actor
                with self._trackerSpacePlotter.allowNonblockingCalls():
                    setActorUserTransform(actor, self._tool.toolToTrackerTransf @ self._tool.toolStlToToolTransf)
                    self._trackerSpacePlotter.showGrid(
                        color=self._trackerSpacePlotter.palette().color(QtGui.QPalette.Text).name(),
                        **defaultGridKwargs)

            self._redrawLandmarks('tool')

            with self._toolSpacePlotter.allowNonblockingCalls():
                self._toolSpacePlotter.reset_camera()

        elif which == 'tracker':
            actorKey = 'tracker'
            if actorKey in self._toolSpaceActors:
                with self._toolSpacePlotter.allowNonblockingCalls():
                    self._toolSpacePlotter.remove_actor(self._toolSpaceActors.pop(actorKey))
            if actorKey in self._trackerSpaceActors:
                with self._trackerSpacePlotter.allowNonblockingCalls():
                    self._trackerSpacePlotter.remove_actor(self._trackerSpaceActors.pop(actorKey))

            if self._tool.trackerStlToTrackerTransf is not None:
                try:
                    trackerSurf = self._tool.trackerSurf
                except FileNotFoundError as e:
                    logger.error(f'Tracker mesh file not found: {self._tool.trackerStlFilepath}')
                    trackerSurf = None

                if trackerSurf is not None:
                    defaultGridKwargs = dict(
                        bold=False,
                    )

                    meshColor = self._tool.trackerColor
                    actor = self._trackerSpacePlotter.addMesh(
                        mesh=self._tool.trackerSurf,
                        color=meshColor,
                        defaultMeshColor='#444444',
                        opacity=0.8,
                        name=actorKey,
                        **toolMeshDefaultKwargs
                    )
                    self._trackerSpaceActors[actorKey] = actor
                    with self._trackerSpacePlotter.allowNonblockingCalls():
                        setActorUserTransform(actor, self._tool.trackerStlToTrackerTransf)
                        self._trackerSpacePlotter.showGrid(
                            color=self._trackerSpacePlotter.palette().color(QtGui.QPalette.Text).name(),
                            **defaultGridKwargs)

                    if self._tool.toolToTrackerTransf is not None:
                        actor = self._toolSpacePlotter.addMesh(
                            mesh=self._tool.trackerSurf,
                            color=meshColor,
                            defaultMeshColor='#444444',
                            opacity=0.8,
                            name=actorKey,
                            **toolMeshDefaultKwargs
                        )
                        self._toolSpaceActors[actorKey] = actor
                        with self._toolSpacePlotter.allowNonblockingCalls():
                            setActorUserTransform(actor, concatenateTransforms([self._tool.trackerStlToTrackerTransf, invertTransform(self._tool.toolToTrackerTransf)]))
                            self._toolSpacePlotter.showGrid(
                                color=self._toolSpacePlotter.palette().color(QtGui.QPalette.Text).name(),
                                **defaultGridKwargs)

            self._redrawLandmarks('tracker')

            with self._trackerSpacePlotter.allowNonblockingCalls():
                self._trackerSpacePlotter.reset_camera()

        else:
            raise NotImplementedError(f'Unexpected which: {which!r}')

    def _redrawLandmarks(self, meshKey: str):
        """
        Show any landmarks defined on the tool or tracker mesh in both tool-space and tracker-space plotters
        """
        actorKey = f'{meshKey}Landmarks'
        for plotter, actors in ((self._toolSpacePlotter, self._toolSpaceActors),
                                (self._trackerSpacePlotter, self._trackerSpaceActors)):
            if actorKey in actors:
                with plotter.allowNonblockingCalls():
                    plotter.remove_actor(actors.pop(actorKey), reset_camera=False, render=False)

        landmarks = self._tool.getStlLandmarks(meshKey)
        if len(landmarks) == 0:
            return
        pts = np.asarray(list(landmarks.values()))

        toolToTracker = self._tool.toolToTrackerTransf
        if meshKey == 'tool':
            toToolSpace = self._tool.toolStlToToolTransf
            toTrackerSpace = None if toolToTracker is None else concatenateTransforms([toToolSpace, toolToTracker])
        else:
            toTrackerSpace = self._tool.trackerStlToTrackerTransf
            toToolSpace = None if toolToTracker is None else concatenateTransforms([toTrackerSpace, invertTransform(toolToTracker)])

        for plotter, actors, transf in ((self._toolSpacePlotter, self._toolSpaceActors, toToolSpace),
                                        (self._trackerSpacePlotter, self._trackerSpaceActors, toTrackerSpace)):
            if transf is None:
                continue
            actor = plotter.add_points(
                pts,
                name=actorKey,
                color='#3366ff',
                point_size=10,
                render_points_as_spheres=True,
                reset_camera=False,
                render=False,
            )
            actors[actorKey] = actor
            with plotter.allowNonblockingCalls():
                setActorUserTransform(actor, transf)
                plotter.render()

    @property
    def wdgt(self):
        return self._wdgt

    def _openCalibrationWindow(self, WindowCls: tp.Type[ToolCalibrationWindow], **kwargs):
        assert self._calibrationWindow is None
        self._calibrationWindow = WindowCls(
            parent=self._wdgt,
            toolKeyToCalibrate=self._tool.key,
            session=self._session,
            **kwargs
        )
        self._calibrationWindow.sigFinished.connect(self._onCalibrationWindowFinished)
        for hookKey, hook in self._calibrationWindowHooks.items():
            try:
                hook(self._calibrationWindow)
            except Exception as e:
                logger.exception(f'Error in calibration window hook {hookKey}: {e}')
        self._calibrationWindow.show()

    def _openCalibrationWithPointerWindow(self, initialTarget: LandmarkAlignmentTarget | None = None):
        self._openCalibrationWindow(ToolCalibrationWithPointerWindow, initialTarget=initialTarget)

    def _onCalibrationWindowFinished(self, *args):
        assert self._calibrationWindow is not None
        self._calibrationWindow.sigFinished.disconnect(self._onCalibrationWindowFinished)
        self._calibrationWindow = None

    def _onKeyEdited(self):
        self._tool.key = self._key.text()

    def _onTrackerKeyEdited(self):
        self._tool.trackerKey = self._trackerKey.text()

    def _onLabelEdited(self):
        newLabel = self._label.text().strip()
        if len(newLabel) == 0:
            newLabel = None
        self._tool.label = self._tool.label = newLabel

    def _onUsedForEdited(self):
        self._tool.usedFor = self._usedFor.currentText()

    def _onIsActiveEdited(self):
        self._tool.isActive = self._isActive.isChecked()

    def _onRomFilepathEdited(self):
        self._tool.romFilepath = self._romFilepath.filepath

    def _onTrackerStlFilepathEdited(self):
        self._tool.trackerStlFilepath = self._trackerStlFilepath.filepath

    def _onToolStlFilepathEdited(self):
        self._tool.toolStlFilepath = self._toolStlFilepath.filepath

    def _onToolStlToToolTransfEdited(self):
        newTransf = self._toolStlToToolTransf.transform
        if array_equalish(newTransf, self._tool.toolStlToToolTransf):
            # no change
            return
        logger.info('User edited {} toolStlToToolTransf: {}'.format(self._tool.key, newTransf))
        self._tool.toolStlToToolTransf = newTransf

    def _onTrackerStlToTrackerTransfEdited(self):
        newTransf = self._trackerStlToTrackerTransf.transform
        if array_equalish(newTransf, self._tool.trackerStlToTrackerTransf):
            # no change
            return
        logger.info('User edited {} trackerStlToTrackerTransf: {}'.format(self._tool.key, newTransf))
        self._tool.trackerStlToTrackerTransf = newTransf

    def _onToolToTrackerTransfEdited(self):
        newTransf = self._toolToTrackerTransf.transform
        if array_equalish(newTransf, self._tool.toolToTrackerTransf):
            # no change
            return
        logger.info('User edited {} toolToTrackerTransf: {}'.format(self._tool.key, newTransf))
        self._tool.toolToTrackerTransf = newTransf

    def _onToolChanged(self, toolKey: str, attribsChanged: list[str] | None = None):
        if self._isClosed:
            return
        toRedraw = set()
        if attribsChanged is None or 'key' in attribsChanged:
            self._key.setText(self._tool.key)
            self._trackerKey.setPlaceholderText(self._tool.key)
            self._label.setPlaceholderText(self._tool.key)
        if attribsChanged is None or 'trackerKey' in attribsChanged:
              if self._tool.trackerKeyIsSet:
                  self._trackerKey.setText(self._tool.trackerKey)
              else:
                  self._trackerKey.setText('')
        if attribsChanged is None or 'label' in attribsChanged:
            if self._tool.labelIsSet:
                self._label.setText(self._tool.label)
            else:
                self._label.setText('')
        if attribsChanged is None or 'usedFor' in attribsChanged:
            self._usedFor.setCurrentIndex(self._usedFor.findText(self._tool.usedFor) if self._tool.usedFor is not None else -1)  # TODO: check for change in type that we can't handle without reinstantiating
        if attribsChanged is None or 'isActive' in attribsChanged:
            self._isActive.setChecked(self._tool.isActive)
        if attribsChanged is None or 'romFilepath' in attribsChanged:
            self._romFilepath.filepath = self._tool.romFilepath
        if attribsChanged is None or 'trackerStlFilepath' in attribsChanged:
            self._trackerStlFilepath.filepath = self._tool.trackerStlFilepath
            toRedraw.add('tracker')
        if attribsChanged is None or 'toolStlFilepath' in attribsChanged:
            self._toolStlFilepath.filepath = self._tool.toolStlFilepath
            toRedraw.add('tool')
        if attribsChanged is None or 'filepathsRelToKey' in attribsChanged:
            for wdgt in (self._romFilepath, self._trackerStlFilepath, self._toolStlFilepath):
                wdgt.showRelativePrefix = self._tool.filepathsRelToKey
        if attribsChanged is None or 'toolStlToToolTransf' in attribsChanged:
            self._toolStlToToolTransf.transform = self._tool.toolStlToToolTransf
            toRedraw.add('tool')
        if attribsChanged is None or 'trackerStlToTrackerTransf' in attribsChanged:
            self._trackerStlToTrackerTransf.transform = self._tool.trackerStlToTrackerTransf
            toRedraw.add('tracker')
        if attribsChanged is None or 'toolToTrackerTransf' in attribsChanged:
            self._toolToTrackerTransf.transform = self._tool.toolToTrackerTransf
            toRedraw |= {'tracker', 'tool'}
        if attribsChanged is None or 'toolStlLandmarks' in attribsChanged:
            toRedraw.add('tool')
        if attribsChanged is None or 'trackerStlLandmarks' in attribsChanged:
            toRedraw.add('tracker')

        if attribsChanged is None:
            self._queueRedraw(which='all')
        else:
            self._queueRedraw(which=list(toRedraw))

    def close(self):
        self._isClosed = True
        self._stopRedrawLoop()
        if not self.finishedAsyncInit.is_set():
            self._asyncInitTask.cancel()
        self._tool.sigItemChanged.disconnect(self._onToolChanged)
        # detach from parent layout up front; subsequent remove_actor calls would otherwise
        # spin processEvents, which can re-layout the dying widget tree.
        # hide before setParent(None) so the dying widget can't briefly surface as a top-level window.
        self._wdgt.hide()
        self._wdgt.setParent(None)
        with self._toolSpacePlotter.allowNonblockingCalls():
            while self._toolSpaceActors:
                _, actor = self._toolSpaceActors.popitem()
                self._toolSpacePlotter.remove_actor(actor)
        with self._trackerSpacePlotter.allowNonblockingCalls():
            while self._trackerSpaceActors:
                _, actor = self._trackerSpaceActors.popitem()
                self._trackerSpacePlotter.remove_actor(actor)
        self._wdgt.deleteLater()

    @staticmethod
    def _transfToStr(transf: tp.Optional[np.ndarray]) -> str:
        if transf is None:
            return ''
        else:
            return transformToString(transf, precision=6)

    @staticmethod
    def _strToTransf(inputStr: str) -> tp.Optional[np.ndarray]:
        if len(inputStr.strip()) == 0:
            return None
        else:
            return stringToTransform(inputStr)


@attrs.define(kw_only=True)
class CoilToolWidget(ToolWidget):
    _tool: CoilTool

    _calibrateCoilBtn: QtWidgets.QPushButton = attrs.field(init=False)

    _lastCalibratedAtLabel: QtWidgets.QLabel = attrs.field(init=False)

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        self._lastCalibratedAtLabel = QtWidgets.QLabel('')
        self._formLayout.addRow('Last calibrated at', self._lastCalibratedAtLabel)
        self._updateLastCalibratedAt()

        btn = QtWidgets.QPushButton('Calibrate coil with plate...')
        self._calibrateCoilBtn = btn
        self._formLayout.addRow('', btn)
        btn.clicked.connect(lambda _: self._calibrate())

        btn = QtWidgets.QPushButton('Calibrate coil with pointer...')
        btn.setToolTip('Define known points on the coil mesh and point to them with the pointer to calibrate')
        self._formLayout.addRow('', btn)
        btn.clicked.connect(lambda _: self._openCalibrationWithPointerWindow(
            initialTarget=LandmarkAlignmentTarget.TOOL_TO_TRACKER))

    def _updateLastCalibratedAt(self):
        historyTimes = [datetime.strptime(x, '%y%m%d%H%M%S.%f') for x in self._tool.toolToTrackerTransfHistory.keys()]
        if len(historyTimes) == 0:
            self._lastCalibratedAtLabel.setText('Never')
        else:
            lastCalibratedAt = historyTimes[-1]  # assume last in list is most recent
            self._lastCalibratedAtLabel.setText(lastCalibratedAt.strftime('%Y-%m-%d %H:%M:%S'))

    def _calibrate(self):
        self._openCalibrationWindow(CoilCalibrationWithPlateWindow)

    def _onToolChanged(self, toolKey: str, attribsChanged: list[str] | None = None):
        if self._isClosed:
            return
        super()._onToolChanged(toolKey=toolKey, attribsChanged=attribsChanged)
        self._updateLastCalibratedAt()


@attrs.define(kw_only=True)
class PointerToolWidget(ToolWidget):
    _tool: Pointer

    _doShowAlignWithPointerBtn: tp.ClassVar[bool] = False  # pointer can't point to itself

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        btn = QtWidgets.QPushButton('Calibrate pointer by multiple endpoint samples...')
        self._formLayout.addRow('', btn)
        btn.clicked.connect(lambda _: self._calibrateByEndpoint())

        btn = QtWidgets.QPushButton('Calibrate pointer with calibration plate...')
        self._formLayout.addRow('', btn)
        btn.clicked.connect(lambda _: self._calibrateWithPlate())

    def _calibrateWithPlate(self):
        # TODO: add extra arg to specify that pointer will be rotated 90 deg (tangential to calibration plate instead of perpendicular)
        self._openCalibrationWindow(CoilCalibrationWithPlateWindow)

    def _calibrateByEndpoint(self):
        self._openCalibrationWindow(PointerCalibrationWindow)


@attrs.define
class ToolsPanel(MainViewPanel):
    _key: str = 'Tools'
    _icon: QtGui.QIcon = attrs.field(init=False, factory=lambda: getIcon('mdi6.hammer-screwdriver'))
    _trackingStatusWdgt: TrackingStatusWidget = attrs.field(init=False)
    _tblWdgt: ToolsTableWidget = attrs.field(init=False)
    _toolWdgt: tp.Optional[ToolWidget] = attrs.field(init=False, default=None)
    _currentTool: tp.Optional[Tool] = attrs.field(init=False, default=None)
    _selectedToolGroupBox: QtWidgets.QGroupBox = attrs.field(init=False)
    _toolSpacePlotter: DefaultBackgroundPlotter = attrs.field(init=False)
    _trackerSpacePlotter: DefaultBackgroundPlotter = attrs.field(init=False)
    _plottersAsyncInitTask: asyncio.Task = attrs.field(init=False)
    _isUpdatingSelectedTool: bool = attrs.field(init=False, default=False)
    _pendingSelectedToolUpdate: bool = attrs.field(init=False, default=False)
    _wdgts: tp.Dict[str, QtWidgets.QWidget] = attrs.field(init=False, factory=dict)
    _calibrationWindowHooks: dict[str, CalibrationWindowHook] = attrs.field(init=False, factory=dict)

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

    def registerCalibrationWindowHook(self, key: str, hook: CalibrationWindowHook):
        """
        Register a hook to be called with each newly created tool calibration window, before it is shown. Allows
        addons to customize calibration windows (e.g. adding extra controls via
        CoilCalibrationWithPlateWindow.addExtraControlsWidget). Hooks should check the window type and tool being
        calibrated to decide whether to do anything.

        Can be called before the panel is initialized. Only affects windows opened after registration.
        """
        assert key not in self._calibrationWindowHooks
        self._calibrationWindowHooks[key] = hook

    def unregisterCalibrationWindowHook(self, key: str):
        self._calibrationWindowHooks.pop(key)

    def canBeEnabled(self) -> tuple[bool, str | None]:
        if self.session is None:
            return False, 'No session set'
        return True, None

    def _finishInitialization(self):
        super()._finishInitialization()

        self._wdgt.setLayout(QtWidgets.QHBoxLayout())

        sidebar = QtWidgets.QWidget()
        sidebar.setLayout(QtWidgets.QVBoxLayout())
        self._wdgt.layout().addWidget(sidebar)
        self._wdgt.layout().setAlignment(sidebar, QtCore.Qt.AlignLeft)
        sidebar.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.MinimumExpanding)

        self._trackingStatusWdgt = TrackingStatusWidget(session=self.session, hideInactiveTools=False)
        sidebar.layout().addWidget(self._trackingStatusWdgt.wdgt)

        container = QtWidgets.QGroupBox('Tools')
        container.setLayout(QtWidgets.QVBoxLayout())
        sidebar.layout().addWidget(container)

        btnContainer = QtWidgets.QWidget()
        btnContainer.setLayout(QtWidgets.QGridLayout())
        container.layout().addWidget(btnContainer)

        btn = QtWidgets.QPushButton('Import tool settings from file...')
        btn.clicked.connect(self._onImportToolsBtnClicked)
        btnContainer.layout().addWidget(btn, 0, 0, 1, 3)

        btn = QtWidgets.QPushButton('Add')
        btn.clicked.connect(self._onAddBtnClicked)
        btnContainer.layout().addWidget(btn, 1, 0)

        btn = QtWidgets.QPushButton('Duplicate')
        btn.clicked.connect(self._onDuplicateBtnClicked)
        btnContainer.layout().addWidget(btn, 1, 1)

        btn = QtWidgets.QPushButton('Delete')
        btn.clicked.connect(self._onDeleteBtnClicked)
        btnContainer.layout().addWidget(btn, 1, 2)

        self._tblWdgt = ToolsTableWidget(session=self.session)
        self._tblWdgt.sigCurrentItemChanged.connect(lambda *args: self._updateSelectedToolWdgt())
        container.layout().addWidget(self._tblWdgt.wdgt)

        self._selectedToolGroupBox = QtWidgets.QGroupBox('Selected tool')
        self._selectedToolGroupBox.setLayout(QtWidgets.QVBoxLayout())
        self._wdgt.layout().addWidget(self._selectedToolGroupBox)

        plotContainer = QtWidgets.QWidget()
        plotContainer.setLayout(QtWidgets.QHBoxLayout())
        plotContainer.layout().setContentsMargins(0, 0, 0, 0)
        self._selectedToolGroupBox.layout().addWidget(plotContainer)

        self._toolSpacePlotter = DefaultBackgroundPlotter(parent=self._wdgt)
        plotterContainer = QtWidgets.QGroupBox('Tool space')
        plotterContainer.setLayout(QtWidgets.QVBoxLayout())
        plotterContainer.layout().setContentsMargins(0, 0, 0, 0)
        plotterContainer.layout().addWidget(self._toolSpacePlotter)
        plotContainer.layout().addWidget(plotterContainer)

        self._trackerSpacePlotter = DefaultBackgroundPlotter(parent=self._wdgt)
        plotterContainer = QtWidgets.QGroupBox('Tracker space')
        plotterContainer.setLayout(QtWidgets.QVBoxLayout())
        plotterContainer.layout().setContentsMargins(0, 0, 0, 0)
        plotterContainer.layout().addWidget(self._trackerSpacePlotter)
        plotContainer.layout().addWidget(plotterContainer)

        self._plottersAsyncInitTask = asyncCreateTask(self._initializePlotters_async)

        if self.session is not None:
            self._onPanelInitializedAndSessionSet()

        self._updateSelectedToolWdgt()

    async def _initializePlotters_async(self):
        for plotter in (self._toolSpacePlotter, self._trackerSpacePlotter):
            if isinstance(plotter, RemotePlotterProxy):
                await plotter.isReadyEvent.wait()

        for plotter in (self._toolSpacePlotter, self._trackerSpacePlotter):
            with plotter.allowNonblockingCalls():
                plotter.enable_parallel_projection()
                plotter.enable_depth_peeling(4)

    def _onSessionSet(self):
        super()._onSessionSet()

        if any(tool.initialTrackerPose is not None for tool in self.session.tools.values()):
            asyncCreateTask(self._recordInitialToolPoses)

        self._session.tools.sigItemsChanged.connect(self._onToolsChanged)

        if self._hasInitialized:
            self._onPanelInitializedAndSessionSet()

    def _onToolsChanged(self, toolKeys: list[str], changedAttribs: list[str] | None = None):
        if changedAttribs is None \
                or any(x in changedAttribs for x in (
                'initialTrackerPose',
                'initialTrackerPoseRelativeTo')):
            asyncCreateTask(self._recordInitialToolPoses, toolKeys=toolKeys, timestamp=time.time())

    async def _recordInitialToolPoses(self, toolKeys: list[str] | None = None,
                                      timestamp: float | None = None):

        if toolKeys is None:
            toolKeys = self.session.tools.keys()

        if timestamp is None:
            timestamp = time.time()

        positionsClient = ToolPositionsClient()
        for toolKey in toolKeys:
            try:
                tool = self.session.tools[toolKey]
            except KeyError as e:
                # tool presumably removed since task was started
                continue
            if tool.initialTrackerPose is not None:
                logger.info(f'Recording initial tracker pose for {toolKey}: {tool.initialTrackerPose}')
                await positionsClient.recordNewPosition_async(
                    tool.trackerKey,
                    position=TimestampedToolPosition(
                        time=timestamp,
                        transf=tool.initialTrackerPose,
                        relativeTo=tool.initialTrackerPoseRelativeTo
                    ))

    def _onPanelInitializedAndSessionSet(self):
        self._trackingStatusWdgt.session = self.session
        self._tblWdgt.session = self.session
        self._updateSelectedToolWdgt()

    def _onTblCurrentCellChanged(self, key: str):
        self._updateSelectedToolWdgt()

    def _onImportToolsBtnClicked(self, checked: bool):
        newFilepath, _ = QtWidgets.QFileDialog.getOpenFileName(self._wdgt,
                                                               'Select tools file to import',
                                                               os.path.dirname(self.session.filepath),
                                                               'json (*.json);;NaviNIBS (*.navinibs)')

        if len(newFilepath) == 0:
            logger.warning('Import cancelled')
            return

        self._importToolsFromFile(newFilepath=newFilepath)

    def _importToolsFromFile(self, newFilepath: str):
            self.session.mergeFromFile(filepath=newFilepath, sections=['tools'])

            self._tblWdgt.resizeColumnsToContents()  # resize immediately rather than waiting for delayed auto-resize

    def _updateSelectedToolWdgt(self):
        if self._isUpdatingSelectedTool:
            # blocking ZMQ calls inside our update can spin processEvents and re-fire
            # signal handlers that call back into here; coalesce instead of re-entering
            self._pendingSelectedToolUpdate = True
            return
        self._isUpdatingSelectedTool = True
        try:
            while True:
                self._pendingSelectedToolUpdate = False
                self._doUpdateSelectedToolWdgt()
                if not self._pendingSelectedToolUpdate:
                    break
        finally:
            self._isUpdatingSelectedTool = False

    def _doUpdateSelectedToolWdgt(self):
        logger.debug('Updating selected tool widget')
        currentToolKey = self._tblWdgt.currentCollectionItemKey

        if self._toolWdgt is not None:
            assert self._currentTool is not None
            self._currentTool.sigItemChanged.disconnect(self._onCurrentToolChanged)
            self._toolWdgt.close()
            self._toolWdgt = None
            self._currentTool = None

        if currentToolKey is None:
            self._selectedToolGroupBox.setTitle('Selected tool')
            self._selectedToolGroupBox.setVisible(False)
            return

        tool = self.session.tools[currentToolKey]
        self._currentTool = tool
        self._selectedToolGroupBox.setTitle('Selected tool: {}'.format(tool.key))
        self._selectedToolGroupBox.setVisible(True)
        tool.sigItemChanged.connect(self._onCurrentToolChanged)

        if isinstance(tool, CoilTool):
            ToolWidgetCls = CoilToolWidget
        elif isinstance(tool, Pointer):
            ToolWidgetCls = PointerToolWidget
        else:
            ToolWidgetCls = ToolWidget

        toolWdgtWdgt = QtWidgets.QWidget()
        self._selectedToolGroupBox.layout().insertWidget(0, toolWdgtWdgt)
        self._toolWdgt = ToolWidgetCls(
            wdgt=toolWdgtWdgt,
            tool=tool,
            session=self.session,
            toolSpacePlotter=self._toolSpacePlotter,
            trackerSpacePlotter=self._trackerSpacePlotter,
            calibrationWindowHooks=self._calibrationWindowHooks,  # shared by reference
        )

    def _onCurrentToolChanged(self, toolKey: str, attribsChanged: list[str] | None = None):
        if attribsChanged is None or 'key' in attribsChanged:
            assert self._currentTool is not None
            self._selectedToolGroupBox.setTitle('Selected tool: {}'.format(self._currentTool.key))

    def _onAddBtnClicked(self, checked: bool):
        logger.info('Add tool btn clicked')
        self.session.tools.addItemFromDict(dict(key=makeStrUnique('Tool', self.session.tools.keys()), usedFor='coil'))

    def _onDuplicateBtnClicked(self, checked: bool):
        logger.info('Duplicate tool btn clicked')
        toolDict = self._tblWdgt.currentCollectionItem.asDict().copy()
        toolDict['key'] = makeStrUnique(toolDict['key'], self.session.tools.keys())
        self.session.tools.addToolFromDict(toolDict)

    def _onDeleteBtnClicked(self, checked: bool):
        keysToDelete = [key for key in self._tblWdgt.selectedCollectionItemKeys if key is not None]
        if len(keysToDelete) > 0:
            self.session.tools.deleteItems(keysToDelete)











