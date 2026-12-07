"""
Window for aligning a tool's tracker / tool meshes, or calibrating a tool, by pointing with a tracked pointer to
known landmark locations defined on the tool's meshes.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import typing as tp

import attrs
import numpy as np
import pandas as pd
import pyvista as pv
from qtpy import QtWidgets, QtGui, QtCore

from NaviNIBS.Navigator.GUI import toolMeshDefaultKwargs
from NaviNIBS.Navigator.GUI.EditWindows.ToolCalibrationWindow import ToolCalibrationWindow
from NaviNIBS.Navigator.Model.Tools import Tool, CoilTool, Pointer, SubjectTracker
from NaviNIBS.util import makeStrUnique
from NaviNIBS.util.Asyncio import asyncCreateTask, asyncWait
from NaviNIBS.util.ToolLandmarkCalibration import (
    LandmarkAlignmentTarget,
    LandmarkAlignmentMetrics,
    calculateLandmarkResiduals,
    calculatePointerTipInTrackerSpace,
    checkLandmarksDegenerate,
    fitLandmarkAlignment,
    getStlToTrackerTransf,
)
from NaviNIBS.util.Transforms import applyTransform, composeTransform, concatenateTransforms, invertTransform
if tp.TYPE_CHECKING:
    from NaviNIBS.util.pyvista import Actor
from NaviNIBS.util.pyvista import setActorUserTransform, concatenateLineSegments
from NaviNIBS.util.pyvista import DefaultBackgroundPlotter, RemotePlotterProxy


logger = logging.getLogger(__name__)


MeshKey = tp.Literal['tool', 'tracker']


def projectPickOntoMesh(mesh: pv.PolyData,
                        meshToWorldTransf: np.ndarray,
                        cameraPos_world: np.ndarray,
                        pickedPt_world: np.ndarray) -> np.ndarray | None:
    """
    Find where the view ray (from the camera position through a picked point) first intersects the mesh.

    Picked points from the renderer can have an inaccurate depth (e.g. for translucent meshes that don't write to
    the depth buffer), but their screen-space location is still valid, so we ray trace from the camera through the
    picked point to snap the point onto the mesh surface.

    Args:
        mesh: mesh in its own (raw file) coordinates
        meshToWorldTransf: transform from mesh coordinates to the plotter's world coordinates
        cameraPos_world: camera position in world coordinates
        pickedPt_world: picked point in world coordinates

    Returns:
        Intersection point closest to the camera, in **mesh** coordinates, or None if the ray misses the mesh.
    """
    worldToMesh = invertTransform(meshToWorldTransf)
    origin = applyTransform(worldToMesh, np.asarray(cameraPos_world, dtype=np.float64), doCheck=False)
    through = applyTransform(worldToMesh, np.asarray(pickedPt_world, dtype=np.float64), doCheck=False)
    direction = through - origin
    dist = np.linalg.norm(direction)
    if dist == 0:
        return None
    direction /= dist
    # extend ray well past the picked point, since picked depth may be in front of (or behind) the actual surface
    boundsMin = np.asarray(mesh.bounds[0::2])
    boundsMax = np.asarray(mesh.bounds[1::2])
    meshExtent = np.linalg.norm(boundsMax - boundsMin)
    distToFarSideOfMesh = np.linalg.norm((boundsMin + boundsMax) / 2 - origin) + meshExtent
    endPoint = origin + direction * (max(dist, distToFarSideOfMesh) + meshExtent)
    intersectionPoints, _ = mesh.ray_trace(origin=origin, end_point=endPoint, first_point=True)
    intersectionPoints = np.asarray(intersectionPoints, dtype=np.float64)
    if intersectionPoints.size == 0:
        return None
    return intersectionPoints.reshape((-1, 3))[0, :]


@attrs.define
class ToolCalibrationWithPointerWindow(ToolCalibrationWindow):
    """
    Define known landmark points on a tool's tracker or tool mesh, sample the corresponding physical locations
    with the tracked pointer, and fit one of the tool's transforms:

    - ``trackerStlToTrackerTransf``: align tracker mesh with reported tracker pose (visualization only)
    - ``toolToTrackerTransf``: calibrate tool (e.g. coil) using landmarks on the tool mesh
    - ``toolStlToToolTransf``: align tool mesh with tool (visualization only)

    Pointer samples are stored relative to the tool's tracker, so the tool can move during sampling.
    """
    _initialTarget: LandmarkAlignmentTarget | None = None

    _target: LandmarkAlignmentTarget = attrs.field(init=False)
    _samples: dict[MeshKey, dict[str, np.ndarray]] = attrs.field(init=False, factory=lambda: dict(tool=dict(), tracker=dict()))
    """Sampled pointer tip positions in the tool's tracker space, keyed by mesh and then landmark key"""

    _pendingNewTransf: np.ndarray | None = attrs.field(init=False, default=None)
    _pendingTarget: LandmarkAlignmentTarget | None = attrs.field(init=False, default=None)
    _metrics_current: LandmarkAlignmentMetrics | None = attrs.field(init=False, default=None)
    _metrics_pending: LandmarkAlignmentMetrics | None = attrs.field(init=False, default=None)
    _residualsByKey_current: dict[str, float] = attrs.field(init=False, factory=dict)
    _residualsByKey_pending: dict[str, float] = attrs.field(init=False, factory=dict)

    _instructions: QtWidgets.QTextEdit = attrs.field(init=False)
    _targetCombo: QtWidgets.QComboBox = attrs.field(init=False)
    _table: QtWidgets.QTableWidget = attrs.field(init=False)
    _pickBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _repickBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _legendLabel: QtWidgets.QLabel = attrs.field(init=False)
    _confirmPickBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _cancelPickBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _importCsvBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _deleteLandmarkBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _sampleBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _clearSampleBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _clearAllSamplesBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _fitBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _applyBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _discardBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _metricsLabel: QtWidgets.QLabel = attrs.field(init=False)
    _liveDistLabel: QtWidgets.QLabel = attrs.field(init=False)

    _plotter: DefaultBackgroundPlotter = attrs.field(init=False)
    _actors: dict[str, Actor] = attrs.field(init=False, factory=dict)
    _finishedAsyncInit: asyncio.Event = attrs.field(init=False, factory=asyncio.Event)
    _isUpdatingTable: bool = attrs.field(init=False, default=False)
    _isPicking: bool = attrs.field(init=False, default=False)
    _pickedPoint_trackerSpace: np.ndarray | None = attrs.field(init=False, default=None)
    _pickedPoint_stlSpace: np.ndarray | None = attrs.field(init=False, default=None)
    _pickStatusLabel: QtWidgets.QLabel = attrs.field(init=False)
    _pickConfirmEvt: asyncio.Event = attrs.field(init=False, factory=asyncio.Event)
    _pickCancelEvt: asyncio.Event = attrs.field(init=False, factory=asyncio.Event)
    _isClosed: bool = attrs.field(init=False, default=False)
    _needsCameraReset: bool = attrs.field(init=False, default=True)

    _colors: tp.ClassVar[dict[str, str]] = dict(
        meshCurrent='#888888',
        meshPending='#55bb55',
        contextMesh='#bbbbbb',
        landmarks='#3366ff',
        selectedLandmark='#ffcc00',
        samples='#ff8800',
        residualsCurrent='#ff4444',
        residualsPending='#33cc33',
        pointerTip='#ff00ff',
        pointer='#aa66aa',
        picked='#00c8ff',
    )

    _colKeys: tp.ClassVar[tuple[str, ...]] = ('key', 'coord', 'sampled', 'errCurrent', 'errNew')
    _colLabels: tp.ClassVar[tuple[str, ...]] = ('Key', 'Mesh coord', '✓', 'Err cur.', 'Err new')
    _colTooltips: tp.ClassVar[tuple[str, ...]] = (
        'Landmark name (double click to rename)',
        'Landmark coordinate (x, y, z) in raw mesh file space (double click to edit)',
        'Whether landmark has been sampled with pointer',
        'Distance (mm) between landmark and sample using current transform',
        'Distance (mm) between landmark and sample using newly fit transform',
    )

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        self._wdgt.setWindowTitle(f'{self._toolKeyToCalibrate}: align / calibrate with pointer')

        self._target = self._chooseInitialTarget()

        self._wdgt.setLayout(QtWidgets.QVBoxLayout())
        splitter = QtWidgets.QSplitter()
        self._wdgt.layout().addWidget(splitter)

        # region left side
        left = QtWidgets.QWidget()
        left.setLayout(QtWidgets.QVBoxLayout())
        left.layout().setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(left)

        self._instructions = QtWidgets.QTextEdit('')
        self._instructions.setReadOnly(True)
        self._instructions.setMarkdown(inspect.cleandoc("""
            ## Align / calibrate with pointer
            1. Choose what to solve for below.
            2. Define at least 3 (ideally 4+, well spread out, not collinear) landmarks on the mesh, either by
               "Pick new on mesh" (right click or press P over the mesh, then confirm), by importing a CSV of
               coordinates, or by typing coordinates into the table. Use "Re-pick selected" to move an existing
               landmark. Choose distinct physical features that you
               can precisely touch with the pointer tip (e.g. divots, corners, marker bases).
            3. For each landmark, touch the corresponding physical location with the (calibrated) pointer and press
               "Sample with pointer". Both the pointer and this tool must be visible to the camera.
            4. Press "Fit" and check the per-point errors. Large errors at one point suggest a mis-pick or
               mis-sample at that point.
            5. Press "Apply" to save the new transform.
        """))
        self._instructions.setMaximumHeight(220)
        left.layout().addWidget(self._instructions)

        formWdgt = QtWidgets.QWidget()
        formLayout = QtWidgets.QFormLayout(formWdgt)
        formLayout.setContentsMargins(0, 0, 0, 0)
        self._targetCombo = QtWidgets.QComboBox()
        for target in LandmarkAlignmentTarget:
            self._targetCombo.addItem(target.label, target)
        self._updateTargetComboEnabledStates()
        self._targetCombo.setCurrentIndex(list(LandmarkAlignmentTarget).index(self._target))
        self._targetCombo.currentIndexChanged.connect(self._onTargetComboChanged)
        formLayout.addRow('Solve for', self._targetCombo)
        left.layout().addWidget(formWdgt)

        # landmarks
        groupBox = QtWidgets.QGroupBox('Landmarks')
        groupBox.setLayout(QtWidgets.QVBoxLayout())
        left.layout().addWidget(groupBox, stretch=1)

        table = QtWidgets.QTableWidget(0, len(self._colKeys))
        table.setHorizontalHeaderLabels(list(self._colLabels))
        for iCol, tooltip in enumerate(self._colTooltips):
            table.horizontalHeaderItem(iCol).setToolTip(tooltip)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.itemChanged.connect(self._onTableItemChanged)
        table.itemSelectionChanged.connect(self._onTableSelectionChanged)
        groupBox.layout().addWidget(table)
        self._table = table

        btnContainer = QtWidgets.QWidget()
        btnLayout = QtWidgets.QGridLayout(btnContainer)
        btnLayout.setContentsMargins(0, 0, 0, 0)
        groupBox.layout().addWidget(btnContainer)

        self._pickBtn = QtWidgets.QPushButton('Pick new on mesh...')
        self._pickBtn.setToolTip('Add a new landmark by picking a point on the mesh in the 3D view')
        self._pickBtn.clicked.connect(lambda _: self._onPickBtnClicked())
        btnLayout.addWidget(self._pickBtn, 0, 0)

        self._repickBtn = QtWidgets.QPushButton('Re-pick selected...')
        self._repickBtn.setToolTip('Move the selected landmark by picking a new point on the mesh in the 3D view '
                                   '(any pointer sample for the landmark is kept)')
        self._repickBtn.clicked.connect(lambda _: self._onRepickBtnClicked())
        btnLayout.addWidget(self._repickBtn, 0, 1)

        self._confirmPickBtn = QtWidgets.QPushButton('Confirm pick')
        self._confirmPickBtn.clicked.connect(lambda _: self._pickConfirmEvt.set())
        self._confirmPickBtn.setVisible(False)
        btnLayout.addWidget(self._confirmPickBtn, 2, 0)

        self._cancelPickBtn = QtWidgets.QPushButton('Cancel pick')
        self._cancelPickBtn.clicked.connect(lambda _: self._pickCancelEvt.set())
        self._cancelPickBtn.setVisible(False)
        btnLayout.addWidget(self._cancelPickBtn, 2, 1)

        self._importCsvBtn = QtWidgets.QPushButton('Import CSV...')
        self._importCsvBtn.setToolTip('Import landmark coordinates (in mesh file space) from a CSV with columns x, y, z '
                                      'and optionally a name/key/label column')
        self._importCsvBtn.clicked.connect(lambda _: self._onImportCsvClicked())
        btnLayout.addWidget(self._importCsvBtn, 1, 0)

        self._deleteLandmarkBtn = QtWidgets.QPushButton('Delete landmark')
        self._deleteLandmarkBtn.clicked.connect(lambda _: self._onDeleteLandmarkClicked())
        btnLayout.addWidget(self._deleteLandmarkBtn, 1, 1)

        self._pickStatusLabel = QtWidgets.QLabel()
        self._pickStatusLabel.setWordWrap(True)
        self._pickStatusLabel.setVisible(False)
        groupBox.layout().addWidget(self._pickStatusLabel)

        # sampling
        groupBox = QtWidgets.QGroupBox('Sampling')
        groupBox.setLayout(QtWidgets.QHBoxLayout())
        left.layout().addWidget(groupBox)

        self._sampleBtn = QtWidgets.QPushButton('Sample with pointer')
        self._sampleBtn.clicked.connect(lambda _: self.sampleSelectedLandmark())
        groupBox.layout().addWidget(self._sampleBtn)

        self._clearSampleBtn = QtWidgets.QPushButton('Clear sample')
        self._clearSampleBtn.clicked.connect(lambda _: self._onClearSampleClicked())
        groupBox.layout().addWidget(self._clearSampleBtn)

        self._clearAllSamplesBtn = QtWidgets.QPushButton('Clear all samples')
        self._clearAllSamplesBtn.clicked.connect(lambda _: self._onClearAllSamplesClicked())
        groupBox.layout().addWidget(self._clearAllSamplesBtn)

        # fitting
        groupBox = QtWidgets.QGroupBox('Fit')
        groupBox.setLayout(QtWidgets.QVBoxLayout())
        left.layout().addWidget(groupBox)

        btnContainer = QtWidgets.QWidget()
        btnContainer.setLayout(QtWidgets.QHBoxLayout())
        btnContainer.layout().setContentsMargins(0, 0, 0, 0)
        groupBox.layout().addWidget(btnContainer)

        self._fitBtn = QtWidgets.QPushButton('Fit')
        self._fitBtn.clicked.connect(lambda _: self.fit())
        btnContainer.layout().addWidget(self._fitBtn)

        self._applyBtn = QtWidgets.QPushButton('Apply')
        self._applyBtn.clicked.connect(lambda _: self.applyPending())
        btnContainer.layout().addWidget(self._applyBtn)

        self._discardBtn = QtWidgets.QPushButton('Discard fit')
        self._discardBtn.clicked.connect(lambda _: self.discardPending())
        btnContainer.layout().addWidget(self._discardBtn)

        self._metricsLabel = QtWidgets.QLabel()
        self._metricsLabel.setWordWrap(True)
        self._metricsLabel.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        groupBox.layout().addWidget(self._metricsLabel)

        self._liveDistLabel = QtWidgets.QLabel()
        self._liveDistLabel.setToolTip('Distance from live pointer tip to selected landmark (using new transform if '
                                       'available, else current transform)')
        groupBox.layout().addWidget(self._liveDistLabel)
        # endregion

        # region right side
        right = QtWidgets.QWidget()
        right.setLayout(QtWidgets.QVBoxLayout())
        right.layout().setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(right)

        self._plotter = DefaultBackgroundPlotter()
        right.layout().addWidget(self._plotter, stretch=1)

        def swatch(colorKey: str, label: str, symbol: str = '●') -> str:
            return f'<span style="color:{self._colors[colorKey]}">{symbol}</span>&nbsp;{label}'

        self._legendLabel = QtWidgets.QLabel('&nbsp;&nbsp; '.join([
            swatch('meshCurrent', 'mesh (current)', '■'),
            swatch('meshPending', 'mesh (new fit)', '■'),
            swatch('landmarks', 'landmarks'),
            swatch('selectedLandmark', 'selected'),
            swatch('samples', 'pointer samples'),
            swatch('residualsCurrent', 'error (current)', '—'),
            swatch('residualsPending', 'error (new fit)', '—'),
            swatch('pointerTip', 'live pointer tip'),
            swatch('picked', 'picked point'),
        ]))
        self._legendLabel.setWordWrap(True)
        right.layout().addWidget(self._legendLabel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([550, 750])
        # endregion

        self.toolToCalibrate.sigItemChanged.connect(self._onToolChanged)
        self.sigFinished.connect(self._onDialogFinished)

        self._wdgt.resize(QtCore.QSize(1300, 850))

        self._updateTable()
        self._updateMetrics()
        self._updateButtonStates()

        asyncCreateTask(self._finishInitialization_async)

    async def _finishInitialization_async(self):
        if isinstance(self._plotter, RemotePlotterProxy):
            await self._plotter.isReadyEvent.wait()

        if self._isClosed:
            return

        self._finishedAsyncInit.set()
        self._redrawMeshes()
        self._redrawPoints()
        self._onLatestPositionsChanged()

    # region properties / helpers

    @property
    def target(self) -> LandmarkAlignmentTarget:
        return self._target

    @target.setter
    def target(self, newTarget: LandmarkAlignmentTarget):
        if newTarget is self._target:
            return
        if not self._isTargetAvailable(newTarget):
            raise ValueError(f'Target {newTarget} not available for tool {self._toolKeyToCalibrate}')
        self._targetCombo.setCurrentIndex(list(LandmarkAlignmentTarget).index(newTarget))
        # (combo change handler applies change)

    @property
    def meshKey(self) -> MeshKey:
        return self._target.meshKey

    @property
    def pendingNewTransf(self) -> np.ndarray | None:
        return self._pendingNewTransf

    @property
    def samples(self) -> dict[str, np.ndarray]:
        """Samples (in tracker space) for current target's mesh"""
        return dict(self._samples[self.meshKey])

    @property
    def landmarks(self) -> dict[str, np.ndarray]:
        return self.toolToCalibrate.getStlLandmarks(self.meshKey)

    @property
    def metricsCurrent(self) -> LandmarkAlignmentMetrics | None:
        return self._metrics_current

    @property
    def metricsPending(self) -> LandmarkAlignmentMetrics | None:
        return self._metrics_pending

    def _getMesh(self, meshKey: MeshKey) -> pv.PolyData | None:
        tool = self.toolToCalibrate
        try:
            return tool.toolSurf if meshKey == 'tool' else tool.trackerSurf
        except FileNotFoundError:
            logger.error(f'{meshKey} mesh file not found for tool {tool.key}')
            return None

    def _isTargetAvailable(self, target: LandmarkAlignmentTarget) -> bool:
        tool = self.toolToCalibrate
        if isinstance(tool, Pointer):
            return False
        if target is LandmarkAlignmentTarget.TOOL_TO_TRACKER and isinstance(tool, SubjectTracker):
            return False  # subject tracker toolToTracker is always identity
        if target.meshKey == 'tool':
            return tool.toolStlFilepath is not None
        else:
            return tool.trackerStlFilepath is not None

    def _chooseInitialTarget(self) -> LandmarkAlignmentTarget:
        candidates = []
        if self._initialTarget is not None:
            candidates.append(self._initialTarget)
        if isinstance(self.toolToCalibrate, CoilTool):
            candidates.append(LandmarkAlignmentTarget.TOOL_TO_TRACKER)
        candidates.extend([LandmarkAlignmentTarget.TRACKER_STL_TO_TRACKER,
                           LandmarkAlignmentTarget.TOOL_TO_TRACKER,
                           LandmarkAlignmentTarget.TOOL_STL_TO_TOOL])
        for candidate in candidates:
            if self._isTargetAvailable(candidate):
                return candidate
        # nothing available; just return first candidate, controls will be mostly disabled
        return candidates[0]

    def _updateTargetComboEnabledStates(self):
        model = self._targetCombo.model()
        for iTarget, target in enumerate(LandmarkAlignmentTarget):
            item = model.item(iTarget)
            if item is not None:
                item.setEnabled(self._isTargetAvailable(target))

    def _getPointer(self) -> Pointer | None:
        try:
            pointer = self._session.tools.pointer
        except ValueError as e:
            logger.warning(str(e))
            return None
        if pointer is not None and pointer.key == self._toolKeyToCalibrate:
            return None
        return pointer

    def _getTrackerToCameraTransf(self) -> np.ndarray | None:
        tool = self.toolToCalibrate
        if not tool.isActive:
            return None
        return self._positionsClient.getLatestTransf(tool.trackerKey, None)

    def getPointerTip_trackerSpace(self) -> np.ndarray | None:
        """
        Current pointer tip position in the tool's tracker space, or None if not available
        """
        pointer = self._getPointer()
        if pointer is None:
            return None
        pointerTrackerToCamera = self._positionsClient.getLatestTransf(pointer.trackerKey, None)
        trackerToCamera = self._getTrackerToCameraTransf()
        if pointerTrackerToCamera is None or trackerToCamera is None:
            return None
        return calculatePointerTipInTrackerSpace(pointer.toolToTrackerTransf, pointerTrackerToCamera, trackerToCamera)

    def _getSelectedLandmarkKey(self) -> str | None:
        rows = self._table.selectionModel().selectedRows()
        if len(rows) == 0:
            return None
        item = self._table.item(rows[0].row(), 0)
        if item is None:
            return None
        return item.data(QtCore.Qt.UserRole)

    def selectLandmark(self, key: str | None):
        if key is None:
            self._table.clearSelection()
            return
        for iRow in range(self._table.rowCount()):
            item = self._table.item(iRow, 0)
            if item is not None and item.data(QtCore.Qt.UserRole) == key:
                self._table.selectRow(iRow)
                return
        raise KeyError(key)

    def _getMatchedPoints(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        landmarks = self.landmarks
        samples = self._samples[self.meshKey]
        keys = [key for key in landmarks if key in samples]
        stlPts = np.asarray([landmarks[key] for key in keys]).reshape((-1, 3))
        sampledPts = np.asarray([samples[key] for key in keys]).reshape((-1, 3))
        return keys, stlPts, sampledPts

    # endregion

    # region landmark definition

    def addLandmark(self, coord_stlSpace: np.ndarray, key: str | None = None) -> str:
        existing = self.landmarks.keys()
        if key is None:
            key = makeStrUnique(f'P{len(existing) + 1}', existing, delimiter='_')
        elif key in existing:
            key = makeStrUnique(key, existing)
        self.toolToCalibrate.setStlLandmark(self.meshKey, key, coord_stlSpace)
        self.selectLandmark(key)
        return key

    def _onPickBtnClicked(self):
        asyncCreateTask(self.pickLandmarkInteractive)

    def _onRepickBtnClicked(self):
        key = self._getSelectedLandmarkKey()
        if key is None:
            return
        asyncCreateTask(self.pickLandmarkInteractive, key)

    async def pickLandmarkInteractive(self, editKey: str | None = None):
        """
        Interactively pick a point on the target mesh, then either add it as a new landmark (if ``editKey`` is None)
        or move existing landmark ``editKey`` to it.
        """
        await self._finishedAsyncInit.wait()

        meshActor = self._actors.get('targetMesh_current', None)
        if meshActor is None:
            logger.warning('No mesh available to pick on')
            return

        if editKey is not None and editKey not in self.landmarks:
            raise KeyError(editKey)

        self._isPicking = True
        self._pickedPoint_trackerSpace = None
        self._pickConfirmEvt.clear()
        self._pickCancelEvt.clear()
        self._pickBtn.setVisible(False)
        self._repickBtn.setVisible(False)
        self._confirmPickBtn.setVisible(True)
        self._confirmPickBtn.setEnabled(False)
        self._cancelPickBtn.setVisible(True)
        self._updateButtonStates()

        mesh = self._getMesh(self.meshKey)
        stlToTracker = getStlToTrackerTransf(self._target, self.toolToCalibrate)
        self._pickedPoint_stlSpace = None

        def onPointPicked(newPt):
            if not self._isPicking:
                return
            newPt = np.asarray(newPt, dtype=np.float64).reshape((3,))
            cameraPos = np.asarray(self._plotter.camera.position, dtype=np.float64)
            coord_stl = projectPickOntoMesh(mesh, stlToTracker, cameraPos, newPt)
            if coord_stl is None:
                logger.info(f'Picked point {newPt} did not project onto mesh, ignoring')
                self._pickStatusLabel.setText('Pick missed the mesh; try again')
                return
            self._pickedPoint_stlSpace = coord_stl
            self._pickedPoint_trackerSpace = applyTransform(stlToTracker, coord_stl, doCheck=False)
            logger.info(f'Picked point {newPt} (tracker space), projected onto mesh at '
                        f'{self._pickedPoint_trackerSpace} (tracker space), {coord_stl} ({self.meshKey} mesh space)')
            self._pickStatusLabel.setText(statusPrefix + 'Picked ' + ', '.join(f'{v:.1f}' for v in coord_stl)
                                          + ' (mesh space). Pick again to adjust, or confirm.')
            self._confirmPickBtn.setEnabled(True)
            self._drawPickedPoint()

        statusPrefix = '' if editKey is None else f'Re-picking {editKey}: '
        self._pickStatusLabel.setText(statusPrefix + 'Right click (or press P) over the mesh to place landmark')
        self._pickStatusLabel.setVisible(True)

        pendingActor = self._actors.get('targetMesh_pending', None)
        with self._plotter.allowNonblockingCalls():
            self._plotter.disable_picking()
            if pendingActor is not None:
                pendingActor.SetVisibility(False)
            self._plotter.pickable_actors = [meshActor]
            self._plotter.enable_point_picking(
                callback=onPointPicked,
                show_message='Right click (or press P) on mesh to place landmark',
                show_point=False,
                pickable_window=False,
                picker='hardware',
                tolerance=0.1,
            )
            self._plotter.render()

        try:
            await asyncWait([self._pickConfirmEvt.wait(), self._pickCancelEvt.wait()],
                            return_when=asyncio.FIRST_COMPLETED)
        finally:
            self._isPicking = False
            if not self._isClosed:
                with self._plotter.allowNonblockingCalls():
                    self._plotter.disable_picking()
                    self._plotter.pickable_actors = []
                    if pendingActor is not None:
                        pendingActor.SetVisibility(True)
                    self._removeActor('pickedPoint')
                    self._plotter.render()
                self._pickBtn.setVisible(True)
                self._repickBtn.setVisible(True)
                self._confirmPickBtn.setVisible(False)
                self._cancelPickBtn.setVisible(False)
                self._pickStatusLabel.setVisible(False)
                self._updateButtonStates()

        if self._pickConfirmEvt.is_set() and self._pickedPoint_stlSpace is not None:
            coord_stl = self._pickedPoint_stlSpace
            if editKey is None:
                key = self.addLandmark(coord_stl)
                logger.info(f'Added landmark {key} at {coord_stl} ({self.meshKey} mesh space)')
            elif editKey in self.landmarks:
                self.toolToCalibrate.setStlLandmark(self.meshKey, editKey, coord_stl)
                self.selectLandmark(editKey)
                logger.info(f'Moved landmark {editKey} to {coord_stl} ({self.meshKey} mesh space)')
            else:
                logger.warning(f'Landmark {editKey} was removed during picking; not applying re-pick')
        else:
            logger.info('Landmark picking cancelled')

    def _drawPickedPoint(self):
        if self._pickedPoint_trackerSpace is None:
            self._removeActor('pickedPoint')
            return
        self._removeActor('pickedPoint')
        self._actors['pickedPoint'] = self._plotter.add_points(
            self._pickedPoint_trackerSpace.reshape((1, 3)),
            name='pickedPoint',
            color=self._colors['picked'],
            point_size=18,
            render_points_as_spheres=True,
            reset_camera=False,
            pickable=False,
            render=False,
        )
        self._plotter.render()

    def _onImportCsvClicked(self):
        filepath, _ = QtWidgets.QFileDialog.getOpenFileName(
            self._wdgt, 'Import landmark coordinates', '', 'CSV (*.csv);;All files (*)')
        if not filepath:
            return
        try:
            newLandmarks = self.loadLandmarksFromCsv(filepath)
        except Exception as e:
            logger.error(f'Failed to import landmarks from {filepath}: {e}')
            QtWidgets.QMessageBox.warning(self._wdgt, 'Import failed', f'Failed to import landmarks:\n{e}')
            return

        existing = self.landmarks
        if len(existing) > 0:
            ret = QtWidgets.QMessageBox.question(
                self._wdgt, 'Import landmarks',
                f'{len(existing)} landmark(s) already defined. Replace them (Yes) or append (No)?',
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.No)
            if ret == QtWidgets.QMessageBox.Cancel:
                return
            doReplace = ret == QtWidgets.QMessageBox.Yes
        else:
            doReplace = True

        self.importLandmarks(newLandmarks, doReplace=doReplace)

    @staticmethod
    def loadLandmarksFromCsv(filepath: str) -> dict[str, np.ndarray]:
        df = pd.read_csv(filepath)
        lowerCols = {col.strip().lower(): col for col in df.columns}
        if all(c in lowerCols for c in ('x', 'y', 'z')):
            coords = df[[lowerCols['x'], lowerCols['y'], lowerCols['z']]].to_numpy(dtype=np.float64)
        else:
            numericCols = df.select_dtypes(include='number').columns
            if len(numericCols) < 3:
                raise ValueError('Expected columns x, y, z (or at least 3 numeric columns)')
            coords = df[numericCols[:3]].to_numpy(dtype=np.float64)

        nameCol = None
        for candidate in ('name', 'key', 'label', 'marker'):
            if candidate in lowerCols:
                nameCol = lowerCols[candidate]
                break

        landmarks = {}
        for iRow in range(coords.shape[0]):
            if nameCol is not None and not pd.isna(df[nameCol].iloc[iRow]):
                key = str(df[nameCol].iloc[iRow])
            else:
                key = f'M{iRow + 1}'
            key = makeStrUnique(key, landmarks.keys())
            landmarks[key] = coords[iRow, :]
        return landmarks

    def importLandmarks(self, newLandmarks: dict[str, np.ndarray], doReplace: bool = True):
        if doReplace:
            combined = dict(newLandmarks)
        else:
            combined = self.landmarks
            for key, coord in newLandmarks.items():
                combined[makeStrUnique(key, combined.keys())] = coord
        self.toolToCalibrate.setStlLandmarks(self.meshKey, combined)

    def _onDeleteLandmarkClicked(self):
        key = self._getSelectedLandmarkKey()
        if key is None:
            return
        self.toolToCalibrate.deleteStlLandmark(self.meshKey, key)

    # endregion

    # region sampling

    def sampleSelectedLandmark(self) -> bool:
        key = self._getSelectedLandmarkKey()
        if key is None:
            logger.warning('No landmark selected to sample')
            return False
        tip = self.getPointerTip_trackerSpace()
        if tip is None:
            logger.warning('Pointer and/or tool not tracked, cannot sample')
            return False
        logger.info(f'Sampled landmark {key} at {tip} ({self._toolKeyToCalibrate} tracker space)')
        self._samples[self.meshKey][key] = tip
        self._onSamplesChanged()

        # advance to next row
        iRow = self._table.currentRow()
        if 0 <= iRow < self._table.rowCount() - 1:
            self._table.selectRow(iRow + 1)
        return True

    def _onClearSampleClicked(self):
        key = self._getSelectedLandmarkKey()
        if key is not None and key in self._samples[self.meshKey]:
            del self._samples[self.meshKey][key]
            self._onSamplesChanged()

    def _onClearAllSamplesClicked(self):
        if len(self._samples[self.meshKey]) == 0:
            return
        self._samples[self.meshKey].clear()
        self._onSamplesChanged()

    def _onSamplesChanged(self):
        self._updateMetrics()
        self._updateTable()
        self._updateButtonStates()
        self._redrawPoints()

    # endregion

    # region fitting

    def fit(self) -> np.ndarray | None:
        keys, stlPts, sampledPts = self._getMatchedPoints()
        if len(keys) < 3 or checkLandmarksDegenerate(stlPts):
            logger.warning('Insufficient (or degenerate) sampled landmarks for fit')
            return None
        self._pendingNewTransf = fitLandmarkAlignment(self._target, self.toolToCalibrate, stlPts, sampledPts)
        self._pendingTarget = self._target
        logger.info(f'Fit {self._target.transfAttr} for {self._toolKeyToCalibrate} from {len(keys)} landmarks: '
                    f'{self._pendingNewTransf}')
        self._onPendingChanged()
        if self._metrics_pending is not None:
            logger.info(f'Fit metrics: {self._metrics_pending.summaryStr()}')
        return self._pendingNewTransf

    def applyPending(self):
        if self._pendingNewTransf is None:
            return
        assert self._pendingTarget is not None
        newTransf = self._pendingNewTransf
        target = self._pendingTarget
        self._pendingNewTransf = None
        self._pendingTarget = None
        logger.info(f'Applying {target.transfAttr} for {self._toolKeyToCalibrate}: {newTransf}'
                    + (f' ({self._metrics_pending.summaryStr()})' if self._metrics_pending is not None else ''))
        setattr(self.toolToCalibrate, target.transfAttr, newTransf)
        # tool change handler will update visuals, but make sure pending-related state is updated even if
        # no change was detected
        self._onPendingChanged()

    def discardPending(self):
        if self._pendingNewTransf is None:
            return
        logger.info('Discarding pending fit')
        self._pendingNewTransf = None
        self._pendingTarget = None
        self._onPendingChanged()

    def _onPendingChanged(self):
        self._updateMetrics()
        self._updateTable()
        self._updateButtonStates()
        self._redrawMeshes()
        self._redrawPoints()

    def _resolvePendingBeforeDiscarding(self, reason: str) -> bool:
        """
        If there is an unapplied fit, ask user whether to apply or discard it.
        Returns False if user cancelled.
        """
        if self._pendingNewTransf is None:
            return True
        ret = QtWidgets.QMessageBox.question(
            self._wdgt, 'Unapplied transform',
            f'A new {self._pendingTarget.transfAttr} has been fit but not applied. {reason}\n\n'
            f'Apply the new transform?',
            QtWidgets.QMessageBox.Apply | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel)
        if ret == QtWidgets.QMessageBox.Apply:
            self.applyPending()
            return True
        elif ret == QtWidgets.QMessageBox.Discard:
            self.discardPending()
            return True
        else:
            return False

    def _confirmClose(self, result: int) -> bool:
        return self._resolvePendingBeforeDiscarding('Closing the window will otherwise discard it.')

    # endregion

    # region change handlers

    def _onTargetComboChanged(self, index: int):
        newTarget = self._targetCombo.itemData(index)
        if newTarget is self._target:
            return
        if not self._resolvePendingBeforeDiscarding('Changing what to solve for will otherwise discard it.'):
            # revert combo
            with QtCore.QSignalBlocker(self._targetCombo):
                self._targetCombo.setCurrentIndex(list(LandmarkAlignmentTarget).index(self._target))
            return
        prevMeshKey = self.meshKey
        self._target = newTarget
        logger.info(f'Changed calibration target to {newTarget}')
        self._metrics_current = None
        self._updateTable()
        self._updateMetrics()
        self._updateButtonStates()
        self._needsCameraReset = prevMeshKey != self.meshKey
        self._redrawMeshes()
        self._redrawPoints()

    def _onToolChanged(self, toolKey: str, attribsChanged: list[str] | None = None):
        if self._isClosed:
            return

        landmarkAttr = f'{self.meshKey}StlLandmarks'
        if attribsChanged is None or landmarkAttr in attribsChanged:
            # drop samples for deleted landmarks
            # (note: samples are kept if a landmark's mesh coordinate is edited, since the sample corresponds to
            # the physical location, and the edit may just be correcting the mesh location of the same point)
            for meshKey in ('tool', 'tracker'):
                meshLandmarks = self.toolToCalibrate.getStlLandmarks(meshKey)
                for key in list(self._samples[meshKey].keys()):
                    if key not in meshLandmarks:
                        del self._samples[meshKey][key]
            if self._pendingNewTransf is not None and self._pendingTarget.meshKey == self.meshKey:
                logger.info('Landmarks changed, discarding pending fit')
                self._pendingNewTransf = None
                self._pendingTarget = None
            self._updateTable()
            self._updateMetrics()
            self._updateButtonStates()
            self._redrawPoints()
            self._redrawMeshes()  # in case pending fit was discarded

        transfAttrs = {'toolToTrackerTransf', 'toolStlToToolTransf', 'trackerStlToTrackerTransf',
                       'toolStlFilepath', 'trackerStlFilepath'}
        if attribsChanged is None or len(transfAttrs & set(attribsChanged)) > 0:
            self._updateTargetComboEnabledStates()
            self._updateMetrics()
            self._updateTable()
            self._updateButtonStates()
            self._redrawMeshes()
            self._redrawPoints()

    def _onTableSelectionChanged(self):
        self._updateButtonStates()
        self._redrawPoints(onlySelection=True)
        self._updateLiveDist()

    def _onTableItemChanged(self, item: QtWidgets.QTableWidgetItem):
        if self._isUpdatingTable:
            return
        iRow = item.row()
        keyItem = self._table.item(iRow, 0)
        if keyItem is None:
            return
        oldKey = keyItem.data(QtCore.Qt.UserRole)
        colKey = self._colKeys[item.column()]
        if colKey == 'key':
            newKey = item.text().strip()
            if len(newKey) == 0 or newKey == oldKey:
                self._updateTable()
                return
            if newKey in self.landmarks:
                QtWidgets.QMessageBox.warning(self._wdgt, 'Rename landmark', f'Landmark {newKey} already exists')
                self._updateTable()
                return
            # move sample along with renamed landmark
            samples = self._samples[self.meshKey]
            if oldKey in samples:
                samples[newKey] = samples.pop(oldKey)
            self.toolToCalibrate.renameStlLandmark(self.meshKey, oldKey, newKey)
            self.selectLandmark(newKey)
        elif colKey == 'coord':
            try:
                coord = np.asarray([float(x) for x in item.text().replace(';', ',').split(',')])
                if coord.shape != (3,):
                    raise ValueError('Expected 3 values')
            except ValueError as e:
                logger.warning(f'Invalid coordinate {item.text()!r}: {e}')
                self._updateTable()
                return
            self.toolToCalibrate.setStlLandmark(self.meshKey, oldKey, coord)
        else:
            self._updateTable()

    def _onLatestPositionsChanged(self):
        super()._onLatestPositionsChanged()
        if self._isClosed:
            return
        self._updateButtonStates()
        self._updateLiveDist()
        self._redrawPointer()

    def _onDialogFinished(self, wasAccepted: bool):
        self._isClosed = True
        self._pickCancelEvt.set()
        self.toolToCalibrate.sigItemChanged.disconnect(self._onToolChanged)
        self._plotter.close()

    # endregion

    # region GUI updates

    def _updateMetrics(self):
        keys, stlPts, sampledPts = self._getMatchedPoints()
        tool = self.toolToCalibrate
        if len(keys) > 0:
            self._metrics_current = calculateLandmarkResiduals(self._target, tool, stlPts, sampledPts)
            self._residualsByKey_current = dict(zip(keys, self._metrics_current.residuals))
        else:
            self._metrics_current = None
            self._residualsByKey_current = dict()

        if self._pendingNewTransf is not None and len(keys) > 0:
            assert self._pendingTarget is self._target
            self._metrics_pending = calculateLandmarkResiduals(self._target, tool, stlPts, sampledPts,
                                                               candidateTransf=self._pendingNewTransf)
            self._residualsByKey_pending = dict(zip(keys, self._metrics_pending.residuals))
        else:
            self._metrics_pending = None
            self._residualsByKey_pending = dict()

        nLandmarks = len(self.landmarks)
        lines = [f'{len(keys)} of {nLandmarks} landmarks sampled.']
        if len(keys) >= 3 and checkLandmarksDegenerate(stlPts):
            lines.append('<b>Sampled landmarks are (nearly) collinear; add more spread-out points.</b>')
        if self._metrics_current is not None:
            lines.append(f'<b>Current transform:</b> {self._metrics_current.summaryStr()}')
        if self._metrics_pending is not None:
            lines.append(f'<b>New transform:</b> {self._metrics_pending.summaryStr()}')
            if self._metrics_pending.numPoints == 3:
                lines.append('Note: with only 3 points, residuals are not a reliable indicator of accuracy.')
        self._metricsLabel.setText('<br>'.join(lines))

    def _updateTable(self):
        landmarks = self.landmarks
        samples = self._samples[self.meshKey]
        selectedKey = self._getSelectedLandmarkKey()

        self._isUpdatingTable = True
        try:
            with QtCore.QSignalBlocker(self._table.selectionModel()):
                self._table.setRowCount(len(landmarks))
                for iRow, (key, coord) in enumerate(landmarks.items()):
                    vals = dict(
                        key=key,
                        coord=', '.join(f'{v:.1f}' for v in coord),
                        sampled='✓' if key in samples else '',
                        errCurrent=f'{self._residualsByKey_current[key]:.2f}' if key in self._residualsByKey_current else '',
                        errNew=f'{self._residualsByKey_pending[key]:.2f}' if key in self._residualsByKey_pending else '',
                    )
                    for iCol, colKey in enumerate(self._colKeys):
                        item = QtWidgets.QTableWidgetItem(vals[colKey])
                        flags = QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEnabled
                        if colKey in ('key', 'coord'):
                            flags |= QtCore.Qt.ItemIsEditable
                        item.setFlags(flags)
                        if colKey == 'key':
                            item.setData(QtCore.Qt.UserRole, key)
                        if colKey in ('sampled', 'errCurrent', 'errNew'):
                            item.setTextAlignment(QtCore.Qt.AlignCenter)
                        self._table.setItem(iRow, iCol, item)
                if selectedKey is not None and selectedKey in landmarks:
                    self._table.selectRow(list(landmarks.keys()).index(selectedKey))
        finally:
            self._isUpdatingTable = False

        if self._getSelectedLandmarkKey() is None and len(landmarks) > 0:
            self._table.selectRow(0)

    def _updateButtonStates(self):
        targetAvailable = self._isTargetAvailable(self._target)
        selectedKey = self._getSelectedLandmarkKey()
        isPicking = self._isPicking

        self._targetCombo.setEnabled(not isPicking)
        self._pickBtn.setEnabled(targetAvailable and not isPicking and self._finishedAsyncInit.is_set())
        self._importCsvBtn.setEnabled(targetAvailable and not isPicking)
        self._deleteLandmarkBtn.setEnabled(selectedKey is not None and not isPicking)
        self._repickBtn.setEnabled(targetAvailable and selectedKey is not None and not isPicking
                                   and self._finishedAsyncInit.is_set())

        canSample = selectedKey is not None and self.getPointerTip_trackerSpace() is not None
        self._sampleBtn.setEnabled(canSample and not isPicking)
        self._clearSampleBtn.setEnabled(selectedKey is not None and selectedKey in self._samples[self.meshKey])
        self._clearAllSamplesBtn.setEnabled(len(self._samples[self.meshKey]) > 0)

        keys, stlPts, _ = self._getMatchedPoints()
        self._fitBtn.setEnabled(targetAvailable and len(keys) >= 3 and not checkLandmarksDegenerate(stlPts))
        self._applyBtn.setEnabled(self._pendingNewTransf is not None)
        self._discardBtn.setEnabled(self._pendingNewTransf is not None)

        if self._getPointer() is None:
            self._sampleBtn.setToolTip('No active pointer tool')
        else:
            self._sampleBtn.setToolTip('Record pointer tip position for selected landmark '
                                       '(pointer and this tool must both be tracked)')

    def _updateLiveDist(self):
        key = self._getSelectedLandmarkKey()
        if key is None:
            self._liveDistLabel.setText('Live tip distance to selected landmark: (no landmark selected)')
            return
        tip = self.getPointerTip_trackerSpace()
        if tip is None:
            self._liveDistLabel.setText('Live tip distance to selected landmark: (pointer and/or tool not tracked)')
            return
        landmarks = self.landmarks
        if key not in landmarks:
            return
        stlToTracker = getStlToTrackerTransf(self._target, self.toolToCalibrate, self._pendingNewTransf)
        landmark_tracker = applyTransform(stlToTracker, landmarks[key], doCheck=False)
        dist = np.linalg.norm(tip - landmark_tracker)
        which = 'new' if self._pendingNewTransf is not None else 'current'
        self._liveDistLabel.setText(f'Live tip distance to {key} ({which} transform): {dist:.2f} mm')

    # endregion

    # region rendering

    _pointLabelActorKeys: tp.ClassVar[tuple[str, ...]] = ('landmarks',)

    def _removeActor(self, actorKey: str):
        actor = self._actors.pop(actorKey, None)
        if actor is not None:
            with self._plotter.allowNonblockingCalls():
                if actorKey in self._pointLabelActorKeys:
                    # add_point_labels creates separately named points and labels actors
                    for suffix in ('-points', '-labels'):
                        self._plotter.remove_actor(actorKey + suffix, reset_camera=False, render=False)
                else:
                    self._plotter.remove_actor(actor, reset_camera=False, render=False)

    def _addMeshActor(self, actorKey: str, mesh: pv.PolyData, transf: np.ndarray,
                      color: str | None, opacity: float, pickable: bool):
        self._removeActor(actorKey)
        actor = self._plotter.addMesh(
            mesh=mesh,
            name=actorKey,
            color=color,
            defaultMeshColor=self._colors['meshCurrent'],
            opacity=opacity,
            reset_camera=False,
            pickable=pickable,
            render=False,
            **toolMeshDefaultKwargs
        )
        self._actors[actorKey] = actor
        with self._plotter.allowNonblockingCalls():
            setActorUserTransform(actor, transf)

    def _redrawMeshes(self):
        if not self._finishedAsyncInit.is_set() or self._isClosed:
            return

        tool = self.toolToCalibrate
        target = self._target
        meshKey = target.meshKey
        otherMeshKey: MeshKey = 'tracker' if meshKey == 'tool' else 'tool'

        mesh = self._getMesh(meshKey)
        if mesh is not None and self._isTargetAvailable(target):
            meshColor = tool.toolColor if meshKey == 'tool' else tool.trackerColor
            self._addMeshActor('targetMesh_current', mesh, getStlToTrackerTransf(target, tool),
                               color=meshColor, opacity=0.6, pickable=True)
            if self._pendingNewTransf is not None:
                self._addMeshActor('targetMesh_pending', mesh,
                                   getStlToTrackerTransf(target, tool, self._pendingNewTransf),
                                   color=self._colors['meshPending'], opacity=0.5, pickable=False)
            else:
                self._removeActor('targetMesh_pending')
        else:
            self._removeActor('targetMesh_current')
            self._removeActor('targetMesh_pending')

        # context mesh (other mesh of same tool), drawn with current transforms
        otherMesh = self._getMesh(otherMeshKey)
        otherTransf = None
        if otherMesh is not None:
            if otherMeshKey == 'tracker':
                otherTransf = tool.trackerStlToTrackerTransf
            elif tool.toolToTrackerTransf is not None:
                otherTransf = concatenateTransforms([tool.toolStlToToolTransf, tool.toolToTrackerTransf])
        if otherTransf is not None:
            self._addMeshActor('contextMesh', otherMesh, otherTransf,
                               color=self._colors['contextMesh'], opacity=0.2, pickable=False)
        else:
            self._removeActor('contextMesh')

        if 'axes' not in self._actors:
            self._actors['axes'] = self._plotter.add_axes_marker(
                xlabel='X', ylabel='Y', zlabel='Z',
                label_size=(0.05, 0.05),
                total_length=(20, 20, 20))

        if self._needsCameraReset:
            self._needsCameraReset = False
            with self._plotter.allowNonblockingCalls():
                self._plotter.reset_camera()

        with self._plotter.allowNonblockingCalls():
            self._plotter.render()

    def _redrawPoints(self, onlySelection: bool = False):
        if not self._finishedAsyncInit.is_set() or self._isClosed:
            return

        tool = self.toolToCalibrate
        landmarks = self.landmarks
        samples = self._samples[self.meshKey]
        stlToTracker = getStlToTrackerTransf(self._target, tool)

        selectedKey = self._getSelectedLandmarkKey()
        if selectedKey is not None and selectedKey in landmarks:
            self._removeActor('selectedLandmark')
            self._actors['selectedLandmark'] = self._plotter.add_points(
                applyTransform(stlToTracker, landmarks[selectedKey], doCheck=False).reshape((1, 3)),
                name='selectedLandmark',
                color=self._colors['selectedLandmark'],
                point_size=20,
                opacity=0.7,
                render_points_as_spheres=True,
                reset_camera=False,
                pickable=False,
                render=False,
            )
        else:
            self._removeActor('selectedLandmark')

        if not onlySelection:
            if len(landmarks) > 0:
                pts = applyTransform(stlToTracker, np.asarray(list(landmarks.values())), doCheck=False)
                self._removeActor('landmarks')
                self._actors['landmarks'] = self._plotter.add_point_labels(
                    name='landmarks',
                    points=pts,
                    labels=list(landmarks.keys()),
                    point_color=self._colors['landmarks'],
                    text_color=self._colors['landmarks'],
                    point_size=12,
                    font_size=14,
                    shape=None,
                    always_visible=True,
                    render_points_as_spheres=True,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
            else:
                self._removeActor('landmarks')

            if len(samples) > 0:
                self._removeActor('samples')
                self._actors['samples'] = self._plotter.add_points(
                    np.asarray(list(samples.values())),
                    name='samples',
                    color=self._colors['samples'],
                    point_size=10,
                    render_points_as_spheres=True,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
            else:
                self._removeActor('samples')

            keys, stlPts, sampledPts = self._getMatchedPoints()
            for actorKey, transf, color in (
                    ('residuals_current', stlToTracker, self._colors['residualsCurrent']),
                    ('residuals_pending',
                     None if self._pendingNewTransf is None else
                     getStlToTrackerTransf(self._target, tool, self._pendingNewTransf),
                     self._colors['residualsPending']),
            ):
                self._removeActor(actorKey)
                if transf is None or len(keys) == 0:
                    continue
                mappedPts = applyTransform(transf, stlPts, doCheck=False)
                lines = concatenateLineSegments([pv.lines_from_points(np.vstack([a, b]))
                                                 for a, b in zip(mappedPts, sampledPts)])
                self._actors[actorKey] = self._plotter.addLineSegments(lines, name=actorKey, color=color, width=3)

        with self._plotter.allowNonblockingCalls():
            self._plotter.render()

    def _redrawPointer(self):
        if not self._finishedAsyncInit.is_set() or self._isClosed:
            return

        pointer = self._getPointer()
        trackerToCamera = self._getTrackerToCameraTransf()
        pointerTrackerToCamera = None if pointer is None else self._positionsClient.getLatestTransf(pointer.trackerKey, None)

        if pointer is None or trackerToCamera is None or pointerTrackerToCamera is None:
            for actorKey in ('pointerTip', 'pointerMesh'):
                actor = self._actors.get(actorKey, None)
                if actor is not None:
                    with self._plotter.allowNonblockingCalls():
                        actor.SetVisibility(False)
            with self._plotter.allowNonblockingCalls():
                self._plotter.render()
            return

        pointerToolToTrackerSpace = concatenateTransforms([
            pointer.toolToTrackerTransf,
            pointerTrackerToCamera,
            invertTransform(trackerToCamera)])

        if 'pointerTip' not in self._actors:
            self._actors['pointerTip'] = self._plotter.add_points(
                np.zeros((1, 3)),
                name='pointerTip',
                color=self._colors['pointerTip'],
                point_size=12,
                render_points_as_spheres=True,
                reset_camera=False,
                pickable=False,
                render=False,
            )

        if 'pointerMesh' not in self._actors:
            try:
                pointerMesh = pointer.toolSurf
            except FileNotFoundError:
                pointerMesh = None
            if pointerMesh is not None:
                self._actors['pointerMesh'] = self._plotter.addMesh(
                    mesh=pointerMesh,
                    name='pointerMesh',
                    color=pointer.toolColor,
                    defaultMeshColor=self._colors['pointer'],
                    opacity=0.4,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                    **toolMeshDefaultKwargs
                )

        with self._plotter.allowNonblockingCalls():
            tipActor = self._actors['pointerTip']
            setActorUserTransform(tipActor, pointerToolToTrackerSpace)
            tipActor.SetVisibility(True)
            meshActor = self._actors.get('pointerMesh', None)
            if meshActor is not None:
                setActorUserTransform(meshActor, concatenateTransforms([pointer.toolStlToToolTransf,
                                                                        pointerToolToTrackerSpace]))
                meshActor.SetVisibility(True)
            # make sure pointer isn't hidden by stale clipping range (e.g. if it is far from the tool mesh that
            # camera was originally fit to); otherwise it would only appear after the next camera interaction
            self._plotter.reset_camera_clipping_range()
            self._plotter.render()

    # endregion
