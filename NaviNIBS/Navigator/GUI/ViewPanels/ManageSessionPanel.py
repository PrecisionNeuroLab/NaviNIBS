from __future__ import annotations

import asyncio

import attrs
from datetime import datetime
import logging
import os
import pathlib
import pyqtgraph.dockarea.Container as pgdc
import qtawesome as qta
from qtpy import QtWidgets, QtGui, QtCore
import shutil
import typing as tp
from typing import TYPE_CHECKING

from NaviNIBS import __version__
from NaviNIBS.Navigator.GUI.ViewPanels.MainViewPanelWithDockWidgets import MainViewPanelWithDockWidgets
from NaviNIBS.Navigator.GUI.EditWindows.ImportSessionWindow import ImportSessionWindow
from NaviNIBS.util import exceptionToStr
from NaviNIBS.util.Asyncio import asyncCreateTask
from NaviNIBS.util.GUI.Dock import Dock, DockArea, TContainer
from NaviNIBS.util.GUI.ErrorDialog import raiseErrorDialog
from NaviNIBS.util.GUI.Icons import getIcon
from NaviNIBS.util.GUI.QCollapsibleSection import QCollapsibleSection
from NaviNIBS.util.GUI.QMouseWheelAdjustmentGuard import preventAnnoyingScrollBehaviour
from NaviNIBS.util.Signaler import Signal
from NaviNIBS.Navigator.Model.Session import Session
from NaviNIBS.Navigator.Model.MiscSettings import onTargetThresholdKeys
from NaviNIBS.Navigator.Model.Addons import Addon, installPath as addonBaseInstallPath

if TYPE_CHECKING:
    from NaviNIBS.Navigator.GUI.NavigatorGUI import NavigatorGUI


logger = logging.getLogger(__name__)


@attrs.define(kw_only=True)
class ManageSessionPanel(MainViewPanelWithDockWidgets):
    _navigatorGUI: NavigatorGUI

    _icon: QtGui.QIcon = attrs.field(init=False, factory=lambda: getIcon('mdi6.form-select'))

    _autosavePeriod: float = 60  # in sec

    _inProgressBaseDir: tp.Optional[str] = None
    _rootDockArea: DockArea | None = attrs.field(init=False, default=None) # used for tabSaveBtn
    _newSessionBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _tabSaveBtn: QtWidgets.QPushButton | None = attrs.field(init=False, default=None)
    _importBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _saveBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _saveBtnShowsDirty: bool | None = attrs.field(init=False, default=None)
    _saveShortcut: QtWidgets.QShortcut = attrs.field(init=False)
    _saveToFileBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _saveToDirBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _closeBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _addAddonBtn: QtWidgets.QPushButton = attrs.field(init=False)
    _fileDW: Dock = attrs.field(init=False)
    _fileContainer: QtWidgets.QWidget = attrs.field(init=False)
    _infoDW: Dock = attrs.field(init=False)
    _settingsContainer: QtWidgets.QWidget = attrs.field(init=False)
    _infoContainer: QtWidgets.QWidget = attrs.field(init=False)
    _appearanceContainer: QtWidgets.QWidget = attrs.field(init=False)
    _infoWdgts: tp.Dict[str, QtWidgets.QLineEdit] = attrs.field(init=False, factory=dict)
    _themeDropdown: QtWidgets.QComboBox = attrs.field(init=False)
    _fontSizeField: QtWidgets.QSpinBox = attrs.field(init=False)
    _onTargetSection: QCollapsibleSection = attrs.field(init=False)
    _onTargetFields: dict[tuple[str, int | None], QtWidgets.QDoubleSpinBox] = attrs.field(init=False, factory=dict)
    """
    Keyed by (MiscSettings attribute key, index within tuple value or None for scalar values)
    """
    _importSessionWindow: ImportSessionWindow | None = attrs.field(init=False, default=None)

    _autosaveTask: asyncio.Task = attrs.field(init=False)

    sigAboutToFinishLoadingSession: Signal = attrs.field(init=False, factory=lambda: Signal((Session,)))
    sigLoadedSession: Signal = attrs.field(init=False, factory=lambda: Signal((Session,)))
    sigClosedSession: Signal = attrs.field(init=False, factory=lambda: Signal((Session,)))

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        title = 'File'
        dock = Dock(
            name=self._key + title,
            closable=False,
            title=title,
            affinities=[self._key])
        self._fileDW = dock
        container = QtWidgets.QWidget()
        self._fileContainer = container
        container.setLayout(QtWidgets.QVBoxLayout())
        container.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.MinimumExpanding)
        dock.addWidget(container)
        dock.setStretch(1, 10)
        self._wdgt.addDock(dock, position='left')

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.file-plus'), text='New session')
        self._newSessionBtn = btn
        btn.clicked.connect(lambda checked: self._createNewSession())
        container.layout().addWidget(btn)

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.folder-open'), text='Load session')
        btn.clicked.connect(lambda checked: self.loadSession())
        container.layout().addWidget(btn)

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.folder-plus-outline'), text='Copy from session...')
        btn.clicked.connect(lambda checked: self.importSession())
        container.layout().addWidget(btn)
        self._importBtn = btn

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.file-restore'), text='Recover in-progress session')
        btn.clicked.connect(lambda checked: self._recoverSession())
        container.layout().addWidget(btn)

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.clipboard-file'), text='Clone session')
        btn.clicked.connect(lambda checked: self._cloneSession())
        container.layout().addWidget(btn)

        container.layout().addSpacing(10)

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.content-save'), text='Save session')
        btn.clicked.connect(self._onSaveSessionBtnClicked)
        container.layout().addWidget(btn)
        self._saveBtn = btn

        self._saveShortcut = QtWidgets.QShortcut(QtGui.QKeySequence.Save, self._navigatorGUI._win, None, None, QtCore.Qt.ApplicationShortcut)
        self._saveShortcut.activated.connect(self._onSaveSessionShortcutActivated)

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.content-save-edit-outline'), text='Save session to dir...')
        btn.clicked.connect(lambda checked: self._saveSessionToDir())
        container.layout().addWidget(btn)
        self._saveToDirBtn = btn

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.content-save-edit'), text='Save session to file...')
        btn.clicked.connect(lambda checked: self._saveSessionToFile())
        container.layout().addWidget(btn)
        self._saveToFileBtn = btn

        container.layout().addSpacing(10)

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.file-remove'), text='Close session')
        btn.clicked.connect(lambda checked: self._tryVerifyThenCloseSession())
        container.layout().addWidget(btn)
        self._closeBtn = btn

        container.layout().addSpacing(10)

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.plus'), text='Enable addon')
        btn.clicked.connect(lambda checked: self._addAddon())
        container.layout().addWidget(btn)
        self._addAddonBtn = btn

        container.layout().addStretch()

        title = 'Settings'
        dock = Dock(
            name=self._key + title,
            closable=False,
            title=title,
            affinities=[self._key])
        self._wdgt.addDock(dock, position='right')
        self._infoDW = dock
        container = QtWidgets.QWidget()
        self._settingsContainer = container
        dock.addWidget(container)
        container.setLayout(QtWidgets.QVBoxLayout())

        container = QtWidgets.QGroupBox('Session info')
        self._settingsContainer.layout().addWidget(container)
        container.setLayout(QtWidgets.QFormLayout())
        self._infoContainer = container

        wdgt = QtWidgets.QLineEdit()
        wdgt.setReadOnly(True)
        self._infoWdgts['filepath'] = wdgt
        container.layout().addRow('Session filepath', wdgt)

        wdgt = QtWidgets.QLineEdit()
        wdgt.editingFinished.connect(lambda key='subjectID': self._onInfoTextEdited(key))
        self._infoWdgts['subjectID'] = wdgt
        container.layout().addRow('Subject ID', wdgt)
        # TODO: continue here

        wdgt = QtWidgets.QLineEdit()
        wdgt.editingFinished.connect(lambda key='sessionID': self._onInfoTextEdited(key))
        self._infoWdgts['sessionID'] = wdgt
        container.layout().addRow('Session ID', wdgt)

        container = QtWidgets.QGroupBox('Appearance')
        self._settingsContainer.layout().addWidget(container)
        container.setLayout(QtWidgets.QFormLayout())
        container.layout().setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self._appearanceContainer = container

        wdgt = QtWidgets.QComboBox()
        wdgt.addItems(['Auto', 'Light', 'Dark'])
        wdgt.setCurrentIndex(1)
        wdgt.setMinimumWidth(80)
        wdgt.currentIndexChanged.connect(lambda index: self._onThemeDropdownChanged())
        container.layout().addRow('Theme', wdgt)
        self._themeDropdown = wdgt

        wdgt = QtWidgets.QSpinBox()
        wdgt.setRange(4, 64)
        wdgt.setSingleStep(1)
        wdgt.setMinimumWidth(80)
        wdgt.valueChanged.connect(self._onFontSizeFieldChanged)
        wdgt.clear()
        wdgt.lineEdit().setPlaceholderText('Default')
        container.layout().addRow('Font size', wdgt)
        self._fontSizeField = wdgt

        self._initOnTargetThresholdsSection()

        container = QtWidgets.QGroupBox('About')
        self._settingsContainer.layout().addWidget(container)
        container.setLayout(QtWidgets.QFormLayout())
        container.layout().setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        wdgt = QtWidgets.QLabel(__version__)
        self._infoWdgts['version'] = wdgt
        container.layout().addRow('NaviNIBS version', wdgt)

        wdgt = QtWidgets.QPushButton('Open NaviNIBS documentation')
        wdgt.clicked.connect(lambda *args: QtGui.QDesktopServices.openUrl('https://precisionneurolab.github.io/navinibs-docs/'))
        container.layout().addRow('Help', wdgt)

        self._settingsContainer.layout().addStretch()

        self._updateEnabledWdgts()

        self._autosaveTask = asyncCreateTask(self._autosaveOccasionally)

    def _initOnTargetThresholdsSection(self):
        section = QCollapsibleSection('On-target thresholds', innerWdgt=QtWidgets.QGroupBox(), doStartCollapsed=True)
        self._onTargetSection = section
        self._settingsContainer.layout().addWidget(section.outerWdgt)

        layout = QtWidgets.QGridLayout()
        section.setLayout(layout)

        def addHeaderLabel(text: str, col: int, toolTip: str):
            lbl = QtWidgets.QLabel(text)
            lbl.setToolTip(toolTip)
            lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            font = lbl.font()
            font.setBold(True)
            lbl.setFont(font)
            layout.addWidget(lbl, 0, col)

        addHeaderLabel('On when within', 1,
                       'Coil becomes "on target" once all errors are within these thresholds\n'
                       'for at least the specified minimum time.')
        addHeaderLabel('Off when exceeds', 2,
                       'Coil becomes "off target" once any error exceeds these thresholds\n'
                       'for at least the specified minimum time.')

        def makeSpinBox(key: str, index: int | None, suffix: str, minimum: float, maximum: float,
                        decimals: int = 1, step: float = 0.1) -> QtWidgets.QDoubleSpinBox:
            wdgt = QtWidgets.QDoubleSpinBox()
            preventAnnoyingScrollBehaviour(wdgt)
            wdgt.setDecimals(decimals)
            wdgt.setRange(minimum, maximum)
            wdgt.setSingleStep(step)
            wdgt.setSuffix(suffix)
            wdgt.setKeyboardTracking(False)
            wdgt.setMinimumWidth(70)
            wdgt.valueChanged.connect(lambda *args, key=key: self._onOnTargetFieldChanged(key))
            self._onTargetFields[(key, index)] = wdgt
            return wdgt

        row = 1
        for label, toolTip, onKey, offKey, suffix in (
                ('Target error at coil', 'Horizontal distance between coil and target, at the coil',
                 'isOnTargetWhenDistErrorUnder', 'isOffTargetWhenDistErrorExceeds', ' mm'),
                ('Depth angle error', 'Tilt of coil depth axis relative to target depth axis',
                 'isOnTargetWhenZAngleErrorUnder', 'isOffTargetWhenZAngleErrorExceeds', '°'),
                ('Horiz angle error', 'Rotation of coil handle about depth axis relative to target',
                 'isOnTargetWhenHorizAngleErrorUnder', 'isOffTargetWhenHorizAngleErrorExceeds', '°'),
        ):
            lbl = QtWidgets.QLabel(label)
            lbl.setToolTip(toolTip)
            layout.addWidget(lbl, row, 0)
            layout.addWidget(makeSpinBox(onKey, None, suffix, 0., 180.), row, 1)
            layout.addWidget(makeSpinBox(offKey, None, suffix, 0., 180.), row, 2)
            row += 1

        # depth offset error: on-target uses an asymmetric range, off-target uses an absolute threshold
        lbl = QtWidgets.QLabel('Depth offset error')
        lbl.setToolTip('Distance of coil along depth axis relative to planned position.\n'
                       'Negative values indicate coil is closer to the head than planned.\n'
                       'On-target range can be asymmetric (min to max); off-target threshold applies to absolute value.')
        layout.addWidget(lbl, row, 0)
        rangeWdgt = QtWidgets.QWidget()
        rangeLayout = QtWidgets.QHBoxLayout(rangeWdgt)
        rangeLayout.setContentsMargins(0, 0, 0, 0)
        rangeLayout.addWidget(makeSpinBox('isOnTargetWhenZDistErrorBetween', 0, ' mm', -100., 0.))
        rangeLayout.addWidget(QtWidgets.QLabel('to'))
        rangeLayout.addWidget(makeSpinBox('isOnTargetWhenZDistErrorBetween', 1, ' mm', 0., 100.))
        layout.addWidget(rangeWdgt, row, 1)
        layout.addWidget(makeSpinBox('isOffTargetWhenZDistErrorExceeds', None, ' mm', 0., 100.), row, 2)
        row += 1

        lbl = QtWidgets.QLabel('Min. time')
        lbl.setToolTip('Minimum duration a change in on/off target status must persist before being reported')
        layout.addWidget(lbl, row, 0)
        layout.addWidget(makeSpinBox('isOnTargetMinTime', None, ' s', 0., 60., decimals=2, step=0.05), row, 1)
        layout.addWidget(makeSpinBox('isOffTargetMinTime', None, ' s', 0., 60., decimals=2, step=0.05), row, 2)
        row += 1

        btn = QtWidgets.QPushButton('Reset to defaults')
        btn.clicked.connect(self._onResetOnTargetThresholdsClicked)
        layout.addWidget(btn, row, 0, 1, 3, QtCore.Qt.AlignmentFlag.AlignRight)

    def _onOnTargetFieldChanged(self, key: str):
        if self.session is None:
            return
        if key == 'isOnTargetWhenZDistErrorBetween':
            value = (self._onTargetFields[(key, 0)].value(), self._onTargetFields[(key, 1)].value())
        else:
            value = self._onTargetFields[(key, None)].value()
        setattr(self.session.miscSettings, key, value)

    def _onResetOnTargetThresholdsClicked(self, *args):
        if self.session is None:
            return
        self.session.miscSettings.resetOnTargetThresholdsToDefaults()

    def _updateOnTargetFields(self, whatChanged: tp.Optional[list[str]] = None):
        if self.session is None:
            return
        for (key, index), wdgt in self._onTargetFields.items():
            if whatChanged is not None and key not in whatChanged:
                continue
            value = getattr(self.session.miscSettings, key)
            if index is not None:
                value = value[index]
            with QtCore.QSignalBlocker(wdgt):
                wdgt.setValue(value)

    def addSaveButtonToDockTabStrip(self, dockArea: DockArea):
        # hack in a save button next to root dock area tab strip

        tCnt = dockArea.topContainer
        if not isinstance(tCnt, TContainer):
            # find shallowest TContainer child

            def findTContainer(child) -> tuple[TContainer | None, int | None]:
                if isinstance(child, TContainer):
                    return child, 0

                if not isinstance(child, pgdc.SplitContainer):
                    return None, None

                tCnt = None
                depth = None
                for i in range(child.count()):
                    tCnt_i, depth_i = findTContainer(child.widget(i))
                    if tCnt_i is not None:
                        if depth is None or depth_i < depth:
                            tCnt = tCnt_i
                            depth = depth_i + 1
                return tCnt, depth

            tCnt, _ = findTContainer(tCnt)

        assert isinstance(tCnt, TContainer)

        if self._rootDockArea is not None:
            assert self._rootDockArea is dockArea
            if self._tabSaveBtn is not None:
                try:
                    if self._tabSaveBtn.parent() is tCnt:
                        return  # button already in correct TContainer, nothing to do
                except RuntimeError:
                    pass  # C++ object was deleted; need to re-add
            self._tabSaveBtn = None
        else:
            assert self._tabSaveBtn is None, 'Save button already added to dock tab strip'
            self._rootDockArea = dockArea

        btn = QtWidgets.QPushButton(icon=getIcon('mdi6.content-save'), text='Save')
        btn.clicked.connect(self._onSaveSessionBtnClicked)
        btn.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Minimum)
        self._tabSaveBtn = btn

        tCnt.layout.addWidget(btn, 0, 0)  # other widgets in TContainer already start at column index 1

        # update tCnt.stack to span two columns in grid layout
        tCnt.layout.takeAt(tCnt.layout.indexOf(tCnt.stack))
        tCnt.layout.addWidget(tCnt.stack, 1, 0, 1, 2)

        self._updateEnabledWdgts()
        self._updateSaveBtnStyle()

    def _onSessionSet(self):
        self._updateEnabledWdgts()
        if self.session is not None:
            self.session.sigInfoChanged.connect(self._onSessionInfoChanged)
            self.session.sigDirtyKeysChanged.connect(self._updateSaveBtnStyle)
            self.session.miscSettings.sigAttribsChanged.connect(self._onSessionMiscSettingsChanged)
        self._onSessionInfoChanged()
        self._onSessionMiscSettingsChanged()

    def _onThemeDropdownChanged(self):
        theme = self._themeDropdown.currentText()
        self.session.miscSettings.theme = theme.lower()

    def _onFontSizeFieldChanged(self, *args):
        fontSize = self._fontSizeField.value()
        self.session.miscSettings.mainFontSize = fontSize

    def _getNewInProgressSessionDir(self, suffix: str = '') -> str:
        return os.path.join(self._inProgressBaseDir, 'NaviNIBSSession_' + suffix + datetime.today().strftime('%y%m%d%H%M%S'))

    def _updateEnabledWdgts(self):
        wdgts = [self._saveBtn, self._saveToFileBtn, self._saveToDirBtn,
                 self._importBtn,
                 self._closeBtn, self._addAddonBtn,
                 self._infoContainer,
                 self._appearanceContainer,
                 self._onTargetSection.innerWdgt]
        if self._tabSaveBtn is not None:
            wdgts.append(self._tabSaveBtn)
        for wdgt in wdgts:
            try:
                wdgt.setEnabled(self.session is not None)
            except Exception as e:
                pass  # widget may have been deleted

    def _updateSaveBtnStyle(self):
        isDirty = self.session is not None and len(self.session.dirtyKeys) > 0

        btn = self._saveBtn
        if btn is not None:
            btn.setEnabled(isDirty)

        btn = self._tabSaveBtn
        if btn is None:
            return

        palette = self.wdgt.palette()
        if isDirty:
            fg = palette.color(QtGui.QPalette.Active, QtGui.QPalette.Text).name()
        else:
            fg = palette.color(QtGui.QPalette.Disabled, QtGui.QPalette.Text).name()
        try:
            btn.setStyleSheet(f"""
                    QPushButton {{
                        border: none;
                        color: {fg};
                    }}
                    QPushButton:hover {{background-color: rgba(0, 0, 0, 0.1);}}
                    QPushButton:pressed {{background-color: rgba(0, 0, 0, 0.2);}}
                """)
        except Exception as e:
            # button may have been deleted
            pass

    def _updateLayoutsBeforeSave(self):
        """
        We don't update serialized layouts on autosaves or other frequent GUI updates, but do want to update
        right before a manual session save.
        """
        self._navigatorGUI.saveLayout()

    def _onSaveSessionBtnClicked(self, checked: bool):
        # if 'alt' modifier is pressed during click, then force save all (ignoring dirty flags)
        self._updateLayoutsBeforeSave()
        if QtWidgets.QApplication.keyboardModifiers() == QtCore.Qt.AltModifier:
            self.session.saveToFile(updateDirtyOnly=False)
        else:
            self.session.saveToFile()

    def _onSaveSessionShortcutActivated(self):
        self._updateLayoutsBeforeSave()
        if QtWidgets.QApplication.keyboardModifiers() == QtCore.Qt.AltModifier:
            self.session.saveToFile(updateDirtyOnly=False)
        else:
            self.session.saveToFile()

    def _saveSessionToFile(self, sesFilepath: tp.Optional[str] = None):
        if sesFilepath is None:
            prevFilepath = self.session.filepath
            sesFilepath, _ = QtWidgets.QFileDialog.getSaveFileName(self._wdgt,
                                                                   'Save session to file',
                                                                   prevFilepath,
                                                                   'Session file (*.navinibs)')
            if len(sesFilepath) == 0:
                logger.info('Browse save session file cancelled')
                return
        logger.info('New session filepath: {}'.format(sesFilepath))
        self.session.filepath = sesFilepath
        self._updateLayoutsBeforeSave()
        self.session.saveToFile()

    def _saveSessionToDir(self, sesFilepath: tp.Optional[str] = None):
        if sesFilepath is None:
            prevFilepath = self.session.filepath
            sesFilepath = QtWidgets.QFileDialog.getExistingDirectory(self._wdgt,
                                                                   'Save session to dir',
                                                                   prevFilepath)
            if len(sesFilepath) == 0:
                logger.info('Browse save session dir cancelled')
                return
        logger.info('New session filepath: {}'.format(sesFilepath))
        self.session.filepath = sesFilepath
        self._updateLayoutsBeforeSave()
        self.session.unpackedSessionDir = sesFilepath  # this will trigger copy to new destination
        self.session.saveToFile()

    def _closeSession(self):
        closedSession = self.session
        self.session = None
        self.sigClosedSession.emit(closedSession)

    def _tryVerifyThenCloseSession(self):
        if self.session is not None:
            if self.session.compressedFileIsDirty:
                raise NotImplementedError()  # TODO: prompt user to confirm whether they want to save or discard changes to previous session
                # TODO: close session to trigger clearing of various GUI components
            self._closeSession()

    def _addAddon(self, addonFilepath: str | None = None):
        if addonFilepath is None:
            addonFilepath, _ = QtWidgets.QFileDialog.getOpenFileName(
                self._wdgt,
                'Select addon configuration file',
                addonBaseInstallPath,
                'Addon configuration file (*.json)')
            if len(addonFilepath) == 0:
                logger.info('Browse addon file cancelled')
                return

        logger.info('Selected addon file: {}'.format(addonFilepath))

        addonDict = dict()
        addonDirPath = os.path.dirname(addonFilepath)
        addonDict['addonInstallPath'] = os.path.relpath(addonDirPath, addonBaseInstallPath)

        addon = Addon.fromDict(addonDict)

        self.session.addons.addItem(addon)

        logger.info(f'Added addon {addon.key}')

    def _createNewSession(self, sesFilepath: tp.Optional[str] = None):
        self._tryVerifyThenCloseSession()

        if sesFilepath is None:
            if False:
                raise NotImplementedError()  # TODO: set to location of recent dir if available
                dir = 'todo'
            else:
                dir = str(pathlib.Path.home())


            useFilters = False

            if useFilters:
                sesFilepath, selectedFilter = QtWidgets.QFileDialog.getSaveFileName(self._wdgt,
                                                                    'Create new session file',
                                                                    dir,
                                                                    'Session file (*.navinibs);;Session folder (*)',
                                                                    'Session folder (*)')
            else:
                sesFilepath, selectedFilter = QtWidgets.QFileDialog.getSaveFileName(self._wdgt,
                                                                                    'Create new session file',
                                                                                    dir)

            if len(sesFilepath) == 0:
                logger.info('Browse new session cancelled')
                return

            if useFilters:
                # due to some issue with QFileDialog, if ext filters are specified, then an extension is always
                # appended, even if none was specified and this empty ext matches an existing filter.
                # So strip extension manually if the empty filter was selected.
                # This has the side effect that the .navinibs filter MUST be selected to specify a .navinibs path.
                if selectedFilter == 'Session folder (*)':
                    sesFilepath = os.path.splitext(sesFilepath)[0]

        logger.info('New session filepath: {}'.format(sesFilepath))

        if sesFilepath.endswith('.navinibs'):
            unpackedSessionDir = self._getNewInProgressSessionDir()
        else:
            unpackedSessionDir = sesFilepath
        session = Session.createNew(filepath=sesFilepath, unpackedSessionDir=unpackedSessionDir)
        self.sigAboutToFinishLoadingSession.emit(session)
        self.session = session
        self.sigLoadedSession.emit(self.session)

    def _loadSession(self, sesFilepath: str, unpackedSessionSuffix: str = '') -> Session | None:
        if sesFilepath is None:
            if self.session is not None:
                dir = os.path.dirname(self.session.filepath)
            else:
                if False:
                    raise NotImplementedError()  # TODO: set to location of recent dir if available
                    dir = 'todo'
                else:
                    dir = str(pathlib.Path.home())
            sesFilepath, _ = QtWidgets.QFileDialog.getOpenFileName(self._wdgt,
                                                                   'Choose session to load', dir,
                                                                   'Session files (*.navinibs *.json);;Session file (*.navinibs);;Config file (*.json)')
            if len(sesFilepath) == 0:
                logger.info('Browse existing session cancelled')
                return None

        sesFilepath = os.path.normpath(sesFilepath)

        logger.info('Load session filepath: {}'.format(sesFilepath))

        if sesFilepath.endswith('.json'):
            # assume this is a config file inside a larger session dir
            sesFilepath = os.path.dirname(sesFilepath)

        try:
            if os.path.isdir(sesFilepath):
                # treat as already-unpacked session dir
                session = Session.loadFromFolder(folderpath=sesFilepath)
            else:
                # treat as compressed file
                assert os.path.isfile(sesFilepath)
                session = Session.loadFromFile(filepath=sesFilepath, unpackedSessionDir=self._getNewInProgressSessionDir(suffix=unpackedSessionSuffix))
        except Exception as e:
            raiseErrorDialog(f'Problem loading session from {sesFilepath}', exception=e)
            return None

        return session

    def _finishLoadingSession(self, session: Session):
        self.sigAboutToFinishLoadingSession.emit(session)
        self.session = session
        try:
            self.sigLoadedSession.emit(self.session)
        except Exception as e:
            logger.error('Problem handling loaded session:\n{}'.format(exceptionToStr(e)))
            raise e

    async def _checkAndRestoreAutosave(self, session: Session,
                                       autosaves: list[tuple[datetime, str]]):
        """
        Shows a non-blocking modal dialog letting the user choose an autosave timepoint
        to restore.  The asyncio event loop continues running while the dialog is open.
        Calls _finishLoadingSession when done (with original or restored session).
        """
        try:
            logger.info(f'Found {len(autosaves)} autosave(s) newer than last save')

            dlg = QtWidgets.QDialog(self._wdgt)
            dlg.setWindowTitle('Restore unsaved changes?')
            layout = QtWidgets.QVBoxLayout(dlg)

            layout.addWidget(QtWidgets.QLabel(
                'Unsaved changes were found. Select a timepoint to restore:'))

            combo = QtWidgets.QComboBox()
            for dt, path in autosaves:
                combo.addItem(dt.strftime('%Y-%m-%d %H:%M:%S'), userData=path)
            layout.addWidget(combo)

            summaryLabel = QtWidgets.QLabel()
            summaryLabel.setWordWrap(True)
            layout.addWidget(summaryLabel)

            def updateSummary(index):
                path = combo.itemData(index)
                changed = Session.getAutosaveChangeSummary(session.unpackedSessionDir, path)
                summaryLabel.setText(
                    ('Changes: ' + ', '.join(changed)) if changed else '(no detected changes)')

            combo.currentIndexChanged.connect(updateSummary)
            updateSummary(0)

            btnBox = QtWidgets.QDialogButtonBox()
            btnBox.addButton('Restore', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
            btnBox.addButton('Cancel', QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
            btnBox.accepted.connect(dlg.accept)
            btnBox.rejected.connect(dlg.reject)
            layout.addWidget(btnBox)

            # Show as window-modal without blocking the asyncio event loop.
            # dlg.open() sets WindowModal and returns immediately.
            loop = asyncio.get_running_loop()
            future: asyncio.Future[bool] = loop.create_future()
            dlg.accepted.connect(lambda: future.set_result(True) if not future.done() else None)
            dlg.rejected.connect(lambda: future.set_result(False) if not future.done() else None)
            dlg.open()

            accepted = await future

            if accepted:
                autosavePath = combo.currentData()
                logger.info(f'Restoring session from autosave: {autosavePath}')
                unpackedSessionDir = session.unpackedSessionDir
                assert unpackedSessionDir is not None
                session = Session.loadFromUnpackedDir(
                    unpackedSessionDir=unpackedSessionDir,
                    filepath=session.filepath,
                    configPath=autosavePath,
                )
                # Rewrite main config files so the unpacked dir is self-consistent and
                # the next saveToFile() will include the restored data.
                session.saveToUnpackedDir(saveDirtyOnly=False)
            else:
                logger.info('User declined autosave restoration')

        except Exception as e:
            logger.warning(f'Failed to check/restore autosave: {e}')

        self._finishLoadingSession(session)

    def loadSession(self, sesFilepath: tp.Optional[str] = None,
                    offerAutosaveRestore: bool = False):
        self._tryVerifyThenCloseSession()

        session = self._loadSession(sesFilepath=sesFilepath)

        if session is None:
            return

        if offerAutosaveRestore:
            unpackedSessionDir = session.unpackedSessionDir
            assert unpackedSessionDir is not None
            autosaves = Session.findAutosaves(unpackedSessionDir)
            if autosaves:
                # Autosaves found — show dialog asynchronously so the event loop stays responsive
                asyncCreateTask(self._checkAndRestoreAutosave, session, autosaves)
                return

        self._finishLoadingSession(session)

    def importSession(self, sesFilepath: tp.Optional[str] = None):
        logger.info(f'Loading other session for import from {sesFilepath}')
        otherSession = self._loadSession(sesFilepath=sesFilepath, unpackedSessionSuffix='TmpImport')
        assert self._importSessionWindow is None
        self._importSessionWindow = ImportSessionWindow(
            parent=self._navigatorGUI._win,
            session=self.session,
            otherSession=otherSession
        )
        self._importSessionWindow.sigFinished.connect(self._onImportWindowFinished)
        self._importSessionWindow.show()

    def _onImportWindowFinished(self, didAccept: bool):
        assert self._importSessionWindow is not None
        self._importSessionWindow.sigFinished.disconnect(self._onImportWindowFinished)
        self._importSessionWindow = None
        logger.info('Import session window closed')

    def _recoverSession(self, sesDataDir: tp.Optional[str] = None):
        self._tryVerifyThenCloseSession()

        if sesDataDir is None:
            dir = self._inProgressBaseDir
            sesDataDir = QtWidgets.QFileDialog.getExistingDirectory(self._wdgt, 'Choose unpacked session to load', dir)
            if len(sesDataDir) == 0:
                logger.info('Browse recover session cancelled')
                return
        logger.info('Recover session data dir: {}'.format(sesDataDir))

        session = Session.loadFromUnpackedDir(unpackedSessionDir=sesDataDir)
        autosaves = Session.findAutosaves(sesDataDir)
        if autosaves:
            asyncCreateTask(self._checkAndRestoreAutosave, session, autosaves)
        else:
            self._finishLoadingSession(session)

    def _cloneSession(self, fromSesFilepath: tp.Optional[str] = None, toSesFilepath: tp.Optional[str] = None):
        if fromSesFilepath is None:
            if False:
                raise NotImplementedError()  # TODO: set to location of recent dir if available
                dir = 'todo'
            else:
                dir = str(pathlib.Path.home())
            fromSesFilepath, _ = QtWidgets.QFileDialog.getOpenFileName(self._wdgt, 'Choose session to clone', dir,
                                                                "Session file (*.navinibs)")
            if len(sesFilepath) == 0:
                logger.info('Browse existing session cancelled')
                return

        fromSesFilepath = os.path.normpath(fromSesFilepath)

        logger.info('Load session filepath: {}'.format(fromSesFilepath))

        if toSesFilepath is None:
            dir, _ = os.path.split(fromSesFilepath)
            toSesFilepath, _ = QtWidgets.QFileDialog.getSaveFileName(self._wdgt, 'Create save cloned session file', dir, "Session file (*.navinibs)")
            if len(sesFilepath) == 0:
                logger.info('Browse clone session cancelled')
                return

        toSesFilepath = os.path.normpath(toSesFilepath)

        logger.info('Cloned session filepath: {}'.format(toSesFilepath))

        logger.debug('Copying session from {} to {}'.format(fromSesFilepath, toSesFilepath))
        shutil.copyfile(fromSesFilepath, toSesFilepath)
        logger.debug('Done copying')

        self.loadSession(sesFilepath=toSesFilepath)

    def _onSessionInfoChanged(self, whatChanged: tp.Optional[list[str]] = None):
        allRelevantKeys = ('filepath', 'subjectID', 'sessionID')
        if whatChanged is None:
            whatChanged = allRelevantKeys
        else:
            whatChanged = tuple(key for key in whatChanged if key in allRelevantKeys)
        if self.session is None:
            for key in whatChanged:
                self._infoWdgts[key].setText('')
        else:
            for key in whatChanged:
                val = getattr(self.session, key)
                self._infoWdgts[key].setText('' if val is None else val)

    def _onSessionMiscSettingsChanged(self, whatChanged: tp.Optional[list[str]] = None):
        if whatChanged is None or 'theme' in whatChanged:
            theme = self.session.miscSettings.theme.capitalize()
            self._themeDropdown.setCurrentText(theme)

        if whatChanged is None or 'mainFontSize' in whatChanged:
            fontSize = self.session.miscSettings.mainFontSize
            if fontSize is None:
                self._fontSizeField.clear()
            else:
                self._fontSizeField.setValue(fontSize)

        if whatChanged is None or any(key in onTargetThresholdKeys for key in whatChanged):
            self._updateOnTargetFields(whatChanged)

    def _onInfoTextEdited(self, key: str):
        text = self._infoWdgts[key].text()
        if len(text) == 0:
            text = None
        if self.session is not None:
            logger.info('Applying edited value of {} to session: {}'.format(key, text))
            setattr(self.session, key, text)
        else:
            logger.warning('Ignoring edited value of {} since session is closed.'.format(key))

    async def _autosave(self):
        logger.debug('Trying to autosave')
        if self.session is None:
            logger.debug('Session is None, nothing to autosave.')
        else:
            self.session.saveToUnpackedDir(asAutosave=True)
        logger.debug('Done trying to autosave')

    async def _autosaveOccasionally(self):
        while True:
            await asyncio.sleep(self._autosavePeriod)
            await self._autosave()

    def restoreLayoutIfAvailable(self) -> bool:
        if not super().restoreLayoutIfAvailable():
            return False

        if self._rootDockArea is not None:
            self.addSaveButtonToDockTabStrip(self._rootDockArea)

        return True