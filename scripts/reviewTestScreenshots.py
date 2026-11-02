"""
GUI for manually reviewing test screenshots.

Compares the accepted ground-truth screenshots in ``data/testScreenshots`` against the most recently
generated equivalents in the test working directory (as written by ``captureAndCompareScreenshot`` in
``tests/test_NavigatorGUI/utils.py``), shows an A / diff / B comparison for the selected screenshot,
and lets you "accept" a generated screenshot by copying it over the ground truth.

Since tests chain session folders (copying earlier screenshots forward), the same screenshot name can
exist in multiple session folders; by default the newest copy is used, but any copy can be selected.

Examples
--------
    poetry run python scripts/reviewTestScreenshots.py
    poetry run python scripts/reviewTestScreenshots.py --working-dir C:/path/to/testWorkingDir

Keyboard shortcuts: Up/Down (or J/K) to move between screenshots, A (or Ctrl+Enter) to accept, F to fit to view,
Ctrl+wheel to zoom (all views are synchronized).
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import typing as tp
from datetime import datetime

import attrs
import numpy as np
from PIL import Image
from qtpy import QtCore, QtGui, QtWidgets

from NaviNIBS.util.testing.freshness import defaultTestWorkingDir

defaultGroundTruthDir = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'data', 'testScreenshots'))

STATUS_PENDING = 'comparing...'
STATUS_IDENTICAL = 'identical'
STATUS_DIFFERENT = 'different'
STATUS_SIZE = 'size differs'
STATUS_NEW = 'new'
STATUS_MISSING = 'not generated'

statusColors = {
    STATUS_IDENTICAL: QtGui.QColor(40, 150, 60),
    STATUS_DIFFERENT: QtGui.QColor(200, 40, 40),
    STATUS_SIZE: QtGui.QColor(200, 40, 40),
    STATUS_NEW: QtGui.QColor(30, 100, 200),
    STATUS_MISSING: QtGui.QColor(130, 130, 130),
}


def loadRGB(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def computeDiffMask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mask = np.any(a != b, axis=2)
    # match compareImages in tests utils: first row is consistently different, so ignore it
    mask[0, :] = False
    return mask


def arrayToQPixmap(arr: np.ndarray) -> QtGui.QPixmap:
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = arr.shape[:2]
    qim = QtGui.QImage(arr.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(qim.copy())


@attrs.define
class ScreenshotEntry:
    name: str
    groundTruthPath: str | None
    generatedPaths: list[str]  # sorted newest first
    selectedGeneratedIndex: int = 0
    status: str = STATUS_PENDING
    numDiffPixels: int | None = None

    @property
    def generatedPath(self) -> str | None:
        if not self.generatedPaths:
            return None
        return self.generatedPaths[self.selectedGeneratedIndex]

    def updateStatus(self):
        self.numDiffPixels = None
        if self.generatedPath is None:
            self.status = STATUS_MISSING
        elif self.groundTruthPath is None or not os.path.exists(self.groundTruthPath):
            self.status = STATUS_NEW
        else:
            a = loadRGB(self.groundTruthPath)
            b = loadRGB(self.generatedPath)
            if a.shape != b.shape:
                self.status = STATUS_SIZE
            else:
                self.numDiffPixels = int(computeDiffMask(a, b).sum())
                self.status = STATUS_IDENTICAL if self.numDiffPixels == 0 else STATUS_DIFFERENT


def findScreenshots(workingDir: str, groundTruthDir: str) -> list[ScreenshotEntry]:
    groundTruth = {os.path.basename(p): p for p in glob.glob(os.path.join(groundTruthDir, '*.png'))}

    generated: dict[str, list[str]] = {}
    candidatePaths = glob.glob(os.path.join(workingDir, '*.png')) \
        + glob.glob(os.path.join(workingDir, '*.navinibsdir', '*.png'))
    for path in candidatePaths:
        generated.setdefault(os.path.basename(path), []).append(path)
    for paths in generated.values():
        paths.sort(key=os.path.getmtime, reverse=True)

    entries = []
    for name in sorted(set(groundTruth) | set(generated), key=str.lower):
        entries.append(ScreenshotEntry(
            name=name,
            groundTruthPath=groundTruth.get(name, None),
            generatedPaths=generated.get(name, []),
        ))
    return entries


class SyncedImageView(QtWidgets.QGraphicsView):
    """Image view whose zoom / pan can be linked to other views."""
    sigViewChanged = QtCore.Signal(object)  # emits self

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title = title
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmapItem = self._scene.addPixmap(QtGui.QPixmap())
        self._textItem = self._scene.addSimpleText('')
        self._textItem.setBrush(QtGui.QColor(130, 130, 130))
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QtGui.QColor(60, 60, 60))
        self._isSyncing = False
        self._autoFit = True  # keep image fit to view on resize until user zooms / pans
        self.horizontalScrollBar().valueChanged.connect(self._onScrolled)
        self.verticalScrollBar().valueChanged.connect(self._onScrolled)

    @property
    def title(self):
        return self._title

    def setImage(self, pixmap: QtGui.QPixmap | None, message: str = ''):
        self._pixmapItem.setPixmap(pixmap if pixmap is not None else QtGui.QPixmap())
        self._textItem.setText(message)
        rect = self._pixmapItem.boundingRect() if pixmap is not None else self._textItem.boundingRect()
        self._scene.setSceneRect(rect)

    def fit(self):
        self._autoFit = True
        self.fitInView(self._scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        if self._autoFit:
            self.fitInView(self._scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        self._autoFit = False
        super().mousePressEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent):
        self._autoFit = False
        factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
        self.scale(factor, factor)
        self.sigViewChanged.emit(self)

    def _onScrolled(self, *args):
        if not self._isSyncing:
            self.sigViewChanged.emit(self)

    def syncFrom(self, other: SyncedImageView):
        self._isSyncing = True
        try:
            self._autoFit = other._autoFit
            self.setTransform(other.transform())
            self.horizontalScrollBar().setValue(other.horizontalScrollBar().value())
            self.verticalScrollBar().setValue(other.verticalScrollBar().value())
        finally:
            self._isSyncing = False


class ScreenshotReviewWindow(QtWidgets.QMainWindow):
    def __init__(self, workingDir: str, groundTruthDir: str):
        super().__init__()
        self._workingDir = workingDir
        self._groundTruthDir = groundTruthDir
        self._entries: list[ScreenshotEntry] = []
        self._compareQueue: list[ScreenshotEntry] = []
        self._itemsByName: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._loadedImages: tuple[np.ndarray | None, np.ndarray | None] = (None, None)

        self.setWindowTitle('Test screenshot review')
        self.resize(1800, 1000)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.setCentralWidget(splitter)

        # left: list of screenshots
        leftWdgt = QtWidgets.QWidget()
        leftLayout = QtWidgets.QVBoxLayout(leftWdgt)
        leftLayout.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(leftWdgt)

        dirsLabel = QtWidgets.QLabel(f'Ground truth: {groundTruthDir}\nGenerated: {workingDir}')
        dirsLabel.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        dirsLabel.setWordWrap(True)
        dirsLabel.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        leftLayout.addWidget(dirsLabel)

        filterLayout = QtWidgets.QHBoxLayout()
        leftLayout.addLayout(filterLayout)
        self._hideIdenticalChk = QtWidgets.QCheckBox('Hide identical')
        self._hideIdenticalChk.setChecked(False)
        self._hideIdenticalChk.toggled.connect(self._applyFilter)
        filterLayout.addWidget(self._hideIdenticalChk)
        self._hideMissingChk = QtWidgets.QCheckBox('Hide not generated')
        self._hideMissingChk.setChecked(True)
        self._hideMissingChk.toggled.connect(self._applyFilter)
        filterLayout.addWidget(self._hideMissingChk)
        refreshBtn = QtWidgets.QPushButton('Rescan')
        refreshBtn.clicked.connect(self._rescan)
        filterLayout.addWidget(refreshBtn)

        self._tree = QtWidgets.QTreeWidget()
        self._tree.setHeaderLabels(['Name', 'Status', 'Diff px', 'Generated'])
        self._tree.setRootIsDecorated(False)
        self._tree.setSortingEnabled(True)
        self._tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self._tree.currentItemChanged.connect(self._onCurrentItemChanged)
        leftLayout.addWidget(self._tree)

        self._acceptBtn = QtWidgets.QPushButton('Accept selected (copy generated → ground truth)  [A]')
        self._acceptBtn.clicked.connect(self._acceptSelected)
        leftLayout.addWidget(self._acceptBtn)

        # right: comparison
        rightWdgt = QtWidgets.QWidget()
        rightLayout = QtWidgets.QVBoxLayout(rightWdgt)
        rightLayout.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(rightWdgt)

        controlsLayout = QtWidgets.QHBoxLayout()
        rightLayout.addLayout(controlsLayout)
        controlsLayout.addWidget(QtWidgets.QLabel('Generated copy:'))
        self._candidateCombo = QtWidgets.QComboBox()
        self._candidateCombo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._candidateCombo.setMinimumContentsLength(60)
        self._candidateCombo.currentIndexChanged.connect(self._onCandidateChanged)
        controlsLayout.addWidget(self._candidateCombo)
        controlsLayout.addSpacing(20)
        controlsLayout.addWidget(QtWidgets.QLabel('Diff:'))
        self._diffModeCombo = QtWidgets.QComboBox()
        self._diffModeCombo.addItems(['Highlight on ground truth', 'Highlight on generated', 'Abs. difference (amplified)'])
        self._diffModeCombo.currentIndexChanged.connect(self._updateDiffView)
        controlsLayout.addWidget(self._diffModeCombo)
        self._stackedChk = QtWidgets.QCheckBox('Stack vertically')
        self._stackedChk.toggled.connect(self._onStackedToggled)
        controlsLayout.addWidget(self._stackedChk)
        fitBtn = QtWidgets.QPushButton('Fit (F)')
        fitBtn.clicked.connect(self._fitViews)
        controlsLayout.addWidget(fitBtn)
        controlsLayout.addStretch()

        self._viewSplitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        rightLayout.addWidget(self._viewSplitter, stretch=1)
        self._views: list[SyncedImageView] = []
        self._viewLabels: list[QtWidgets.QLabel] = []
        for title in ('A: ground truth', 'Diff', 'B: generated'):
            container = QtWidgets.QWidget()
            containerLayout = QtWidgets.QVBoxLayout(container)
            containerLayout.setContentsMargins(0, 0, 0, 0)
            label = QtWidgets.QLabel(title)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            # don't let long paths force the views apart
            label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            containerLayout.addWidget(label)
            view = SyncedImageView(title)
            view.sigViewChanged.connect(self._onViewChanged)
            containerLayout.addWidget(view)
            self._viewSplitter.addWidget(container)
            self._views.append(view)
            self._viewLabels.append(label)
        for i in range(len(self._views)):
            self._viewSplitter.setStretchFactor(i, 1)

        splitter.setSizes([450, 1350])

        QtGui.QShortcut(QtGui.QKeySequence('F'), self, activated=self._fitViews)
        for keys in ('A', 'Ctrl+Return', 'Ctrl+Enter'):  # Ctrl+Enter is the numpad enter key
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=self._acceptSelected)
        QtGui.QShortcut(QtGui.QKeySequence('J'), self, activated=lambda: self._moveSelection(1))
        QtGui.QShortcut(QtGui.QKeySequence('K'), self, activated=lambda: self._moveSelection(-1))

        self._compareTimer = QtCore.QTimer(self)
        self._compareTimer.setInterval(0)
        self._compareTimer.timeout.connect(self._compareNext)

        self._rescan()

    @property
    def _currentEntry(self) -> ScreenshotEntry | None:
        item = self._tree.currentItem()
        if item is None:
            return None
        return item.data(0, QtCore.Qt.UserRole)

    def _rescan(self):
        prevName = self._currentEntry.name if self._currentEntry is not None else None
        self._entries = findScreenshots(self._workingDir, self._groundTruthDir)
        self._tree.setSortingEnabled(False)
        self._tree.clear()
        self._itemsByName.clear()
        for entry in self._entries:
            item = QtWidgets.QTreeWidgetItem()
            item.setData(0, QtCore.Qt.UserRole, entry)
            self._tree.addTopLevelItem(item)
            self._itemsByName[entry.name] = item
            self._updateItem(entry)
        self._tree.setSortingEnabled(True)
        self._tree.sortItems(0, QtCore.Qt.AscendingOrder)
        for col in range(self._tree.columnCount()):
            self._tree.resizeColumnToContents(col)

        # compare incrementally so the GUI stays responsive
        self._compareQueue = list(self._entries)
        self._compareTimer.start()

        self._applyFilter()
        if prevName in self._itemsByName:
            self._tree.setCurrentItem(self._itemsByName[prevName])
        elif self._tree.topLevelItemCount() > 0:
            self._tree.setCurrentItem(self._tree.topLevelItem(0))

    def _compareNext(self):
        if not self._compareQueue:
            self._compareTimer.stop()
            self.statusBar().showMessage('Comparison complete', 5000)
            return
        entry = self._compareQueue.pop(0)
        try:
            entry.updateStatus()
        except Exception as e:
            entry.status = f'error: {e}'
        self._updateItem(entry)
        self._applyFilter()
        self.statusBar().showMessage(f'Comparing... ({len(self._entries) - len(self._compareQueue)}/{len(self._entries)})')

    def _updateItem(self, entry: ScreenshotEntry):
        item = self._itemsByName[entry.name]
        item.setText(0, entry.name)
        item.setText(1, entry.status)
        item.setForeground(1, statusColors.get(entry.status, QtGui.QColor(200, 120, 0)))
        # store as int (not str) so the column sorts numerically
        item.setData(2, QtCore.Qt.DisplayRole, entry.numDiffPixels if entry.numDiffPixels is not None else '')
        if entry.generatedPath is not None:
            item.setText(3, datetime.fromtimestamp(os.path.getmtime(entry.generatedPath)).strftime('%Y-%m-%d %H:%M'))
        else:
            item.setText(3, '')

    def _applyFilter(self):
        hidden = set()
        if self._hideIdenticalChk.isChecked():
            hidden.add(STATUS_IDENTICAL)
        if self._hideMissingChk.isChecked():
            hidden.add(STATUS_MISSING)
        for entry in self._entries:
            self._itemsByName[entry.name].setHidden(entry.status in hidden)

    def _moveSelection(self, step: int):
        item = self._tree.currentItem()
        if item is None:
            return
        nextItem = self._tree.itemBelow(item) if step > 0 else self._tree.itemAbove(item)
        if nextItem is not None:
            self._tree.setCurrentItem(nextItem)

    def _onCurrentItemChanged(self, *args):
        entry = self._currentEntry
        with QtCore.QSignalBlocker(self._candidateCombo):
            self._candidateCombo.clear()
            if entry is not None:
                for path in entry.generatedPaths:
                    mtime = datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y-%m-%d %H:%M:%S')
                    self._candidateCombo.addItem(f'{mtime}  {os.path.relpath(path, self._workingDir)}')
                self._candidateCombo.setCurrentIndex(entry.selectedGeneratedIndex)
        self._loadCurrent(refit=True)

    def _onCandidateChanged(self, index: int):
        entry = self._currentEntry
        if entry is None or index < 0:
            return
        entry.selectedGeneratedIndex = index
        entry.updateStatus()
        self._updateItem(entry)
        self._loadCurrent(refit=False)

    def _loadCurrent(self, refit: bool):
        entry = self._currentEntry
        a = b = None
        if entry is not None:
            if entry.groundTruthPath is not None and os.path.exists(entry.groundTruthPath):
                a = loadRGB(entry.groundTruthPath)
            if entry.generatedPath is not None:
                b = loadRGB(entry.generatedPath)
        self._loadedImages = (a, b)

        for view, label, img, path, prefix in (
                (self._views[0], self._viewLabels[0], a, entry.groundTruthPath if entry else None, 'A: ground truth'),
                (self._views[2], self._viewLabels[2], b, entry.generatedPath if entry else None, 'B: generated')):
            if img is None:
                view.setImage(None, 'No image')
                label.setText(f'{prefix}: (none)')
            else:
                view.setImage(arrayToQPixmap(img))
                label.setText(f'{prefix}: {img.shape[1]}x{img.shape[0]}  {path}')
        self._updateDiffView()

        if refit:
            self._fitViews()

    def _updateDiffView(self, *args):
        a, b = self._loadedImages
        view, label = self._views[1], self._viewLabels[1]
        if a is None or b is None:
            view.setImage(None, 'Nothing to compare')
            label.setText('Diff')
            return
        if a.shape != b.shape:
            view.setImage(None, f'Sizes differ: {a.shape[1]}x{a.shape[0]} vs {b.shape[1]}x{b.shape[0]}')
            label.setText('Diff: sizes differ')
            return

        mask = computeDiffMask(a, b)
        mode = self._diffModeCombo.currentIndex()
        if mode in (0, 1):
            base = a if mode == 0 else b
            # wash out the base image so the highlighted differences stand out
            diffImg = (base.astype(np.float32) * 0.35 + 255 * 0.65).astype(np.uint8)
            diffImg[mask] = (255, 0, 0)
        else:
            absDiff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2).astype(np.float32)
            absDiff[0, :] = 0
            maxDiff = absDiff.max()
            if maxDiff > 0:
                absDiff = absDiff / maxDiff * 255
            diffImg = np.repeat(absDiff.astype(np.uint8)[:, :, np.newaxis], 3, axis=2)

        numDiff = int(mask.sum())
        view.setImage(arrayToQPixmap(diffImg))
        label.setText(f'Diff: {numDiff} pixels differ ({numDiff / mask.size * 100:.3f}%)')

    def _fitViews(self):
        for view in self._views:
            view.fit()
        self._onViewChanged(self._views[0])

    def _onViewChanged(self, source: SyncedImageView):
        for view in self._views:
            if view is not source:
                view.syncFrom(source)

    def _onStackedToggled(self, stacked: bool):
        self._viewSplitter.setOrientation(QtCore.Qt.Vertical if stacked else QtCore.Qt.Horizontal)
        QtCore.QTimer.singleShot(0, self._fitViews)

    def _acceptSelected(self):
        entries: list[ScreenshotEntry] = [item.data(0, QtCore.Qt.UserRole) for item in self._tree.selectedItems()]
        entries = [e for e in entries if e.generatedPath is not None]
        if not entries:
            self.statusBar().showMessage('Nothing to accept (no generated screenshot selected)', 5000)
            return
        if len(entries) > 1:
            answer = QtWidgets.QMessageBox.question(
                self, 'Accept screenshots',
                f'Copy {len(entries)} generated screenshots over ground truth?\n\n'
                + '\n'.join(e.name for e in entries))
            if answer != QtWidgets.QMessageBox.Yes:
                return

        for entry in entries:
            dest = entry.groundTruthPath or os.path.join(self._groundTruthDir, entry.name)
            shutil.copy2(entry.generatedPath, dest)
            entry.groundTruthPath = dest
            entry.updateStatus()
            self._updateItem(entry)

        self.statusBar().showMessage(f'Accepted {", ".join(e.name for e in entries)}', 5000)
        self._applyFilter()
        self._loadCurrent(refit=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--working-dir', default=defaultTestWorkingDir(),
                        help='Test working directory containing generated screenshots (default: %(default)s)')
    parser.add_argument('--ground-truth-dir', default=defaultGroundTruthDir,
                        help='Directory of accepted ground-truth screenshots (default: %(default)s)')
    args = parser.parse_args()

    for path in (args.working_dir, args.ground_truth_dir):
        if not os.path.isdir(path):
            parser.error(f'Directory does not exist: {path}')

    app = QtWidgets.QApplication(sys.argv)
    win = ScreenshotReviewWindow(workingDir=args.working_dir, groundTruthDir=args.ground_truth_dir)
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
