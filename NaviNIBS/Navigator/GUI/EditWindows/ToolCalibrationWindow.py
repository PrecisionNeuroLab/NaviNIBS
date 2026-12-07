import asyncio
import attrs
import logging
from qtpy import QtWidgets, QtGui, QtCore
import typing as tp

from NaviNIBS.Devices.ToolPositionsClient import ToolPositionsClient
from NaviNIBS.Navigator.Model.Session import Session, Tool
from NaviNIBS.util.Signaler import Signal

logger = logging.getLogger(__name__)


class _DialogWithCloseHook(QtWidgets.QDialog):
    """
    QDialog that calls an optional hook before closing (via accept, reject, Esc, or window close button), allowing
    the close to be cancelled.
    """
    def __init__(self, *args, confirmClose: tp.Callable[[int], bool] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._confirmClose = confirmClose

    def done(self, result: int):
        if self._confirmClose is not None and not self._confirmClose(result):
            return  # close cancelled
        super().done(result)
        # note: QDialog's default closeEvent calls reject() -> done(), so window close button also uses hook


@attrs.define
class ToolCalibrationWindow:
    """
    Base class for more specific coil or pointer calibration classes.
    """
    _parent: QtWidgets.QWidget
    _toolKeyToCalibrate: str
    _session: Session = attrs.field(repr=False)

    _positionsClient: ToolPositionsClient = attrs.field(init=False)

    _wdgt: QtWidgets.QDialog = attrs.field(init=False)

    sigFinished: Signal = attrs.field(init=False, factory=lambda: Signal((bool,)))  # includes False if calibration was cancelled, else True

    def __attrs_post_init__(self):
        self._positionsClient = ToolPositionsClient()
        self._positionsClient.sigLatestPositionsChanged.connect(self._onLatestPositionsChanged)

        self._wdgt = _DialogWithCloseHook(self._parent, confirmClose=self._confirmClose)
        self._wdgt.setModal(True)

        self._wdgt.setWindowTitle('{} calibration'.format(self._toolKeyToCalibrate))

        self._wdgt.setWindowModality(QtGui.Qt.WindowModal)

        self._wdgt.finished.connect(self._onDlgFinished)

    def _confirmClose(self, result: int) -> bool:
        """
        Called before the dialog closes. Subclasses can override to e.g. prompt about unsaved changes. Return False
        to cancel closing.
        """
        return True

    def _onDlgFinished(self, result: int):
        self._positionsClient.stopReceivingPositions()
        self.sigFinished.emit(result == QtWidgets.QDialog.Accepted)

    @property
    def toolToCalibrate(self) -> Tool:
        return self._session.tools[self._toolKeyToCalibrate]

    def show(self):
        self._wdgt.show()

    @property
    def wdgt(self):
        return self._wdgt

    @property
    def session(self):
        return self._session

    def _onLatestPositionsChanged(self):
        pass