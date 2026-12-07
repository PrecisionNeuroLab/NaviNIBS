from __future__ import annotations

import attrs
import logging
import numpy as np
from qtpy import QtWidgets, QtCore
import typing as tp

from NaviNIBS.Navigator.Model.Session import Session
from NaviNIBS.util.pyvista.CameraAnimation import CameraOrbitAnimator, CameraState, computeViewpointFacingPoint

logger = logging.getLogger(__name__)


@attrs.define
class FollowSampleCamera:
    """
    Orbits a plotter's camera around the head to view the head from the side of the most recently sampled point.

    Enabled state is stored in a boolean session MiscSettings attribute (named by `settingKey`), and is
    bidirectionally linked to `checkbox`.
    """
    _plotter: tp.Any
    _settingKey: str
    _checkboxToolTip: str = 'After sampling a point, rotate the 3D view around the head to view the head from the side of the newly sampled point'
    _session: Session | None = attrs.field(default=None, repr=False)

    _animator: CameraOrbitAnimator = attrs.field(init=False)
    _checkbox: QtWidgets.QCheckBox = attrs.field(init=False)

    def __attrs_post_init__(self):
        self._animator = CameraOrbitAnimator(plotter=self._plotter)

        self._checkbox = QtWidgets.QCheckBox()
        self._checkbox.setToolTip(self._checkboxToolTip)
        self._checkbox.toggled.connect(self._onCheckboxToggled)

        if self._session is not None:
            self._connectToSession(self._session)
        self._updateCheckbox()

    @property
    def checkbox(self) -> QtWidgets.QCheckBox:
        return self._checkbox

    @property
    def animator(self) -> CameraOrbitAnimator:
        return self._animator

    @property
    def session(self) -> Session | None:
        return self._session

    @session.setter
    def session(self, newSession: Session | None):
        if newSession is self._session:
            return
        if self._session is not None:
            self._session.miscSettings.sigAttribsChanged.disconnect(self._onMiscSettingsChanged)
        self._session = newSession
        if newSession is not None:
            self._connectToSession(newSession)
        self._updateCheckbox()

    @property
    def isEnabled(self) -> bool:
        if self._session is None:
            return False
        return bool(getattr(self._session.miscSettings, self._settingKey))

    def _connectToSession(self, session: Session):
        session.miscSettings.sigAttribsChanged.connect(self._onMiscSettingsChanged)

    def _onMiscSettingsChanged(self, whatChanged: list[str] | None = None):
        if whatChanged is None or self._settingKey in whatChanged:
            self._updateCheckbox()

    def _updateCheckbox(self):
        self._checkbox.setEnabled(self._session is not None)
        if self._session is None:
            return
        doCheck = self.isEnabled
        if self._checkbox.isChecked() != doCheck:
            with QtCore.QSignalBlocker(self._checkbox):
                self._checkbox.setChecked(doCheck)

    def _onCheckboxToggled(self, checked: bool):
        if self._session is None:
            return
        setattr(self._session.miscSettings, self._settingKey, checked)

    def _getHeadCenterAndAxes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        axes = self._session.subjectRegistration.approxHeadAxes
        if axes is not None:
            return axes

        # fall back to center of skin surface and assumed RAS orientation of MRI space
        center = np.asarray(self._session.headModel.skinSurf.center, dtype=np.float64)
        return center, np.asarray([0., 1., 0.]), np.asarray([0., 0., 1.])

    def computeTargetCameraState(self, point_MRISpace: np.ndarray) -> CameraState:
        center, anteriorDir, superiorDir = self._getHeadCenterAndAxes()

        currentState = self._animator.getCurrentState()
        distance = currentState.distance  # preserve current zoom level

        return computeViewpointFacingPoint(point=point_MRISpace,
                                           center=center,
                                           distance=distance,
                                           superiorDir=superiorDir,
                                           anteriorDir=anteriorDir)

    def onPointSampled(self, point_MRISpace: np.ndarray):
        """
        Rotate camera to view head from side of newly sampled point, if enabled.
        """
        if not self.isEnabled:
            return

        if point_MRISpace is None or not np.all(np.isfinite(point_MRISpace)):
            return

        try:
            target = self.computeTargetCameraState(np.asarray(point_MRISpace, dtype=np.float64))
        except Exception as e:
            logger.warning(f'Unable to compute camera viewpoint for sampled point: {e}')
            return

        logger.debug(f'Rotating camera to view sampled point {point_MRISpace}')
        self._animator.animateTo(target)
