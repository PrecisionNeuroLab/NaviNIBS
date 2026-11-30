import attrs
from qtpy import QtWidgets, QtCore, QtGui


_QWIDGETSIZE_MAX = 16777215


@attrs.define
class QCollapsibleSection:
    """
    A toggle button header with collapsible contents below it.

    To show contents in a frame (e.g. to match neighboring QGroupBox sections), pass a QGroupBox with a blank
    title as `innerWdgt`.
    """
    _title: str
    _innerWdgt: QtWidgets.QWidget = attrs.field(factory=QtWidgets.QWidget)
    _animationDuration: int = 300  # in ms
    _doStartCollapsed: bool = False

    _button: QtWidgets.QToolButton = attrs.field(init=False, factory=QtWidgets.QToolButton)
    _outerWdgt: QtWidgets.QWidget = attrs.field(init=False, factory=QtWidgets.QWidget)
    _animation: QtCore.QPropertyAnimation = attrs.field(init=False)

    def __attrs_post_init__(self):
        layout = QtWidgets.QVBoxLayout()
        self._outerWdgt.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        self._button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self._button.setIconSize(QtCore.QSize(8, 8))
        self._button.setText(" " + self._title)
        self._button.setCheckable(True)
        self._button.setStyleSheet("""
        QToolButton {
            background: none;
            border: none

        }
        QToolButton:pressed {
            background: none;
            border: none
        }
        """)
        self._button.setChecked(not self._doStartCollapsed)
        if self._doStartCollapsed:
            self._innerWdgt.setMaximumHeight(0)
            self._innerWdgt.setVisible(False)

        self._button.setArrowType(QtCore.Qt.DownArrow if self._button.isChecked() else QtCore.Qt.RightArrow)

        self._button.toggled.connect(self._onButtonToggled)

        layout.addWidget(self._button)
        layout.addWidget(self._innerWdgt)

        animation = QtCore.QPropertyAnimation(self._innerWdgt, b"maximumHeight", self._outerWdgt)
        animation.setEasingCurve(QtCore.QEasingCurve.InOutCubic)
        animation.setDuration(self._animationDuration)
        animation.finished.connect(self._onAnimationFinished)
        self._animation = animation

    @property
    def outerWdgt(self):
        return self._outerWdgt

    @property
    def innerWdgt(self):
        return self._innerWdgt

    @property
    def isExpanded(self) -> bool:
        return self._button.isChecked()

    def setExpanded(self, expanded: bool):
        self._button.setChecked(expanded)  # triggers _onButtonToggled if changed

    def setLayout(self, layout: QtWidgets.QLayout):
        """
        Set layout of innerWdgt
        """
        self._innerWdgt.setLayout(layout)

    def _onButtonToggled(self, checked: bool):
        self._button.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        if checked:
            self.showContent()
        else:
            self.hideContent()

    def _animateTo(self, endHeight: int):
        # animate from current height, so that toggling mid-animation reverses smoothly
        startHeight = self._innerWdgt.height() if self._innerWdgt.isVisible() else 0
        self._animation.stop()
        self._innerWdgt.setMaximumHeight(startHeight)
        self._innerWdgt.setVisible(True)
        self._animation.setStartValue(startHeight)
        self._animation.setEndValue(endHeight)
        self._animation.start()

    def showContent(self):
        self._animateTo(self._innerWdgt.sizeHint().height())

    def hideContent(self):
        self._animateTo(0)

    def _onAnimationFinished(self):
        if self.isExpanded:
            self._innerWdgt.setMaximumHeight(_QWIDGETSIZE_MAX)  # allow contents to grow/shrink after expanding
        else:
            self._innerWdgt.setVisible(False)  # also removes collapsed contents from tab focus chain
