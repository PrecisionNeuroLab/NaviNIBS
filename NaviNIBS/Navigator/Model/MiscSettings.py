from __future__ import annotations
import attrs
import logging
import typing as tp

from NaviNIBS.util.attrs import attrsAsDict
from NaviNIBS.util.Signaler import Signal

logger = logging.getLogger(__name__)


def _toFloatPair(value: tp.Sequence[float]) -> tuple[float, float]:
    value = tuple(float(v) for v in value)
    if len(value) != 2:
        raise ValueError(f'Expected a pair of values, got {value}')
    return value  # type: ignore


onTargetThresholdKeys: tuple[str, ...] = (
    'isOnTargetWhenDistErrorUnder',
    'isOnTargetWhenZAngleErrorUnder',
    'isOnTargetWhenHorizAngleErrorUnder',
    'isOnTargetWhenZDistErrorBetween',
    'isOnTargetMinTime',
    'isOffTargetWhenDistErrorExceeds',
    'isOffTargetWhenZAngleErrorExceeds',
    'isOffTargetWhenHorizAngleErrorExceeds',
    'isOffTargetWhenZDistErrorExceeds',
    'isOffTargetMinTime',
)
"""
Keys of MiscSettings attributes that control TargetingCoordinator on/off target detection.
"""


def _settingProperty(key: str, doc: str | None = None) -> property:
    """
    Create a public property for private attribute `_{key}` that emits sigAttribsChanged([key]) when changed.
    """
    privateKey = '_' + key

    def getter(self: MiscSettings):
        return getattr(self, privateKey)

    def setter(self: MiscSettings, value):
        converter = attrs.fields_dict(type(self))[privateKey].converter
        if converter is not None:
            value = converter(value)  # convert before comparing, so e.g. list and tuple compare as equal
        if value == getattr(self, privateKey):
            return
        logger.info(f'Changing {key} to {value}')
        setattr(self, privateKey, value)
        self.sigAttribsChanged.emit([key])

    return property(getter, setter, doc=doc)


@attrs.define
class MiscSettings:
    _mainFontSize: float | None = None
    _theme: str = 'light'

    # on/off target thresholds used by TargetingCoordinator
    # (hysteresis: thresholds to become off target are typically looser than those to become on target)
    _isOnTargetWhenDistErrorUnder: float = 1.  # in mm
    _isOnTargetWhenZAngleErrorUnder: float = 2.  # in deg
    _isOnTargetWhenHorizAngleErrorUnder: float = 4.  # in deg
    _isOnTargetWhenZDistErrorBetween: tuple[float, float] = attrs.field(default=(-4., 2.), converter=_toFloatPair)
    """
    in mm. Uses span to allow greater error in negative region (i.e. coil closer to head than planned).
    """
    _isOnTargetMinTime: float = 0.5
    """
    in sec, don't report being on target until after staying on target for at least this long
    """
    _isOffTargetWhenDistErrorExceeds: float = 1.5  # in mm
    _isOffTargetWhenZAngleErrorExceeds: float = 3.  # in deg
    _isOffTargetWhenHorizAngleErrorExceeds: float = 6.  # in deg
    _isOffTargetWhenZDistErrorExceeds: float = 4.  # in mm
    _isOffTargetMinTime: float = 0.1
    """
    in sec, don't report being off target until after staying off target for at least this long
    """

    _doRotateViewToLatestHeadPt: bool = True
    """
    In head registration view, orbit camera to view head from side of most recently sampled head point
    """
    _doRotateViewToLatestDigitizedLoc: bool = True
    """
    In digitization view, orbit camera to view head from side of most recently digitized location
    """

    sigAttribsChanged: Signal[list[str] | None] = attrs.field(init=False, factory=Signal)
    """
    Includes list of keys of attributes that changed, or None if any/all should be assumed to have changed.
    """

    def __attrs_post_init__(self):
        pass

    def asDict(self):
        return attrsAsDict(self)

    @classmethod
    def fromDict(cls, d: tp.Dict[str, tp.Any]):
        """
        Create a MiscSettings object from a dictionary.
        """
        return cls(**d)

    @property
    def mainFontSize(self):
        return self._mainFontSize

    @mainFontSize.setter
    def mainFontSize(self, value: float | None):
        if value == self._mainFontSize:
            return
        logger.info(f'Changing mainFontSize to {value}')
        self._mainFontSize = value
        self.sigAttribsChanged.emit(['mainFontSize'])

    @property
    def theme(self):
        return self._theme

    @theme.setter
    def theme(self, value: str):
        if value == self._theme:
            return
        logger.info(f'Changing theme to {value}')
        self._theme = value
        self.sigAttribsChanged.emit(['theme'])

    isOnTargetWhenDistErrorUnder = _settingProperty('isOnTargetWhenDistErrorUnder')
    isOnTargetWhenZAngleErrorUnder = _settingProperty('isOnTargetWhenZAngleErrorUnder')
    isOnTargetWhenHorizAngleErrorUnder = _settingProperty('isOnTargetWhenHorizAngleErrorUnder')
    isOnTargetWhenZDistErrorBetween = _settingProperty('isOnTargetWhenZDistErrorBetween')
    isOnTargetMinTime = _settingProperty('isOnTargetMinTime')
    isOffTargetWhenDistErrorExceeds = _settingProperty('isOffTargetWhenDistErrorExceeds')
    isOffTargetWhenZAngleErrorExceeds = _settingProperty('isOffTargetWhenZAngleErrorExceeds')
    isOffTargetWhenHorizAngleErrorExceeds = _settingProperty('isOffTargetWhenHorizAngleErrorExceeds')
    isOffTargetWhenZDistErrorExceeds = _settingProperty('isOffTargetWhenZDistErrorExceeds')
    isOffTargetMinTime = _settingProperty('isOffTargetMinTime')

    doRotateViewToLatestHeadPt = _settingProperty('doRotateViewToLatestHeadPt')
    doRotateViewToLatestDigitizedLoc = _settingProperty('doRotateViewToLatestDigitizedLoc')

    def resetOnTargetThresholdsToDefaults(self):
        """
        Reset all on/off target thresholds to their default values, emitting a single change signal.
        """
        fields = attrs.fields_dict(type(self))
        changedKeys = []
        for key in onTargetThresholdKeys:
            default = fields['_' + key].default
            if getattr(self, '_' + key) != default:
                setattr(self, '_' + key, default)
                changedKeys.append(key)
        if len(changedKeys) > 0:
            logger.info(f'Reset on-target thresholds to defaults: {changedKeys}')
            self.sigAttribsChanged.emit(changedKeys)
