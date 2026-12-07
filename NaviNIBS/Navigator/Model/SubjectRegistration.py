from __future__ import annotations

import attrs
import copy
from datetime import datetime
import nibabel as nib
import json
import logging
import numpy as np
import os
import pandas as pd
import pyvista as pv
import shutil
import tempfile
import typing as tp
from typing import ClassVar

from NaviNIBS.util.attrs import attrsAsDict
from NaviNIBS.util.Signaler import Signal
from NaviNIBS.util.Transforms import applyTransform
from NaviNIBS.util.numpy import array_equalish, attrsWithNumpyAsDict, attrsWithNumpyFromDict, attrsOptionalNDArrayField

from NaviNIBS.Navigator.Model.GenericCollection import GenericCollection, GenericCollectionDictItem
if tp.TYPE_CHECKING:
    from NaviNIBS.Navigator.Model.Session import Session


logger = logging.getLogger(__name__)


FiducialCoord = np.ndarray
FiducialSet = tp.Dict[str, tp.Optional[FiducialCoord]]
Transform = np.ndarray
HeadPoint = np.ndarray

_timestampFormat = '%y%m%d%H%M%S.%f'


def _getTimestampStr(dt: datetime | None = None) -> str:
    if dt is None:
        dt = datetime.today()
    return dt.strftime(_timestampFormat)


def _getDatetimeFromTimestamp(ts: str) -> datetime:
    return datetime.strptime(ts, _timestampFormat)


@attrs.define
class Fiducial(GenericCollectionDictItem[str]):
    _plannedCoord: tp.Optional[np.ndarray] = attrsOptionalNDArrayField()
    """
    Note that these (planned) coordinates are in MRI space.
    """
    _sampledCoords: tp.Optional[np.ndarray] = attrsOptionalNDArrayField()
    """
    Note that these (sampled) coordinates are in tracker space, not in MRI space. This is to not require modification when
    using other methods besides fiducials for defining tracker->MRI coordinate transform.
    
    Is of size Nx3, where N is the number of repeated samples of the same coordinate.
    """
    _sampledCoord: tp.Optional[np.ndarray] = attrsOptionalNDArrayField()
    """
    Is of size (3,). 
    
    Can be used without sampledCoords to specify single sampled coordinate. Or can be used with sampledCoords to override the default sampledCoords->sampledCoord aggregation (a simple mean) with some other result (e.g. a trimmed mean) while still preserving all original samples.
    
    Note that this is cleared whenever sampledCoords is set, to avoid persisting an out-of-date aggregated sample. 
    """

    _alignmentWeight: float = 1.
    """
    Can be used to specify a relative positive weight for how this fiducial will be incorporated
    into registration. 
    
    For example, if the NAS fiducial is given weight 100, and the LPA and RPA
    fiducials have default weights of 1, then alignment will always very closely match measured 
    NAS to planned NAS location, and allow larger deviations for LPA and RPA for the sake of 
    closely matching NAS.  
    """

    _timeLastSampled: str | None = attrs.field(converter=
        lambda v: v.strftime('%y%m%d%H%M%S.%f') if isinstance(v, datetime) else v, default=None)
    """
    Timestamp string of last time this fiducial was sampled, in format '%y%m%d%H%M%S.%f'.
    """

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self._sampledCoords is not None:
            if self._sampledCoords.ndim == 1:
                assert self._sampledCoords.shape[0] == 3
                # reshape from (3,) to (1, 3) to be consistent with size when there are multiple points
                self._sampledCoords = self._sampledCoords[np.newaxis, :]
            else:
                assert self._sampledCoords.ndim == 2
                assert self._sampledCoords.shape[1] == 3

        if self._sampledCoord is not None:
            assert self._sampledCoord.ndim == 1 and self._sampledCoord.shape[0] == 3

    @property
    def plannedCoord(self):
        return self._plannedCoord

    @plannedCoord.setter
    def plannedCoord(self, newCoord: tp.Optional[np.ndarray]):
        if array_equalish(newCoord, self._plannedCoord):
            return
        self.sigItemAboutToChange.emit(self._key, ['plannedCoord'])
        self._plannedCoord = newCoord
        self.sigItemChanged.emit(self._key, ['plannedCoord'])

    @property
    def sampledCoord(self):
        """
        Always returns single vector coordinate of size (3,), or None if the fiducial has not been sampled.
        If multiple repeats of the same fiducial are sampled (in sampledCoords), and no separate sampledCoord
        has been set, this returns an average of the samples.
        """
        if self._sampledCoord is not None:
            return self._sampledCoord
        elif self._sampledCoords is None:
            return None
        elif self._sampledCoords.shape[0] == 1:
            return self._sampledCoords.squeeze()
        else:
            return self._sampledCoords.mean(axis=0, keepdims=False)

    @sampledCoord.setter
    def sampledCoord(self, newCoord: tp.Optional[np.ndarray]):
        if array_equalish(newCoord, self._sampledCoord):
            return

        if newCoord is not None:
            assert newCoord.ndim == 1 and newCoord.shape[0] == 3
        changingAttrs = ['sampledCoord', 'timeLastSampled']
        if self._sampledCoords is None:
            changingAttrs.append('sampledCoords')
        self.sigItemAboutToChange.emit(self._key, changingAttrs)
        self._sampledCoord = newCoord
        self._timeLastSampled = self._getTimestampStr() if newCoord is not None else None
        self.sigItemChanged.emit(self._key, changingAttrs)

    @property
    def sampledCoords(self):
        if self._sampledCoords is not None:
            return self._sampledCoords
        elif self._sampledCoord is not None:
            return self._sampledCoord[np.newaxis, :]
        else:
            return None

    @sampledCoords.setter
    def sampledCoords(self, newCoords: tp.Optional[np.ndarray]):
        if array_equalish(newCoords, self._sampledCoords):
            if newCoords is None and self._sampledCoord is not None:
                self.sampledCoord = None
            return

        if newCoords is not None:
            assert newCoords.ndim == 2 and newCoords.shape[1] == 3
        changingAttrs = ['sampledCoords', 'timeLastSampled']
        if newCoords is not None or self._sampledCoord is not None:
            changingAttrs.append('sampledCoord')
        self.sigItemAboutToChange.emit(self._key, changingAttrs)
        self._sampledCoord = None  # reset whenever sampledCoords is set to avoid persisting an out-of-date aggregated sample
        self._sampledCoords = newCoords
        self._timeLastSampled = self._getTimestampStr() if newCoords is not None else None
        self.sigItemChanged.emit(self._key, changingAttrs)

    @property
    def alignmentWeight(self):
        return self._alignmentWeight

    @alignmentWeight.setter
    def alignmentWeight(self, newWeight: float):
        if newWeight == self._alignmentWeight:
            return
        self.sigItemAboutToChange.emit(self._key, ['alignmentWeight'])
        self._alignmentWeight = newWeight
        self.sigItemChanged.emit(self._key, ['alignmentWeight'])

    @property
    def timeLastSampled(self):
        return self.getDatetimeFromTimestamp(self._timeLastSampled) if self._timeLastSampled is not None else None

    def asDict(self) -> dict[str, tp.Any]:
        npFields = ['plannedCoord', 'sampledCoord', 'sampledCoords']
        return attrsWithNumpyAsDict(self, npFields=npFields)

    @classmethod
    def fromDict(cls, d: dict[str, tp.Any]):
        npFields = ['plannedCoord', 'sampledCoord', 'sampledCoords']
        return attrsWithNumpyFromDict(cls, d, npFields=npFields)

    @staticmethod
    def _getTimestampStr():
        return datetime.today().strftime('%y%m%d%H%M%S.%f')

    @staticmethod
    def getDatetimeFromTimestamp(ts: str) -> datetime:
        return datetime.strptime(ts, '%y%m%d%H%M%S.%f')


@attrs.define
class Fiducials(GenericCollection[str, Fiducial]):
    _registration: SubjectRegistration | None = attrs.field(default=None, repr=False, init=False, eq=False)
    """
    Reference to parent
    """

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

    @property
    def plannedFiducials(self) -> dict[str, tp.Optional[np.ndarray]]:
        return {key: fid.plannedCoord for key, fid in self.items()}

    @property
    def sampledFiducials(self) -> dict[str, tp.Optional[np.ndarray]]:
        """
        Note that this returns a dict where each value is a `sampledCoord` (always None or shape (3,)),
        even if multiple samples exist for a given fiducial. For full access, use `allSampledFiducials`
        instead.
        """
        return {key: fid.sampledCoord for key, fid in self.items()}

    @property
    def allSampledFiducials(self) -> dict[str, tp.Optional[np.ndarray]]:
        return {key: fid.sampledCoords for key, fid in self.items()}

    @property
    def alignmentWeights(self) -> np.ndarray:
        return np.asarray([fid.alignmentWeight for fid in self.values()])

    @property
    def registration(self):
        return self._registration

    @registration.setter
    def registration(self, newRegistration: SubjectRegistration | None):
        if self._registration is newRegistration:
            return
        assert self._registration is None, "Reassigning registration reference is not allowed"
        self._registration = newRegistration

    def autosetPlannedFiducialsFromHeadModel(self, session: Session):
        eegPositions = session.headModel.eegPositions
        if eegPositions is None:
            raise ValueError('No EEG positions available in head model')

        labelMapping = {'LPA': 'LPA', 'NAS': 'Nz', 'RPA': 'RPA'}

        coords = np.zeros((3, 3))
        for iLabel, (label, altLabel) in enumerate(labelMapping.items()):
            coords[iLabel, :] = eegPositions.loc[altLabel, ['x', 'y', 'z']].values
            if label in self:
                self[label].plannedCoord = coords[iLabel, :]
            else:
                self[label] = Fiducial(key=label,
                                                   plannedCoord=coords[iLabel, :])

        if False:
            # also set approximate nose tip
            downDir = -1 * np.cross(coords[2, :] - coords[0, :], coords[1, :] - coords[0, :])
            downDir /= np.linalg.norm(downDir)
            centerToNoseDir = coords[1, :] + downDir * 20 - (coords[2, :] + coords[0, :]) / 2
            centerToNoseDir /= np.linalg.norm(centerToNoseDir)
            projPts = np.dot(getattr(self.session.headModel, self._surfKey).points, centerToNoseDir)
            iMax = np.argmax(projPts)
            noseCoord = getattr(self.session.headModel, self._surfKey).points[iMax, :]
            label = 'NoseTip'
            if label in self:
                self[label].plannedCoord = noseCoord
            else:
                self[label] = Fiducial(key=label,
                                                   plannedCoord=noseCoord)

        # note: any pre-existing fiducials with non-standard names will remain unchanged


    @classmethod
    def fromList(cls, itemList: list[dict[str, tp.Any]], registration: SubjectRegistration | None = None) -> Fiducials:
        items = {}
        for itemDict in itemList:
            items[itemDict['key']] = Fiducial.fromDict(itemDict)

        return cls(items=items)


@attrs.define
class HeadPoints:
    _headPoints: list[HeadPoint] = attrs.field(factory=list)
    """
    Note that these are coordinates are in tracker space, not in MRI space.
    """
    _alignmentWeights: np.ndarray | None = attrs.field(default=None)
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

    sigHeadpointsAboutToChange: Signal = attrs.field(init=False, factory=lambda: Signal((list[int],)))
    """
    This signal includes list of indices of headpoints about to change.
    """

    sigHeadpointsChanged: Signal = attrs.field(init=False, factory=lambda: Signal((list[int],)))
    """"
    This signal includes list of indices of headpoints that changed.
    """

    sigAttribsAboutToChange: Signal = attrs.field(init=False, factory=lambda: Signal((dict[str],)))
    """
    This signal includes keys and incoming values of attributes (besides main headPoints list) about to change.
    """

    sigAttribsChanged: Signal = attrs.field(init=False, factory=lambda: Signal((list[str],)))
    """
    This signal includes keys of attributes (besides main headPoints list) that changed.
    """

    _timesSampled: list[str | None] = attrs.field(factory=list)
    """
    Timestamp string of when each head point was sampled, in format '%y%m%d%H%M%S.%f'. Parallel to `_headPoints`.
    Entries may be None (e.g. for points loaded from older sessions that did not record sample times).
    """

    def __attrs_post_init__(self):
        # pad / validate parallel list of sample times
        if len(self._timesSampled) < len(self._headPoints):
            self._timesSampled.extend([None] * (len(self._headPoints) - len(self._timesSampled)))
        assert len(self._timesSampled) == len(self._headPoints)

    @property
    def timesSampled(self) -> list[datetime | None]:
        return [None if t is None else _getDatetimeFromTimestamp(t) for t in self._timesSampled]

    @property
    def alignmentWeights(self):
        return self._alignmentWeights

    @alignmentWeights.setter
    def alignmentWeights(self, newWeights: tp.Optional[np.ndarray]):
        if array_equalish(newWeights, self._alignmentWeights):
            return
        if newWeights is not None:
            assert isinstance(newWeights, np.ndarray)
            assert len(newWeights) in (1, 2, 6)
        self.sigAttribsAboutToChange.emit(dict(alignmentWeights=newWeights))
        self._alignmentWeights = newWeights
        self.sigAttribsChanged.emit(['alignmentWeights'])

    @staticmethod
    def _convertTimesSampled(timesSampled: tp.Sequence[str | datetime | None] | None, numPoints: int) -> list[str | None]:
        if timesSampled is None:
            now = _getTimestampStr()
            return [now] * numPoints
        assert len(timesSampled) == numPoints
        return [_getTimestampStr(t) if isinstance(t, datetime) else t for t in timesSampled]

    def append(self, point: HeadPoint, timeSampled: str | datetime | None = None):
        """
        If timeSampled is not specified, current time will be used.
        """
        index = len(self)
        self.sigHeadpointsAboutToChange.emit([index])
        self._headPoints.append(point)
        self._timesSampled.extend(self._convertTimesSampled(None if timeSampled is None else [timeSampled], 1))
        self.sigHeadpointsChanged.emit([index])

    def extend(self, points: np.ndarray, timesSampled: tp.Sequence[str | datetime | None] | None = None):
        """
        If timesSampled is not specified, current time will be used for all new points.
        """
        points = np.asarray(points)
        if points.size == 0:
            return
        assert points.ndim == 2 and points.shape[1] == 3
        timesSampled = self._convertTimesSampled(timesSampled, points.shape[0])
        indices = list(range(len(self), len(self) + points.shape[0]))
        self.sigHeadpointsAboutToChange.emit(indices)
        self._headPoints.extend(points)
        self._timesSampled.extend(timesSampled)
        self.sigHeadpointsChanged.emit(indices)

    def remove(self, indexOrIndices: int | list[int]):
        if isinstance(indexOrIndices, int):
            indexOrIndices = [indexOrIndices]

        if len(indexOrIndices) == 0:
            return

        indexOrIndices = sorted(indexOrIndices)

        changedIndices = list(range(indexOrIndices[0], len(self)))
        self.sigHeadpointsAboutToChange.emit(changedIndices)
        for index in reversed(indexOrIndices):
            del self._headPoints[index]
            del self._timesSampled[index]
        self.sigHeadpointsChanged.emit(changedIndices)

    def replace(self, points: np.ndarray, timesSampled: tp.Sequence[str | datetime | None] | None = None):
        """
        Clear all previous points, set to new points.

        If timesSampled is not specified, current time will be used for all new points.
        """
        indices = list(range(0, max(len(points), len(self))))
        self.sigHeadpointsAboutToChange.emit(indices)
        self._headPoints.clear()
        self._timesSampled.clear()
        with self.sigHeadpointsAboutToChange.blocked(), self.sigHeadpointsChanged.blocked():
            self.extend(points, timesSampled=timesSampled)
        self.sigHeadpointsChanged.emit(indices)

    def transform(self, transf: np.ndarray, indices: tp.Sequence[int] | None = None):
        """
        Apply a 4x4 transform to the specified points (or all points if indices is None) in place,
        preserving their sample times.
        """
        if indices is None:
            indices = list(range(len(self)))
        else:
            indices = sorted(indices)
        if len(indices) == 0:
            return
        newPts = applyTransform(transf, np.vstack([self._headPoints[i] for i in indices]))
        self.sigHeadpointsAboutToChange.emit(indices)
        for i, newPt in zip(indices, newPts):
            self._headPoints[i] = newPt
        self.sigHeadpointsChanged.emit(indices)

    def clear(self):
        indices = list(range(0, len(self)))
        self.sigHeadpointsAboutToChange.emit(indices)
        self._headPoints.clear()
        self._timesSampled.clear()
        self.sigHeadpointsChanged.emit(indices)

    def __len__(self):
        return len(self._headPoints)

    def __iter__(self):
        return iter(self._headPoints)

    def __getitem__(self, index):
        return self._headPoints[index]

    def asNDArray(self):
        return self._headPoints

    def asList(self):
        return [headPt.tolist() for headPt in self._headPoints]

    def timesSampledAsList(self) -> list[str | None]:
        return list(self._timesSampled)

    @classmethod
    def fromList(cls, l: list[tuple[float, float, float]], timesSampled: list[str | None] | None = None):
        return cls(headPoints=[np.asarray(headPt) for headPt in l],
                   timesSampled=[] if timesSampled is None else list(timesSampled))


@attrs.define()
class SubjectRegistration:

    _fiducials: Fiducials = attrs.field(factory=Fiducials)

    _sampledHeadPoints: HeadPoints = attrs.field(factory=HeadPoints)  # in head tracker space
    _trackerToMRITransf: tp.Optional[Transform] = None

    _fiducialsHistory: tp.Dict[str, Fiducials] = attrs.field(factory=dict)
    _trackerToMRITransfHistory: tp.Dict[str, tp.Optional[Transform]] = attrs.field(factory=dict)

    sigTrackerToMRITransfAboutToChange: Signal = attrs.field(init=False, factory=Signal)
    sigTrackerToMRITransfChanged: Signal = attrs.field(init=False, factory=Signal)

    def __attrs_post_init__(self):
        self._fiducials.registration = self

        # make sure histories are up to date with current values
        if len(self._fiducials) > 0 and (len(self._fiducialsHistory) == 0 or
                                         not self.fiducialsEqual(list(self._fiducialsHistory.values())[-1], self._fiducials)):
            self._saveFiducialsToHistory()

        self._fiducials.sigItemsChanged.connect(self._onFiducialsChanged)

        if self._trackerToMRITransf is not None:
            if len(self._trackerToMRITransfHistory) == 0 or not array_equalish(list(self._trackerToMRITransfHistory.values())[-1], self._trackerToMRITransf):
                self._trackerToMRITransfHistory[self._getTimestampStr()] = self._trackerToMRITransf.copy()

    def _saveFiducialsToHistory(self):
        # TODO: make this more efficient
        self._fiducialsHistory[self._getTimestampStr()] = Fiducials.fromList(copy.deepcopy(self._fiducials.asList()))

    def _onFiducialsChanged(self, keys, attribs: tp.Optional[list[str]] = None):
        self._saveFiducialsToHistory()

    @property
    def fiducials(self):
        return self._fiducials

    @property
    def fiducialsHistory(self):
        """
        Result should not be modified
        """
        return self._fiducialsHistory

    @property
    def hasMinimumPlannedFiducials(self) -> bool:
        numFiducialsSet = 0
        for fid in self._fiducials.values():
            if fid.plannedCoord is not None:
                numFiducialsSet += 1
        return numFiducialsSet >= 3

    @property
    def hasMinimumSampledFiducials(self) -> bool:
        numFiducialsSet = 0
        for fid in self._fiducials.values():
            if fid.sampledCoord is not None and fid.plannedCoord is not None:
                numFiducialsSet += 1
        return numFiducialsSet >= 3

    @property
    def sampledHeadPoints(self) -> HeadPoints:
        return self._sampledHeadPoints
    
    @property
    def trackerToMRITransf(self):
        return self._trackerToMRITransf

    @trackerToMRITransf.setter
    def trackerToMRITransf(self, newTransf: tp.Optional[Transform]):
        if array_equalish(self._trackerToMRITransf, newTransf):
            logger.debug('No change in trackerToMRITransf, returning')
            return

        # TODO: do validation of newTransf

        logger.info('Set trackerToMRITransf to {}'.format(newTransf))

        self.sigTrackerToMRITransfAboutToChange.emit()

        self._trackerToMRITransf = newTransf

        self._trackerToMRITransfHistory[self._getTimestampStr()] = None if newTransf is None else newTransf.copy()

        self.sigTrackerToMRITransfChanged.emit()

    @property
    def trackerToMRITransfHistory(self):
        """
        Result should not be modified
        """
        return self._trackerToMRITransfHistory

    @property
    def timeOfLastRegistration(self):
        if len(self._trackerToMRITransfHistory) == 0:
            return None
        else:
            # assume history is already sorted
            lastKey = list(self._trackerToMRITransfHistory.keys())[-1]
            return self.getDatetimeFromTimestamp(lastKey)

    @property
    def isRegistered(self):
        return self.trackerToMRITransf is not None

    def timeOfFirstNewFiducialSampleSinceLastRegistration(self) -> datetime | None:
        """
        Find the time at which a new physical fiducial sample was first acquired after the most recent
        change to trackerToMRITransf, or None if no new samples have been acquired since then (or if there
        is no registration).

        Only the appearance of new sampled coordinates counts as a change. Adding / removing / renaming
        fiducials without samples, renaming sampled fiducials, moving samples between fiducials, or clearing
        samples do not count, since these do not indicate that the head tracker may have moved.

        This is used to determine whether previously sampled head points (in tracker space) may need to be
        updated to account for movement of the head tracker relative to the head. Head points sampled before
        the returned time would have been sampled relative to the tracker's previous position.
        """
        if len(self._trackerToMRITransfHistory) == 0:
            return None

        timeOfLastRegistration = self.timeOfLastRegistration

        historyTimes = list(self._fiducialsHistory.keys())
        historyDatetimes = [self.getDatetimeFromTimestamp(t) for t in historyTimes]

        def getSampledRows(fids: Fiducials) -> list[np.ndarray]:
            rows = []
            for coords in fids.allSampledFiducials.values():
                if coords is None:
                    continue
                rows.extend(np.atleast_2d(coords))
            for fid in fids.values():
                # Also include any explicitly-set sampledCoord. Note: the `sampledCoord` setter (used for single
                # samples) does not clear previous `sampledCoords`, so an explicit `_sampledCoord` may be a new
                # sample not reflected in `sampledCoords`. (Don't use the `sampledCoord` property here, since
                # its default mean aggregate would change when removing one of multiple samples.)
                if fid._sampledCoord is not None:
                    rows.append(np.asarray(fid._sampledCoord))
            return rows

        # compare against all samples seen in any earlier history entry, so that e.g. clearing and then
        # re-importing an identical sample is not treated as a new sample
        seenRows: list[np.ndarray] | None = None
        for histTime, histDatetime in zip(historyTimes, historyDatetimes):
            rows = getSampledRows(self._fiducialsHistory[histTime])
            if histDatetime > timeOfLastRegistration and seenRows is not None:
                for row in rows:
                    if not any(array_equalish(row, seenRow) for seenRow in seenRows):
                        # new sample
                        return histDatetime
            if seenRows is None:
                seenRows = []
            for row in rows:
                if not any(array_equalish(row, seenRow) for seenRow in seenRows):
                    seenRows.append(row)

        return None

    @property
    def approxHeadCenter(self) -> tp.Optional[np.ndarray]:
        lpa = self.fiducials.get('LPA', None)
        rpa = self.fiducials.get('RPA', None)
        if lpa is not None and rpa is not None and lpa.plannedCoord is not None and rpa.plannedCoord is not None:
            center = (lpa.plannedCoord + rpa.plannedCoord) / 2
        else:
            logger.warning('Insufficient information for determining approximate header center')
            # TODO: implement more general method of estimating center, e.g. more variety of LPA/RPA naming, name-agnostic averaging, etc.
            center = None
        return center

    @property
    def approxHeadAxes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """
        Approximate head center and anatomical axes in MRI space, estimated from planned NAS, LPA, and RPA fiducials.

        Returns (center, anteriorDir, superiorDir), with directions as unit vectors, or None if any of the required
        planned fiducials are missing.
        """
        coords = []
        for key in ('NAS', 'LPA', 'RPA'):
            fid = self.fiducials.get(key, None)
            if fid is None or fid.plannedCoord is None:
                return None
            coords.append(np.asarray(fid.plannedCoord, dtype=np.float64))
        nas, lpa, rpa = coords

        center = (lpa + rpa) / 2
        dirLR = rpa - lpa
        dirPA = nas - center
        dirDU = np.cross(dirLR, dirPA)
        normDU = np.linalg.norm(dirDU)
        if normDU == 0:
            return None  # degenerate (colinear) fiducials
        dirDU /= normDU
        # orthogonalize anterior direction relative to superior direction
        dirPA = dirPA - np.dot(dirPA, dirDU) * dirDU
        dirPA /= np.linalg.norm(dirPA)
        return center, dirPA, dirDU

    def asDict(self) -> tp.Dict[str, tp.Any]:
        d = dict()

        d['fiducials'] = self._fiducials.asList()

        d['fiducialsHistory'] = [dict(time=key, fiducials=val.asList()) for key, val in self._fiducialsHistory.items()]

        d['sampledHeadPoints'] = self._sampledHeadPoints.asList()

        for key in ('fiducials', 'fiducialsHistory', 'sampledHeadPoints'):
            if len(d[key]) == 0:
                del d[key]  # don't include in output if it's empty anyways

        headPtTimes = self._sampledHeadPoints.timesSampledAsList()
        if any(t is not None for t in headPtTimes):
            d['sampledHeadPointTimes'] = headPtTimes

        if self._sampledHeadPoints.alignmentWeights is not None:
            d['headPointAlignmentWeights'] = self._sampledHeadPoints.alignmentWeights.tolist()

        if self._trackerToMRITransf is not None:
            d['trackerToMRITransf'] = self._trackerToMRITransf.tolist()
        if len(self._trackerToMRITransfHistory) > 0:
            d['trackerToMRITransfHistory'] = [dict(time=key, trackerToMRITransf=val.tolist() if val is not None else None) for key, val in self._trackerToMRITransfHistory.items()]

        return d

    @classmethod
    def fromDict(cls, d: tp.Dict[str, tp.Any]) -> SubjectRegistration:
        # TODO: validate against schema

        # note: input dict is modified for arg conversion below

        # convert types as needed (e.g. if coming from deserialized json)

        def convertTransf(transf: tp.List[tp.List[float, float, float]]) -> np.ndarray:
            return np.asarray(transf)

        def convertHistoryListToDict(historyList: tp.List[tp.Dict[str, tp.Any]], field: str, entryConverter: tp.Callable) -> tp.Dict[str, tp.Any]:
            historyDict = {}
            for entry in historyList:
                timeStr = entry['time']
                historyDict[timeStr] = entryConverter(entry[field])
            return historyDict

        d['fiducials'] = Fiducials.fromList(d['fiducials'])

        if 'fiducialsHistory' in d:
            d['fiducialsHistory'] = {entry['time']: Fiducials.fromList(entry['fiducials'])
                                     for entry in d['fiducialsHistory']}

        headPtTimes = d.pop('sampledHeadPointTimes', None)
        if 'sampledHeadPoints' in d:
            d['sampledHeadPoints'] = HeadPoints.fromList(d['sampledHeadPoints'], timesSampled=headPtTimes)

        if 'headPointAlignmentWeights' in d:
            if 'sampledHeadPoints' not in d:
                d['sampledHeadPoints'] = HeadPoints()
            d['sampledHeadPoints'].alignmentWeights = np.asarray(d.pop('headPointAlignmentWeights'))

        if 'trackerToMRITransf' in d:
            d['trackerToMRITransf'] = convertTransf(d['trackerToMRITransf'])

        if 'trackerToMRITransfHistory' in d:
            d['trackerToMRITransfHistory'] = convertHistoryListToDict(d['trackerToMRITransfHistory'],
                                                                      field='trackerToMRITransf',
                                                                      entryConverter=convertTransf)

        return cls(**d)

    @staticmethod
    def _getTimestampStr():
        return datetime.today().strftime('%y%m%d%H%M%S.%f')

    @staticmethod
    def getDatetimeFromTimestamp(ts: str) -> datetime:
        return datetime.strptime(ts, '%y%m%d%H%M%S.%f')

    @staticmethod
    def fiducialsEqual(fidsA: Fiducials, fidsB: Fiducials) -> bool:
        return json.dumps(fidsA.asList()) == json.dumps(fidsB.asList())
