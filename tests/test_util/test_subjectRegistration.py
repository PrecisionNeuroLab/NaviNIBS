import time
from datetime import datetime, timedelta

import numpy as np
import pytest

from NaviNIBS.Navigator.Model.SubjectRegistration import SubjectRegistration, Fiducial, HeadPoints
from NaviNIBS.util.Transforms import composeTransform


def _tick():
    # make sure successive history timestamps are distinct and ordered (Windows clock resolution can be coarse)
    time.sleep(0.03)


@pytest.fixture
def registeredSubReg() -> SubjectRegistration:
    subReg = SubjectRegistration()
    for key, planned, sampled in (
            ('NAS', [0., 90., 0.], [1., 91., 2.]),
            ('LPA', [-70., 0., 0.], [-69., 1., 2.]),
            ('RPA', [70., 0., 0.], [71., 1., 2.])):
        subReg.fiducials.addItem(Fiducial(key=key, plannedCoord=np.asarray(planned), sampledCoord=np.asarray(sampled)))
        _tick()
    subReg.trackerToMRITransf = composeTransform(np.eye(3), np.asarray([-1., -1., -2.]))
    _tick()
    return subReg


def test_noChangeAfterRegistration(registeredSubReg):
    assert registeredSubReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None


def test_noRegistration():
    subReg = SubjectRegistration()
    subReg.fiducials.addItem(Fiducial(key='NAS', plannedCoord=np.zeros(3), sampledCoord=np.ones(3)))
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None


def test_plannedOnlyChangesDoNotCount(registeredSubReg):
    subReg = registeredSubReg
    subReg.fiducials.addItem(Fiducial(key='Extra', plannedCoord=np.asarray([0., 0., 50.])))
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None

    subReg.fiducials['Extra'].plannedCoord = np.asarray([0., 0., 60.])
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None

    subReg.fiducials['Extra'].key = 'Extra2'
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None

    subReg.fiducials.deleteItem('Extra2')
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None


def test_renameAndClearSampledDoNotCount(registeredSubReg):
    subReg = registeredSubReg
    subReg.fiducials['NAS'].key = 'Nasion'
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None

    # equivalent of "new planned fiducial from sample": move sample to a new key, clear original
    subReg.fiducials.addItem(Fiducial(key='SampledLPA', plannedCoord=np.asarray([-69., 1., 2.]),
                                      sampledCoords=subReg.fiducials['LPA'].sampledCoord))
    _tick()
    subReg.fiducials['LPA'].sampledCoords = None
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None


def test_resampleCounts(registeredSubReg):
    subReg = registeredSubReg
    beforeResample = datetime.today()
    _tick()
    subReg.fiducials['RPA'].sampledCoord = np.asarray([71., 1., 22.])
    _tick()
    firstResample = subReg.timeOfFirstNewFiducialSampleSinceLastRegistration()
    assert firstResample is not None and firstResample > beforeResample

    # later resamples should not move the cutoff
    subReg.fiducials['LPA'].sampledCoord = np.asarray([-69., 1., 22.])
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() == firstResample

    # re-registering should reset
    subReg.trackerToMRITransf = np.eye(4)
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None


def test_singleSampleAfterMultipleCounts(registeredSubReg):
    subReg = registeredSubReg
    subReg.fiducials['NAS'].sampledCoords = np.asarray([[1., 91., 2.], [1.2, 91., 2.]])
    _tick()
    subReg.trackerToMRITransf = np.eye(4)
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None

    # removing one of multiple samples (changes mean) should not count
    subReg.fiducials['NAS'].sampledCoords = np.asarray([[1., 91., 2.]])
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is None

    # single-sample setter leaves old sampledCoords in place, but should still count as new sample
    subReg.fiducials['NAS'].sampledCoord = np.asarray([5., 95., 2.])
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is not None


def test_repeatSampleCounts(registeredSubReg):
    subReg = registeredSubReg
    coords = subReg.fiducials['NAS'].sampledCoords
    subReg.fiducials['NAS'].sampledCoords = np.vstack((coords, [[1.5, 91., 2.]]))
    _tick()
    assert subReg.timeOfFirstNewFiducialSampleSinceLastRegistration() is not None


def test_headPointTimes():
    headPts = HeadPoints()
    t0 = datetime.today() - timedelta(hours=1)
    headPts.append(np.asarray([1., 2., 3.]), timeSampled=t0)
    headPts.append(np.asarray([4., 5., 6.]))
    headPts.extend(np.asarray([[7., 8., 9.], [10., 11., 12.]]))
    assert len(headPts.timesSampled) == 4
    assert abs(headPts.timesSampled[0] - t0) < timedelta(milliseconds=1)
    assert all(datetime.today() - t < timedelta(minutes=1) for t in headPts.timesSampled[1:])

    headPts.remove([1])
    assert len(headPts) == 3 and len(headPts.timesSampled) == 3
    assert abs(headPts.timesSampled[0] - t0) < timedelta(milliseconds=1)

    timesBefore = headPts.timesSampledAsList()
    headPts.transform(composeTransform(np.eye(3), np.asarray([0., 0., 10.])), indices=[0, 2])
    assert np.allclose(headPts[0], [1., 2., 13.])
    assert np.allclose(headPts[1], [7., 8., 9.])
    assert np.allclose(headPts[2], [10., 11., 22.])
    assert headPts.timesSampledAsList() == timesBefore

    headPts.clear()
    assert len(headPts.timesSampled) == 0


def test_headPointTimesSerialization(registeredSubReg):
    subReg = registeredSubReg
    t0 = datetime.today() - timedelta(hours=1)
    subReg.sampledHeadPoints.append(np.asarray([1., 2., 3.]), timeSampled=t0)
    subReg.sampledHeadPoints.append(np.asarray([4., 5., 6.]))

    d = subReg.asDict()
    assert 'sampledHeadPointTimes' in d
    subReg2 = SubjectRegistration.fromDict(d)
    assert subReg2.sampledHeadPoints.timesSampledAsList() == subReg.sampledHeadPoints.timesSampledAsList()

    # legacy sessions without times
    d = subReg.asDict()
    del d['sampledHeadPointTimes']
    subReg3 = SubjectRegistration.fromDict(d)
    assert subReg3.sampledHeadPoints.timesSampled == [None, None]
    assert 'sampledHeadPointTimes' not in subReg3.asDict()
