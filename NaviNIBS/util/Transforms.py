import builtins
from dataclasses import dataclass
import functools
import json
import re
import sys
import logging
import threading

import numpy as np
import pytransform3d.rotations as ptr
import pytransform3d.transformations as ptt
from skspatial.objects import Vector
import typing as tp


def composeTransform(R: np.ndarray, p: tp.Optional[np.ndarray] = None) -> np.ndarray:
    if p is None:
        p = np.zeros((3,))
    return ptt.transform_from(R, p)


def decomposeTransform(A2B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract translation and rotation components from transform. Assume the transform is rigid.
    :param A2B: 4x4 transform, or (N, 4, 4) stack of transforms
    :return: (3x3 rotation matrix, 3-elem translation vector), or ((N, 3, 3), (N, 3)) if given a stack of transforms
    """
    R = A2B[..., 0:3, 0:3]
    T = A2B[..., 0:3, 3]
    return R, T


def _pttTransform_noCheck(A2B: np.ndarray, PA: np.ndarray) -> np.ndarray:
    """
    Adapted from ptt.transform but bypassing check for speed
    """
    PA = np.asarray(PA)

    if PA.ndim == 1:
        return np.dot(A2B, PA)

    if PA.ndim == 2:
        return np.dot(PA, A2B.T)

    raise ValueError("Cannot transform array with more than 2 dimensions")


def _applyHomogeneousTransform(A2B: tp.Union[np.ndarray, tp.Iterable[np.ndarray]],
                               vecs: np.ndarray,
                               toHomogeneous: tp.Callable[[np.ndarray], np.ndarray],
                               doCheck: bool,
                               doStrictCheck: bool) -> np.ndarray:
    vecs = np.asarray(vecs)
    if vecs.ndim == 1:
        didInsertAxis = True
        vecs = vecs[np.newaxis, :]
    else:
        didInsertAxis = False
        assert vecs.shape[1] == 3

    if not isinstance(A2B, np.ndarray):
        A2B = concatenateTransforms(A2B)

    if A2B.ndim == 3:
        # stack of transforms, each applied to corresponding vector (or a single vector broadcast to all transforms)
        if doCheck:
            for A2B_i in A2B:
                ptt.check_transform(A2B_i, strict_check=doStrictCheck)
        if vecs.shape[0] not in (1, A2B.shape[0]):
            raise ValueError(f'Number of vectors ({vecs.shape[0]}) does not match number of transforms ({A2B.shape[0]})')
        return (A2B @ toHomogeneous(vecs)[..., np.newaxis])[:, 0:3, 0]

    if not doCheck:
        # adapt ptt.transform here since it doesn't allow bypassing check
        result = _pttTransform_noCheck(A2B, toHomogeneous(vecs))[:, 0:3]
    else:
        result = ptt.transform(A2B, toHomogeneous(vecs), strict_check=doStrictCheck)[:, 0:3]
    if didInsertAxis:
        result = result[0, :]
    return result


def applyTransform(A2B: tp.Union[np.ndarray, tp.Iterable[np.ndarray]],
                   pts: np.ndarray,
                   doCheck: bool = True,
                   doStrictCheck: bool = True) -> np.ndarray:
    """
    Apply 4x4 transform(s) to a set of points
    :param A2B: single 4x4 transform, or iterable of 4x4 transforms. If multiple, will apply in reversed order, so that
        `applyTransform([space1ToSpace2Transf, space2TransfToSpace3Transf], pts)` correctly transforms from space1 to space3
        as might be expected with `space2TransfToSpace3Transf @ space1ToSpace2Transf @ augmentedPts`.
        Can also be an (M, 4, 4) array (or iterable including such arrays, which will be broadcast when concatenated)
        to apply a different transform to each point; see `pts`.
    :param pts: Nx3 points. Or can be in shape (3,) and will return transformed points with same shape.
        If A2B is a stack of M transforms, pts must be (M, 3) (transform i applied to point i) or (3,) / (1, 3)
        (same point transformed by each transform), and result is (M, 3).
    :param: doCheck: whether to check that transform is valid
    :param: doStrictCheck: whether raise error if transform is not valid
    :return: transformed points
    """
    return _applyHomogeneousTransform(A2B, pts, ptt.vectors_to_points, doCheck=doCheck, doStrictCheck=doStrictCheck)


def applyDirectionTransform(A2B: tp.Union[np.ndarray, tp.Iterable[np.ndarray]],
                            dirs: np.ndarray,
                            doCheck: bool = True,
                            doStrictCheck: bool = True) -> np.ndarray:
    """
    Same as `applyTransform`, but for direction vectors (i.e. ignoring translation)
    """
    return _applyHomogeneousTransform(A2B, dirs, ptt.vectors_to_directions, doCheck=doCheck, doStrictCheck=doStrictCheck)


def concatenateTransforms(A2B: tp.Iterable[np.ndarray]) -> np.ndarray:
    """
    Combine transforms in **reverse** order, using same ordering convention as `applyTransform`, such that
    `applyTransform(concatenateTransforms([space1ToSpace2Transf, space2TransfToSpace3Transf]), pts)` correctly transforms from space1 to space3
    as might be expected with `space2TransfToSpace3Transf @ space1ToSpace2Transf @ augmentedPts`

    Any element may instead be an (N, 4, 4) stack of transforms, in which case the result is an (N, 4, 4) stack
    (with single transforms broadcast across the stack).
    """
    A2B_combined = np.eye(4)
    for A2B_i in A2B:
        A2B_combined = A2B_i @ A2B_combined
    return A2B_combined


def invertTransform(A2B: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(A2B)


def transformToString(A2B: np.ndarray, precision=12) -> str:
    return json.dumps(A2B.round(decimals=precision).tolist())


def stringToTransform(inputStr: str) -> np.ndarray:
    """
    Raises ValueError if unable to convert to valid transform
    :param inputStr: str representation of a transform, e.g. from
        ``transformToString(np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))``
        or from ``f'{np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])}'``
    :return: transform as 4x4 ndarray
    """
    if ',' not in inputStr:
        # if no commas, assume it was generated by numpy tostring
        # e.g. like [[1.  0.  0.  0.]\n [0.  1.  0.  0.]\n [0.  0.  1.  0.]\n [0.  0.  0.  1.]]
        # TODO: make this more efficient + robust
        while True:
            oldInputStr = inputStr
            inputStr = inputStr.replace('  ', ' ')
            if oldInputStr == inputStr:
                break

        inputStr = "".join(inputStr\
                .replace(' ', ',')
                .replace(']', '],')
                .split()) \
            .replace('.,', '.0,')\
            .replace('.]', '.0]')\
            .replace(',,', ',')\
            .replace('[,', '[')\
            .replace(',]', ']')\
            .replace(']],', ']]')

    listVal = json.loads(inputStr)
    if not isinstance(listVal, list):
        raise ValueError('Expected list of lists')
    arrayVal = np.asarray(listVal, dtype=np.float64)  # raises ValueError if problem
    ptt.check_transform(arrayVal)  # raises ValueError if not a valid transform
    return arrayVal


def calculateRotationMatrixFromTwoVectors(vecA: np.ndarray, vecB: np.ndarray) -> np.ndarray:
    """
    Calculate rotation such that X-axis points in direction of vecA, Y-axis points in direction of (oproj_vecA vecB)
    adapted from https://rock-learning.github.io/pytransform3d/_apidoc/pytransform3d.rotations.matrix_from_two_vectors.html

    :param vecA:
    :param vecB:
    :return: 3x3 rotation matrix
    """
    vecA = vecA / np.linalg.norm(vecA)
    vecB = vecB / np.linalg.norm(vecB)

    assert not np.array_equal(vecA, vecB)

    dirB = vecB - vecA * np.dot(vecA, vecB)

    dirC = np.cross(vecA, dirB)

    return np.column_stack((vecA, dirB, dirC))


def calculateRotationMatrixFromVectorToVector(vecA: np.ndarray, vecB: np.ndarray) -> np.ndarray:
    """
    Calculate rotation that would rotate vecA to vecB
    """
    vecA = Vector(vecA)
    vecB = Vector(vecB)
    if vecA.is_parallel(vecB):
        return np.eye(3)
    vec_rotAxis = vecA.cross(vecB)
    rotAngle = vecA.angle_signed_3d(vecB, vec_rotAxis)  # TODO: check sign
    return ptr.matrix_from_axis_angle(np.append(vec_rotAxis, rotAngle))


@dataclass
class ICPProgress:
    """
    Progress update emitted during ICP-based alignment (see `estimateAligningTransform`).
    """
    stage: str
    """Human-readable description of current stage"""
    iteration: int | None = None
    """Number of ICP iterations completed so far, if iterating has started"""
    residualStd: float | None = None
    """Standard deviation of point-to-plane residuals (in input units) after latest iteration, if known"""
    converged: bool = False


@functools.cache
def _getSimpleICPIterationLinePattern() -> re.Pattern:
    # compiled lazily (only needed when running ICP with a progress callback)
    return re.compile(r'^\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*$')

# simpleicp reports progress only via print(), so we temporarily shadow `print` in its module namespace to
# intercept messages. This lock prevents concurrent runs from clobbering each other's interceptor.
_simpleICPPrintInterceptLock = threading.Lock()


def _runSimpleICP(ptsA: np.ndarray, ptsB: np.ndarray, runKwargs: dict,
                  progressCallback: tp.Callable[[ICPProgress], None] | None) -> np.ndarray:
    import simpleicp
    import simpleicp.simpleicp as simpleicpModule

    pc_fix = simpleicp.PointCloud(ptsB, columns=('x', 'y', 'z'))
    pc_mov = simpleicp.PointCloud(ptsA, columns=('x', 'y', 'z'))
    icp = simpleicp.SimpleICP()
    icp.add_point_clouds(pc_fix, pc_mov)

    if progressCallback is None:
        H, X_mov_transformed, rigid_body_transformation_params, _ = icp.run(**runKwargs)
        return H

    lastIteration = 0
    iterationLinePattern = _getSimpleICPIterationLinePattern()

    def interceptPrint(*args, **kwargs):
        nonlocal lastIteration
        builtins.print(*args, **kwargs)  # preserve original console output

        msg = ' '.join(str(arg) for arg in args)
        progress = None
        if msg.startswith('Select points for correspondences'):
            progress = ICPProgress(stage='Selecting correspondence points')
        elif msg.startswith('Estimate normals'):
            progress = ICPProgress(stage='Estimating surface normals')
        elif msg.startswith('Start iterations'):
            progress = ICPProgress(stage='Iterating', iteration=0)
        elif msg.startswith('Convergence criteria fulfilled'):
            # note: simpleicp breaks out of loop before printing stats for the converging iteration
            lastIteration += 1
            progress = ICPProgress(stage='Converged', iteration=lastIteration, converged=True)
        elif (match := iterationLinePattern.match(msg)) is not None:
            lastIteration = int(match.group(1))
            try:
                residualStd = float(match.group(4))
            except ValueError:
                residualStd = None
            progress = ICPProgress(stage='Iterating', iteration=lastIteration, residualStd=residualStd)

        if progress is not None:
            progressCallback(progress)  # may raise to abort ICP

    with _simpleICPPrintInterceptLock:
        simpleicpModule.print = interceptPrint
        try:
            H, X_mov_transformed, rigid_body_transformation_params, _ = icp.run(**runKwargs)
        finally:
            del simpleicpModule.print

    return H


def estimateAligningTransform(ptsA: np.ndarray, ptsB: np.ndarray, method: str = 'kabsch-svd',
                              weights: tp.Optional[np.ndarray] = None,
                              progressCallback: tp.Callable[[ICPProgress], None] | None = None) -> np.ndarray:
    """
    Estimate a transform that aligns one set of points onto another.

    Some methods assume row-wise matching of points between sets.
    
    For details of the kabsch-svd method, see:
     - https://stackoverflow.com/questions/60877274/optimal-rotation-in-3d-with-kabsch-algorithm
     - https://zpl.fi/aligning-point-patterns-with-kabsch-umeyama-algorithm/
     - http://nghiaho.com/?page_id=671
    
    :param ptsA: Nx3 ndarray of points 
    :param ptsB: Mx3 ndarray of points
    :param method: method to use for estimating transform. Default is 'kabsch-svd''
    :param weights: default None, otherwise format depends on method:
        if method == 'kabsch-svd':
            Kabsch weighted algorithm will be used. Weights should be of length equal to number of points in ptsA and ptsB.
        elif method == 'ICP':
            Weights should be of length 6, with values as defined by simpleicp's `rbp_observation_weights` argument.
    :param progressCallback: only used for method == 'ICP'. If specified, called (from the calling thread) with
        an `ICPProgress` at each stage / iteration. The callback may raise an exception to abort alignment, which
        will propagate out of this function.
    :return: A2B, 4x4 transform aligning ptsA to ptsB
    """

    match method:
        case 'kabsch-svd':
            if ptsA.shape != ptsB.shape:
                raise ValueError('ptsA and ptsB should be matched sizes!')

            if any(pts.ndim < 2 or pts.shape[1] != 3 for pts in (ptsA, ptsB)):
                raise ValueError('pts should be of size Nx3')

            if ptsA.shape[0] < 3:
                raise ValueError('Need at least 3 points to estimate aligning transform')

            if weights is None:
                # adapted from http://nghiaho.com/?page_id=671
                centroidA = ptsA.mean(axis=0)
                centroidB = ptsB.mean(axis=0)

                ptsA_ctrd = ptsA - centroidA
                ptsB_ctrd = ptsB - centroidB

                H = ptsA_ctrd.T @ ptsB_ctrd

                U, S, Vt = np.linalg.svd(H)
                R = Vt.T @ U.T

                # reflection
                if np.linalg.det(R) < 0:
                    Vt[2, :] *= -1
                    R = Vt.T @ U.T

                t = -R @ centroidA.reshape(-1, 1) + centroidB.reshape(-1, 1)

                transf = np.eye(4)
                transf[:3, :3] = R
                transf[:3, 3] = t.reshape(3)

            else:
                from rmsd import kabsch_weighted
                [R, p, _] = kabsch_weighted(ptsB, ptsA, weights)
                transf = composeTransform(R, p)

            return transf

        case 'ICP':
            runKwargs = dict()
            if weights is not None:
                assert len(weights) == 6
                runKwargs['rbp_observation_weights'] = weights

            return _runSimpleICP(ptsA, ptsB, runKwargs=runKwargs, progressCallback=progressCallback)

        case _:
            raise NotImplementedError()


