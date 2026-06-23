"""Planar kinematics (FK) + numerical IK for the zx200 arm.

The zx200 arm (boom/arm/bucket) is an **X-Z planar 3-link mechanism** where all joints rotate about
the Y axis (swing turns the plane to an azimuth). Each joint origin has an xyz offset + rpy baseline
pitch from the URDF (operasim/assets/zx200/zx200.urdf). FK composes these in order and returns the
body-frame planar position of the bucket tip (bucket_end) (reach x, height z) and the tip pitch.

IK is for replacing the fixed joint angles (`_DIG_HOLD`) with Cartesian target driving: given a dig
point (reach, depth) / dump point (reach, height above the bed) in planar coordinates, it solves the
boom/arm/bucket angles. Because the closed-form solution is messy with the offset+rpy baselines, the
numerical solution is found by **damped least squares (Levenberg-Marquardt style) using numpy only**
and clamped to the joint limits. cap realizes the adaptive digging equivalent to irvs's
excavate_simple (Cartesian target + MoveIt2 IK) with a lightweight planar IK (no yourdfpy/MoveIt2
dependency).

Coordinate system: the X-Z plane of the body_link frame. x = forward reach, z = height relative to
the body origin (boom mount z=0.837). Angles are the URDF joint values (boom/arm/bucket, rad). FK is
`arm_fk(boom,arm,bucket) -> (x,z,pitch)`.
"""

from __future__ import annotations

import math

import numpy as np

# Arm chain from the URDF: (tx, tz, baseline_pitch_rad) in body->boom->arm->bucket->bucket_end order.
# Each element is the translation in the parent frame (tx,tz) and the baseline pitch added after it
# (the rpy pitch). The joint variable angle is added to the baseline (both the rpy and the axis are
# about the Y axis, so they sum). The final bucket_end is fixed (angle 0).
ARM_CHAIN: list[tuple[float, float, float]] = [
    (0.22767, 0.83669, 0.6108652382),   # boom_joint  (body_link frame)
    (4.78780, 2.99590, 0.2617993878),   # arm_joint   (boom_link frame)
    (1.89540, 2.18090, -0.3490658504),  # bucket_joint (arm_link frame)
    (1.20000, 1.00000, 0.0),            # bucket_end  (fixed, tip)
]

# zx200 joint limits [rad] (boom, arm, bucket) — matches contract/machines/zx200.json.
ARM_LIMITS: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
    (-1.2217304764, 0.9599310886),   # boom
    (0.7853981634, 2.5307274154),    # arm
    (-0.6108652382, 2.3736477827),   # bucket
)


def arm_fk(boom: float, arm: float, bucket: float) -> tuple[float, float, float]:
    """Joint angles (rad) -> bucket tip body-plane position (reach x, height z) and tip pitch (rad)."""
    angles = (boom, arm, bucket, 0.0)
    x = z = phi = 0.0
    for (tx, tz, base), a in zip(ARM_CHAIN, angles, strict=True):
        c, s = math.cos(phi), math.sin(phi)
        x += tx * c + tz * s
        z += -tx * s + tz * c
        phi += base + a
    return x, z, phi


def arm_chain_points(boom: float, arm: float, bucket: float) -> list[tuple[float, float]]:
    """Joint angles -> body-plane position of each chain point [(boom base), (arm joint),
    (bucket joint), (teeth tip)].

    The bucket joint = the pivot of the bowl (bucket body). When held curled in, "where the bowl is"
    is judged by this point rather than the teeth tip (for the over-bed check).
    """
    angles = (boom, arm, bucket, 0.0)
    pts: list[tuple[float, float]] = []
    x = z = phi = 0.0
    for (tx, tz, base), a in zip(ARM_CHAIN, angles, strict=True):
        c, s = math.cos(phi), math.sin(phi)
        x += tx * c + tz * s
        z += -tx * s + tz * c
        pts.append((x, z))
        phi += base + a
    return pts


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def arm_ik(
    x_target: float,
    z_target: float,
    *,
    pitch_target: float | None = None,
    limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ARM_LIMITS,
    seed: tuple[float, float, float] = (-0.3, 1.2, 0.5),
    tol: float = 0.03,
    max_iter: int = 300,
    damping: float = 0.04,
) -> tuple[float, float, float] | None:
    """Numerically solve (boom, arm, bucket) to bring the bucket tip to (x_target, z_target) [body plane].

    If pitch_target is given, the tip pitch is matched too (3 residuals); if None, position only
    (2 residuals, the redundancy is regularized by the damping). Iterate with damped least squares
    while clamping to the joint limits. Returns the angles on convergence (residual norm < tol),
    otherwise None.
    """
    lo = np.array([limits[i][0] for i in range(3)])
    hi = np.array([limits[i][1] for i in range(3)])
    q = np.clip(np.array(seed, dtype=float), lo, hi)

    def resid(qv: np.ndarray) -> np.ndarray:
        x, z, phi = arm_fk(float(qv[0]), float(qv[1]), float(qv[2]))
        r = [x - x_target, z - z_target]
        if pitch_target is not None:
            r.append(_wrap(phi - pitch_target))
        return np.array(r)

    eps = 1e-5
    for _ in range(max_iter):
        r = resid(q)
        if np.linalg.norm(r) < tol:
            return float(q[0]), float(q[1]), float(q[2])
        # Finite-difference Jacobian
        jac = np.zeros((len(r), 3))
        for k in range(3):
            dq = q.copy()
            dq[k] += eps
            jac[:, k] = (resid(dq) - r) / eps
        # Damped least-squares step dq = (JᵀJ + λI)⁻¹ Jᵀ r
        h = jac.T @ jac + damping * np.eye(3)
        try:
            step = np.linalg.solve(h, jac.T @ r)
        except np.linalg.LinAlgError:
            return None
        q = np.clip(q - step, lo, hi)
    return None


def solve_boom_arm(
    x_target: float,
    z_target: float,
    bucket: float,
    *,
    limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ARM_LIMITS,
    seed: tuple[float, float] = (-0.3, 1.2),
    tol: float = 0.03,
    max_iter: int = 200,
    damping: float = 0.03,
) -> tuple[float, float] | None:
    """2-DOF position IK that fixes the bucket angle and uses boom+arm to bring the tip to (x_target, z_target).

    In digging, "the bucket pose = the control input (open to penetrate / close to scoop), and
    boom+arm = tip positioning", so it is natural to fix the bucket and solve boom+arm. Position
    2 residuals x 2 DOF = nearly determined and robust. Returns None if unsolvable.
    """
    (blo, bhi), (alo, ahi), _ = limits
    lo = np.array([blo, alo])
    hi = np.array([bhi, ahi])
    q = np.clip(np.array(seed, dtype=float), lo, hi)

    def resid(qv: np.ndarray) -> np.ndarray:
        x, z, _ = arm_fk(float(qv[0]), float(qv[1]), bucket)
        return np.array([x - x_target, z - z_target])

    eps = 1e-5
    for _ in range(max_iter):
        r = resid(q)
        if np.linalg.norm(r) < tol:
            return float(q[0]), float(q[1])
        jac = np.zeros((2, 2))
        for k in range(2):
            dq = q.copy()
            dq[k] += eps
            jac[:, k] = (resid(dq) - r) / eps
        h = jac.T @ jac + damping * np.eye(2)
        try:
            step = np.linalg.solve(h, jac.T @ r)
        except np.linalg.LinAlgError:
            return None
        q = np.clip(q - step, lo, hi)
    return None
