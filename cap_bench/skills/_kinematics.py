"""zx200 腕の平面運動学 (FK) + 数値 IK。

zx200 の腕 (boom/arm/bucket) は全関節が Y 軸回転の **X-Z 平面 3 リンク機構** (swing が平面を方位へ
回す)。各 joint origin は URDF (operasim/assets/zx200/zx200.urdf) 由来の xyz オフセット + rpy 基準
ピッチを持つ。FK はこれを順に合成しバケット先端 (bucket_end) の body フレーム平面位置 (reach x,
height z) と先端ピッチを返す。

IK は固定関節角 (`_DIG_HOLD`) を Cartesian 目標駆動に置き換えるためのもの: 掘削点 (reach, depth) /
放土点 (荷台上の reach, height) を平面座標で与え、boom/arm/bucket 角を解く。オフセット+rpy 基準で
解析解は煩雑なので、**numpy のみの減衰最小二乗 (Levenberg-Marquardt 風)** で数値解を求め、関節
可動域にクランプする。irvs の excavate_simple (Cartesian 目標 + MoveIt2 IK) に相当する適応掘削を、
cap では軽量な平面 IK で実現する (yourdfpy/MoveIt2 への依存なし)。

座標系: body_link フレームの X-Z 平面。x=前方リーチ, z=body 原点基準の高さ (boom 取付 z=0.837)。
角度は URDF の joint 値 (boom/arm/bucket、rad)。FK は `arm_fk(boom,arm,bucket) -> (x,z,pitch)`。
"""

from __future__ import annotations

import math

import numpy as np

# URDF 由来の腕チェーン: (tx, tz, baseline_pitch_rad) を body→boom→arm→bucket→bucket_end の順。
# 各要素は親フレームでの並進 (tx,tz) と、その後に加わる基準ピッチ (rpy の pitch)。関節変数角は
# baseline に加算される (rpy も axis も Y 軸まわりなので和になる)。最後の bucket_end は fixed (角0)。
ARM_CHAIN: list[tuple[float, float, float]] = [
    (0.22767, 0.83669, 0.6108652382),   # boom_joint  (body_link frame)
    (4.78780, 2.99590, 0.2617993878),   # arm_joint   (boom_link frame)
    (1.89540, 2.18090, -0.3490658504),  # bucket_joint (arm_link frame)
    (1.20000, 1.00000, 0.0),            # bucket_end  (fixed, 先端)
]

# zx200 関節可動域 [rad] (boom, arm, bucket) — contract/machines/zx200.json と一致。
ARM_LIMITS: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
    (-1.2217304764, 0.9599310886),   # boom
    (0.7853981634, 2.5307274154),    # arm
    (-0.6108652382, 2.3736477827),   # bucket
)


def arm_fk(boom: float, arm: float, bucket: float) -> tuple[float, float, float]:
    """関節角 (rad) → バケット先端の body 平面位置 (reach x, height z) と先端ピッチ (rad)。"""
    angles = (boom, arm, bucket, 0.0)
    x = z = phi = 0.0
    for (tx, tz, base), a in zip(ARM_CHAIN, angles, strict=True):
        c, s = math.cos(phi), math.sin(phi)
        x += tx * c + tz * s
        z += -tx * s + tz * c
        phi += base + a
    return x, z, phi


def arm_chain_points(boom: float, arm: float, bucket: float) -> list[tuple[float, float]]:
    """関節角 → チェーン各点の body 平面位置 [(boom基部), (arm関節), (bucket関節), (爪先)]。

    bucket 関節 = 椀 (バケット本体) の吊り元。巻込み保持時の「椀がどこにあるか」は爪先でなく
    この点で判断する (over-bed チェック用)。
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
    """バケット先端を (x_target, z_target) [body 平面] へ運ぶ (boom, arm, bucket) を数値解する。

    pitch_target を与えると先端ピッチも合わせる (3 残差)、None なら位置のみ (2 残差、冗長は減衰で正則化)。
    関節可動域にクランプしつつ減衰最小二乗で反復。収束 (残差ノルム<tol) すれば角を、しなければ None。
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
        # 有限差分 Jacobian
        jac = np.zeros((len(r), 3))
        for k in range(3):
            dq = q.copy()
            dq[k] += eps
            jac[:, k] = (resid(dq) - r) / eps
        # 減衰最小二乗ステップ dq = (JᵀJ + λI)⁻¹ Jᵀ r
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
    """バケット角を固定し、boom+arm で先端を (x_target, z_target) へ運ぶ 2-DOF 位置 IK。

    掘削では「バケット姿勢 = 制御入力 (開いて貫入/閉じてすくう)、boom+arm = 先端位置決め」なので、
    bucket を固定して boom+arm を解くのが自然。位置 2 残差 × 2 自由度 = ほぼ確定で頑健。解けねば None。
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
