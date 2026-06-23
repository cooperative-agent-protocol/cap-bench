"""construction.load スキル — 油圧ショベルが運搬車へ積み込む (irvs 風 rich primitive)。

モーション: 掘削(すくう)→保持(持ち上げ)→旋回(運搬車方位へ)→放土(バケット開)→旋回戻し。
関節指令は **`hal.set_position` (→ `/<robot>/<joint>/cmd`)** で送る。OperaSim-PhysX の
JointPosController は prefab 上 `/<robot>/<short>/cmd` (zx200/boom/cmd 等) を subscribe するため、
`send_joint_setpoint` (→ `/setpoint`) で送ると購読者ゼロの topic に落ちてアームが凍結する
(積込が「動かないのに成功扱い」になる原因だった。dump.py と同じく /cmd 経路を使う)。
swing/boom/arm/bucket とも wait_until_joint_reached で追従確認する (best-effort)。
注: zx200 prefab の swing 関節は当初 twist 軸が Locked で一切動かなかった (どの指令も無効・常に
スポーン角)。OperaSim 側で boom と同じ Limited+±180° に修正済み。旋回は数秒かかるので timeout 長め。

土の物理転送は sim が持たないため、1 サイクルで運ぶ土量 `bucket_volume_m3` は **論理値**として
結果に載せ、実際の payload 加算は Site が skill 完了を観測して `WorldModel.load_truck` で行う
(掘削⇄積込⇄排土の土量は WorldModel が単一の真実として管理)。

params:
- swing_to_rad (default 1.2): 運搬車へ向ける swing 目標角 [rad]。
- swing_back_rad (default 0.0): 掘削方位へ戻す角 [rad]。
- bucket_volume_m3 (default 1.0): 1 杯の土量 (Site が積込量に使う)。
- dwell_sec (default 0.4): 各相の静定。
"""

from __future__ import annotations

import asyncio
import logging
import math

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.types import JointName, SkillName

from ._utils import SkillResult, SkillStatus, wait_until_joint_reached
from .base import ScriptedSkill

logger = logging.getLogger(__name__)

_SWING = JointName.SWING.value
_BOOM, _ARM, _BUCKET = JointName.BOOM.value, JointName.ARM.value, JointName.BUCKET.value

# zx200 デフォルト可動域 [rad] (contract/machines/zx200.json と一致)
_DEFAULT_LIMITS = {
    _BOOM: (-1.22, 0.96),
    _ARM: (0.79, 2.53),
    _BUCKET: (-0.61, 2.37),
}

# 掘削してバケットに土を保持するまでの相 (curl で閉じて保持)
_DIG_HOLD = [
    ("APPROACH", {_BOOM: -0.3, _ARM: 1.2, _BUCKET: 0.0}),
    ("PENETRATE", {_BOOM: 0.3, _ARM: 1.0, _BUCKET: 0.5}),
    ("SCOOP", {_ARM: 1.6, _BUCKET: 2.0}),    # すくって閉じる
    ("LIFT", {_BOOM: -0.8, _BUCKET: 2.0}),   # 持ち上げて保持
]
_BUCKET_OPEN = -0.5  # 放土時にバケットを開く角 (土を荷台へ落とす)
_MAX_BUCKETS = 12    # 1 WorkOrder で積む最大杯数 (安全上限。target/bucket が過大でも暴走しない)
# 放土前にバケットの**椀**を荷台の真上へ運ぶための先端目標。注意: arm_fk の「先端」= bucket_end (爪先)
# で、巻込み保持 (bucket=2.0) では**椀の吊り元 (bucket 関節) が爪先より ~1.3m 遠く・高く**にある。
# 爪先を bed 中心に置くと椀は奥の縁を越え、爪先高=縁+1m でも椀底は縁すれすれになる (実測で発覚)。
# → 爪先目標を「bed 中心より _BED_TIP_SETBACK_M 手前・_BED_RELEASE_AGL_M の高さ」に置くと、
#   椀が荷台スパン中央・椀底が縁+~1.2m になる (chain 計算: tip(4.2,3.8) → 関節(5.5, 4.7), 椀底≈3.5m)。
_BED_RELEASE_AGL_M = 3.8      # 爪先の地表からの高さ [m]
_BED_TIP_SETBACK_M = 0.8      # 爪先を bed 中心より手前に引く量 [m] (椀を bed 中心に乗せる)
_MIN_TIP_REACH_M = 3.4        # 爪先リーチ下限 [m] (これ未満は IK が窮屈/機体に寄りすぎる)
_DEFAULT_BED_DIST_M = 5.0     # bed_dist 未指定時 (= 既定積込距離 7.4 - bed offset 2.4)
# 旋回前 LIFT の固定キャリー姿勢 [rad]。掘削直後の低く伸びた保持姿勢のまま旋回するとバケットが
# 運搬車/荷台に当たる (実機観察)。旋回の前に boom を上げ (= 高く) ・arm を引き (= 手前に畳む) て、
# 小さく高い弧で旋回させ、旋回後に over-bed で伸ばして降ろす。IK 目標は窮屈で不成立になりやすいので
# 固定関節角を直接指令する (常に成立)。over-bed (boom~-1.03, arm~1.76) より boom 上・arm 引き。
_LIFT_BOOM_RAD = -1.05   # boom を上限近くへ (= バケットを高く持ち上げる)
_LIFT_ARM_RAD = 1.25     # arm を引き (= バケットを手前に畳む。over-bed の 1.76 より小)

LOAD_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "swing_to_rad": {"type": "number", "default": 1.2,
                         "description": "Swing angle toward the receiver truck [rad], open-loop."},
        "swing_back_rad": {"type": "number", "default": 0.0,
                           "description": "Swing angle back toward the digging direction [rad]."},
        "bed_dist_m": {"type": "number", "default": _DEFAULT_BED_DIST_M,
                       "description": "Horizontal reach from the loader to the receiver bed [m]. After swinging, "
                                      "the arm extends (IK) to this reach so the bucket is over the bed before release."},
        "bucket_volume_m3": {"type": "number", "default": 1.0,
                             "description": "Logical soil volume per bucket."},
        "target_volume_m3": {"type": "number", "default": 0.0,
                             "description": "Target loading volume [m3]. If >0, load multiple buckets up to that target "
                                            "in one task. If 0, load one bucket."},
        "dwell_sec": {"type": "number", "default": 0.4},
        "dig_reach": {"type": "number", "default": 6.0,
                      "description": "Forward horizontal reach to the dig point [m]. IK solves the arm pose."},
        "dig_depth": {"type": "number", "default": 3.5,
                      "description": "Dig depth below the nominal ground level [m]."},
    },
}


def _clamp(joint: str, val: float, limits: dict[str, tuple[float, float]]) -> float:
    lo, hi = limits.get(joint, (-1e9, 1e9))
    return max(lo, min(hi, val))


async def _one_scoop(
    hal: JointCommandInterface,
    params: dict,
    limits: dict[str, tuple[float, float]],
    dwell: float,
    observe: set[str],
    abort: asyncio.Event | None,
) -> SkillResult | None:
    """1 杯分の motion (掘削→保持→運搬車方位へ旋回→放土→旋回戻し)。

    成功なら None、中断なら CANCELLED の SkillResult を返す。関節整定は best-effort
    (Unity の関節は精密整定しない。土搬送は論理 payload なので整定不要)、中断のみ尊重。
    """
    # 1. 掘削して保持 — 適応掘削 (IK 駆動): dig_reach/dig_depth から掘削アークを IK で生成、
    #    解けねば固定角 _DIG_HOLD にフォールバック (掘る位置・深さに腕が追従。excavate と共有)。
    from .excavate import _ik_phases
    dig_phases = _ik_phases(float(params.get("dig_reach", 6.0)),
                            float(params.get("dig_depth", 3.5)), limits) or _DIG_HOLD
    for phase, targets in dig_phases:
        if abort is not None and abort.is_set():
            return SkillResult(status=SkillStatus.CANCELLED, detail=f"load aborted at {phase}")
        for joint, raw in targets.items():
            hal.set_position(joint, _clamp(joint, raw, limits))
        for joint, raw in targets.items():
            ok = await wait_until_joint_reached(
                hal, joint, _clamp(joint, raw, limits),
                tolerance_rad=0.3, timeout_sec=4.0, abort=abort,
            )
            if abort is not None and abort.is_set():
                return SkillResult(status=SkillStatus.CANCELLED, detail=f"aborted in {phase}")
            if not ok:
                logger.info("[load] %s: %s 未整定 (best-effort 継続)", phase, joint)
        await asyncio.sleep(dwell)

    # 1b. 旋回前 LIFT: 掘削直後の低く伸びた保持姿勢のまま旋回するとバケットが運搬車/荷台に当たる
    #     (zx200 を実機観察して判明: 旋回弧でバケットが低く外側 = 荷台位置を掃く)。boom を上げ arm を
    #     引いて (= バケットを高く手前に畳む) 小さく高い弧で旋回させ、旋回後に over-bed で降ろす。IK 目標
    #     は窮屈で不成立になりやすいので固定関節角を直接指令する (常に成立し、fallback に落ちない)。
    _lift_targets = ((_BOOM, _LIFT_BOOM_RAD), (_ARM, _LIFT_ARM_RAD), (_BUCKET, 2.0))
    for _j, _raw in _lift_targets:
        hal.set_position(_j, _clamp(_j, _raw, limits))
    for _j, _raw in _lift_targets:
        await wait_until_joint_reached(hal, _j, _clamp(_j, _raw, limits),
                                       tolerance_rad=0.3, timeout_sec=4.0, abort=abort)
    logger.info("[load] pre-swing lift: boom=%.2f arm=%.2f bucket=2.0 (high carry, clear bed during swing)",
                _clamp(_BOOM, _LIFT_BOOM_RAD, limits), _clamp(_ARM, _LIFT_ARM_RAD, limits))
    if abort is not None and abort.is_set():
        return SkillResult(status=SkillStatus.CANCELLED, detail="load aborted before swing")
    await asyncio.sleep(dwell)

    # 2. 運搬車方位へ旋回。swing も JointPosController 駆動 (zx200 prefab の swing 関節ロック解除済み)
    #    なので boom 等と同じく到達を待つ (best-effort: 90° 旋回は数秒かかるので timeout は長め)。
    if _SWING in observe:
        swing_to = float(params.get("swing_to_rad", 1.2))
        hal.set_position(_SWING, swing_to)
        ok = await wait_until_joint_reached(hal, _SWING, swing_to,
                                            tolerance_rad=0.15, timeout_sec=12.0, abort=abort)
        if abort is not None and abort.is_set():
            return SkillResult(status=SkillStatus.CANCELLED, detail="load aborted during swing")
        if not ok:
            logger.info("[load] swing 未整定 (best-effort 継続)")
    await asyncio.sleep(max(dwell, 1.0))

    # 2b. バケットを荷台の真上へ運ぶ: 旋回方位は合っているので、アームを bed_dist まで IK で伸ばし
    #     (バケットは巻込み保持のまま) 先端を荷台上面のクリアランス高へ置く。これをやらないと固定 LIFT 姿勢の
    #     ままリーチ不足で荷台手前に落とす (未熟モーション)。IK 不成立時は従来の LIFT 保持にフォールバック。
    from .excavate import _Z_GROUND, solve_boom_arm
    bed_dist = float(params.get("bed_dist_m", _DEFAULT_BED_DIST_M))
    lim3 = (limits.get(_BOOM, (-1.22, 0.96)), limits.get(_ARM, (0.79, 2.53)), limits.get(_BUCKET, (-0.61, 2.37)))
    over_bed = solve_boom_arm(max(_MIN_TIP_REACH_M, bed_dist - _BED_TIP_SETBACK_M),
                              _Z_GROUND + _BED_RELEASE_AGL_M, _clamp(_BUCKET, 2.0, limits),
                              limits=lim3, seed=(-1.0, 1.3))
    if over_bed is not None:
        boom_b, arm_b = over_bed
        hal.set_position(_BOOM, _clamp(_BOOM, boom_b, limits))
        hal.set_position(_ARM, _clamp(_ARM, arm_b, limits))
        for joint, raw in ((_BOOM, boom_b), (_ARM, arm_b)):
            await wait_until_joint_reached(hal, joint, _clamp(joint, raw, limits),
                                           tolerance_rad=0.3, timeout_sec=4.0, abort=abort)
        logger.info("[load] reached over bed: bed_dist=%.1fm boom=%.2f arm=%.2f", bed_dist, boom_b, arm_b)
    else:
        logger.info("[load] over-bed IK 不成立 (bed_dist=%.1f) — LIFT 保持で放土", bed_dist)
    await asyncio.sleep(dwell)

    # 2c. over-bed チェック (決定論 verify-before-release): 自機 world pose + swing/boom/arm 実測値
    #     + FK から**椀 (bucket 関節)** の世界 XY を計算し、site が実停車 pose から出した荷台中心
    #     (bed_center_x/y) との方位ズレを検証。閾値超なら swing を 1 回だけトリム補正して再確認。
    #     放土 (不可逆) の直前に世界モデル由来の幾何で裏取りする — 経路の feasibility gate と同型。
    #     検証器自体は best-effort: どんな例外でも放土本体を止めない (try/except で隔離)。
    try:
        bx_raw, by_raw = params.get("bed_center_x"), params.get("bed_center_y")
        pose_fn = getattr(hal, "get_world_pose", None)
        wp = pose_fn() if (bx_raw is not None and by_raw is not None
                           and over_bed is not None and pose_fn is not None) else None
        if wp is not None:
            from ._kinematics import arm_chain_points
            bx, by = float(bx_raw), float(by_raw)

            def _bowl_err() -> tuple[float, float]:
                """(方位ズレ rad, 横ズレ m) を返す。横ズレ = 椀から荷台中心までの接線方向距離。"""
                mx, my, myaw = float(wp["x"]), float(wp["y"]), float(wp["yaw"])
                sw = hal.get_position(_SWING)
                bowl_x, _ = arm_chain_points(hal.get_position(_BOOM), hal.get_position(_ARM), 2.0)[2]
                head = myaw + sw
                wx = mx + bowl_x * math.cos(head)
                wy = my + bowl_x * math.sin(head)
                d = math.atan2(by - my, bx - mx) - math.atan2(wy - my, wx - mx)
                d = math.atan2(math.sin(d), math.cos(d))
                return d, abs(d) * max(bowl_x, 1e-6)

            d_psi, lat = _bowl_err()
            # 計装: 規約バグの切り分け用に中間値を全部残す (machine pose/yaw, swing 実測, 椀世界座標, 荷台中心)
            _sw = hal.get_position(_SWING)
            _bowl_x, _ = arm_chain_points(hal.get_position(_BOOM), hal.get_position(_ARM), 2.0)[2]
            logger.info("[load] over-bed dbg: m=(%.2f,%.2f yaw=%.3f) swing_fb=%.3f bowl_reach=%.2f "
                        "bowl_world=(%.2f,%.2f) bed=(%.2f,%.2f) d_psi=%+.3f",
                        float(wp["x"]), float(wp["y"]), float(wp["yaw"]), _sw, _bowl_x,
                        float(wp["x"]) + _bowl_x * math.cos(float(wp["yaw"]) + _sw),
                        float(wp["y"]) + _bowl_x * math.sin(float(wp["yaw"]) + _sw),
                        bx, by, d_psi)
            if abs(d_psi) > 0.04 and _SWING in observe:  # 横ズレ ~0.2m 超なら 1 回トリム
                trim_to = hal.get_position(_SWING) + d_psi
                logger.info("[load] over-bed check: lateral=%.2fm — swing trim %+.3frad", lat, d_psi)
                hal.set_position(_SWING, trim_to)
                await wait_until_joint_reached(hal, _SWING, trim_to,
                                               tolerance_rad=0.08, timeout_sec=8.0, abort=abort)
                d_psi, lat = _bowl_err()
            logger.info("[load] over-bed check: lateral=%.2fm (%s)", lat,
                        "PASS" if lat <= 0.6 else "RESIDUAL — best-effort 放土")
    except Exception:  # noqa: BLE001 - 検証は補助。失敗しても放土は続行
        logger.warning("[load] over-bed check failed (best-effort skip)", exc_info=True)

    # 3. 放土 (バケットを開いて荷台へ落とす)
    if abort is not None and abort.is_set():
        return SkillResult(status=SkillStatus.CANCELLED, detail="load aborted before release")
    hal.set_position(_BUCKET, _clamp(_BUCKET, _BUCKET_OPEN, limits))
    await wait_until_joint_reached(
        hal, _BUCKET, _clamp(_BUCKET, _BUCKET_OPEN, limits),
        tolerance_rad=0.3, timeout_sec=6.0, abort=abort,
    )
    await asyncio.sleep(dwell)

    # 4. 掘削方位へ旋回戻し (到達待ちは次 scoop の掘削が兼ねるので best-effort 短め)
    if _SWING in observe:
        swing_back = float(params.get("swing_back_rad", 0.0))
        hal.set_position(_SWING, swing_back)
        await wait_until_joint_reached(hal, _SWING, swing_back,
                                       tolerance_rad=0.15, timeout_sec=12.0, abort=abort)
    await asyncio.sleep(dwell)
    return None


async def execute_load(
    hal: JointCommandInterface,
    params: dict,
    *,
    joint_limits: dict[str, tuple[float, float]] | None = None,
    abort: asyncio.Event | None = None,
) -> SkillResult:
    """運搬車を満載にする (実機オペレータが荷台を見ながら満載まで何杯も積むのに対応)。

    target_volume_m3 > 0 なら bucket_volume_m3 杯ずつ ceil(target/bucket) 回 (最大 _MAX_BUCKETS) 積み、
    1 回の load WorkOrder で満載にする。0 なら 1 杯のみ。
    役割分担: 「満載にせよ」= Site(戦略)、「何杯どう積むか」= 機体(戦術) という人間の現場に一致。
    """
    limits = joint_limits or _DEFAULT_LIMITS
    dwell = float(params.get("dwell_sec", 0.4))
    bucket = float(params.get("bucket_volume_m3", 1.0))
    target = float(params.get("target_volume_m3", 0.0))
    observe = set(hal.get_joint_names())
    if not ({_BOOM, _ARM, _BUCKET} & observe):
        return SkillResult(status=SkillStatus.FAILED,
                           detail=f"load joints not on HAL (joints={sorted(observe)})")

    n_scoops = max(1, min(_MAX_BUCKETS, math.ceil(target / max(bucket, 1e-3)))) if target > 0 else 1
    loaded = 0.0
    for i in range(n_scoops):
        st = await _one_scoop(hal, params, limits, dwell, observe, abort)
        if st is not None:
            return st  # CANCELLED (best-effort 中断)
        loaded += bucket
        logger.info("[load] bucket %d/%d 完了 (累計 %.2f m3)", i + 1, n_scoops, loaded)

    logger.info("[load] loaded ~%.2f m3 (%d 杯, target=%.2f)", loaded, n_scoops, target)
    return SkillResult(status=SkillStatus.SUCCEEDED,
                       detail=f"loaded {loaded:.2f} m3 ({n_scoops} buckets)")


def make_load_skill(joint_limits: dict[str, tuple[float, float]] | None = None) -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.LOAD,
        description="Load the receiver truck with the excavator. If target_volume_m3 is provided, load multiple "
                    "buckets to reach the target in one call; repeated calls are unnecessary.",
        input_schema=LOAD_INPUT_SCHEMA,
        fn=execute_load,
        bound={"joint_limits": joint_limits} if joint_limits else {},
    )
