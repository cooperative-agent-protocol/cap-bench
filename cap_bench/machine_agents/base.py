"""CAP Machine Agent の共通基盤。

cap-sdk の `MachineAgentClient` を直接使うのではなく、operasim 用にひとつ層を挟む:
- HAL を構築 (`Ros2OperasimHal`)
- スキル名 → async function のディスパッチテーブルを持つ
- WorkOrder 受信 → スキル実行 → ack/progress を返す
- Heartbeat / Manifest はサブクラスが define する
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any

from cap.v0.core import common_pb2, machine_agent_pb2, runtime_pb2
from cap_sdk.client import MachineAgentClient
from cap_sdk.frame import (
    make_header,
    wrap_handover_event,
    wrap_progress_event,
    wrap_safety_event,
    wrap_work_order_ack,
)
from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.contract.typed_invocation import work_order_params
from cap_bench.machine_agents.preflight import validate_skill_preflight
from cap_bench.settings import CapSettings
from cap_bench.skills import Skill
from cap_bench.skills._utils import SkillResult, SkillStatus
from cap_bench.types import HalBackend, MachineMode

logger = logging.getLogger(__name__)

# 後方互換: 旧来の関数ハンドラ型 (現在は Skill オブジェクトを使う)
SkillHandler = Callable[[JointCommandInterface, dict[str, str]], Awaitable[SkillResult]]

# world フレーム既定 geofence: 作業域が原点から離れていても誤 trip しない広域境界。
# gross runaway のみ捕捉する。現場ごとの作業域は CAP_GEOFENCE (= zones と同じ world 系) で絞る。
_GEOFENCE_DEFAULT: tuple[float, float, float, float] = (-300.0, -300.0, 300.0, 300.0)


def _geofence_from_env() -> tuple[float, float, float, float]:
    """CAP_GEOFENCE="xmin,ymin,xmax,ymax" (world 座標) を読む。未設定/不正なら広域既定。

    safety は world 絶対 pose (RTK GNSS 相当) で判定するので、geofence も zones と同じ world 系で
    与える。旧 odom 前提の原点中心 ±50 を world 作業域 (原点から数十m) に当てると誤発報するため、
    deployment ごとに env で供給する (CAP_SITE_ZONES と同じ運用)。
    """
    raw = os.getenv("CAP_GEOFENCE", "").strip()
    if raw:
        try:
            parts = [float(v) for v in raw.split(",")]
            if len(parts) == 4:
                return (parts[0], parts[1], parts[2], parts[3])
            logger.warning("[safety] CAP_GEOFENCE は4値 (xmin,ymin,xmax,ymax) 必須: %r — 既定使用", raw)
        except ValueError:
            logger.warning("[safety] CAP_GEOFENCE 解釈失敗: %r — 既定使用", raw)
    return _GEOFENCE_DEFAULT


# coordinator が決定論的に発動する skill (LLM serve に依存しない、cooperative/decentralized.py 参照)。
# loader の充填はこれに該当する: cognitive モードでも tactical LLM に実行させると、LLM が積込前に
# 車体を運搬車側へ寄せる plan_path+move を挟み、固定であるべき loader が場内を徘徊して積込ジオメトリ
# を壊す (実機で観測)。これらは常に deterministic に (swing のみの execute_load) 実行し、車体を動かさない。
_COORDINATOR_ACTUATED_SKILLS = frozenset({"construction.load"})


class CapConstructionMachineAgent:
    """operasim 用 CAP Machine Agent の共通実装。

    サブクラスが以下を提供する:
    - machine_id, machine_type (CAP enum), joint_names (HAL に渡す)
    - skills: dict[str (CAP skill 名), SkillHandler]
    - build_manifest() / build_heartbeat() (オプション、デフォルト実装あり)
    """

    machine_id: str = ""
    machine_type: int = common_pb2.MACHINE_TYPE_UNSPECIFIED
    joint_names: list[str] = []
    skills: dict[str, Skill] = {}
    site_agent_id: str = "site-agent-01"
    hal_profile: str = "cap-pangaea/operasim-ros2"
    software_version: str = "0.1.0"

    def __init__(
        self,
        server_address: str = "localhost:50051",
        *,
        hal: JointCommandInterface | None = None,
        model_client: Any | None = None,
    ):
        self._server_address = server_address
        self._settings = CapSettings.from_env()
        # CAP_MACHINE_MODE: deterministic (単一 skill 実行, 既定) | cognitive (戦術 ReAct)
        self._mode = self._settings.machine_mode
        self._model_client = model_client  # cognitive 用 (テストで FakeModelClient を inject 可)
        self._abort: asyncio.Event | None = None
        # contract registry (safety 閾値 / joint 解決)。失敗しても deterministic は動かす。
        try:
            from cap_bench.contract import build_registry
            self._registry = build_registry()
        except Exception:  # noqa: BLE001
            logger.warning("[%s] contract registry unavailable; safety uses defaults", self.machine_id)
            self._registry = None
        # HAL を生成 (テスト時はモックを inject 可能)。
        # env CAP_HAL_BACKEND={"http"|"ros2"} で切替 (default: http)。
        # macOS の DDS 制限 (Tahoe + RoboStack) を回避するため http を default に。
        if hal is None:
            if self._settings.hal_backend is HalBackend.ROS2:
                from cap_bench.hal.ros2_operasim_hal import Ros2OperasimHal
                self._hal: JointCommandInterface = Ros2OperasimHal(
                    robot_id=self.machine_id,
                    joint_names=self.joint_names,
                )
            else:
                # default: HTTP HAL (pangaea/operasim の HTTP bridge と接続)
                from cap_bench.hal.http_operasim_hal import HttpOperasimHal
                self._hal = HttpOperasimHal(
                    robot_id=self.machine_id,
                    joint_names=self.joint_names,
                    base_url=self._settings.pangaea_url,
                )
        else:
            self._hal = hal
        self._client: MachineAgentClient | None = None
        self._telemetry: Any = None  # dashboard TelemetrySink (run() で生成、cognitive 推論ログを配信)
        # CAP 調整層クライアント (run() で client 接続後に生成)。共有資源の予約 + 他機との握手。
        self._coord: Any = None
        # pangaea path-planning oracle is out of scope for the offline benchmark
        # (scripted machines move in straight lines); the cooperative cycle tolerates None.
        self._plan_oracle = None
        # 現在実行中の skill task (キャンセル用)
        self._running_skill: asyncio.Task[Any] | None = None

    # ── manifest / heartbeat (override 可能) ────────────────────────────
    def build_manifest(self) -> machine_agent_pb2.CapabilityManifest:
        return machine_agent_pb2.CapabilityManifest(
            machine_id=self.machine_id,
            machine_type=self.machine_type,
            capabilities=[machine_agent_pb2.Capability(skill=name) for name in self.skills],
            current_mode=common_pb2.MACHINE_MODE_SUPERVISED_AUTONOMY,
            hal_profile=self.hal_profile,
            software_version=self.software_version,
        )

    def build_heartbeat(self) -> machine_agent_pb2.Heartbeat:
        return machine_agent_pb2.Heartbeat(
            machine_id=self.machine_id,
            current_mode=common_pb2.MACHINE_MODE_SUPERVISED_AUTONOMY,
            healthy=True,
            estop_active=False,
            fuel_or_battery_percent=100.0,
        )

    # ── on_frame: Site Agent からのメッセージ処理 ──────────────────────
    async def on_frame(self, frame: runtime_pb2.CapFrame) -> Any:
        if frame.HasField("work_order"):
            return await self._on_work_order(frame)
        if frame.HasField("cancel_work_order"):
            self._on_cancel_work_order(frame.cancel_work_order)
            return None
        if frame.HasField("mode_command"):
            mc = frame.mode_command
            logger.info(
                "[%s] ModeCommand received: target=%s",
                self.machine_id, common_pb2.MachineMode.Name(mc.target_mode),
            )
        if frame.HasField("reservation_status") and self._coord is not None:
            self._coord.on_reservation_status(frame.reservation_status)
        if frame.HasField("agent_dialogue") and self._coord is not None:
            self._coord.on_dialogue(frame.agent_dialogue)
        return None

    async def _on_work_order(self, frame: runtime_pb2.CapFrame) -> Any:
        wo = frame.work_order
        sender = frame.header.sender_id
        logger.info(
            "[%s] WorkOrder received: task=%s skill=%s from=%s",
            self.machine_id, wo.task_id, wo.skill, sender,
        )

        # deterministic モードでは未知 skill を即 reject。cognitive モードでは
        # LLM が複数 skill を選べるため、requested_skill が未登録でも受理する。
        if self._mode is not MachineMode.COGNITIVE and self.skills.get(wo.skill) is None:
            logger.warning("[%s] unknown skill: %s", self.machine_id, wo.skill)
            header = make_header(sender_id=self.machine_id, receiver_id=sender)
            ack = machine_agent_pb2.WorkOrderAck(
                task_id=wo.task_id,
                decision=machine_agent_pb2.WorkOrderAck.DECISION_REJECTED,
                reason=f"skill '{wo.skill}' is not supported",
            )
            return wrap_work_order_ack(header, ack)

        # ACK (DECISION_ACCEPTED) を即返し、実行は別タスクで走らせる
        header = make_header(sender_id=self.machine_id, receiver_id=sender)
        ack = machine_agent_pb2.WorkOrderAck(
            task_id=wo.task_id,
            decision=machine_agent_pb2.WorkOrderAck.DECISION_ACCEPTED,
        )
        self._abort = asyncio.Event()
        self._running_skill = asyncio.create_task(self._run_work_order(wo, sender))
        return wrap_work_order_ack(header, ack)

    async def _run_work_order(self, wo: Any, sender: str) -> None:
        """safety 層を並走させつつ deterministic / cognitive 実行を行い、終端 progress を送る。"""
        abort = self._abort or asyncio.Event()
        safety_task = self._start_safety(abort, wo.task_id, sender)
        try:
            # coordinator-actuated な skill (loader の充填等) は cognitive モードでも deterministic 実行:
            # LLM に積込前の車体移動を挟ませない (固定 loader が徘徊するのを防ぐ)。
            force_det = wo.skill in _COORDINATOR_ACTUATED_SKILLS
            if self._mode is MachineMode.COGNITIVE and not force_det:
                result = await self._run_cognitive(wo, sender, abort)
            else:
                if force_det:
                    logger.info("[%s] skill '%s' を deterministic 実行 (coordinator-actuated, 車体移動なし)",
                                self.machine_id, wo.skill)
                result = await self._run_skill_deterministic(wo, abort)
        except asyncio.CancelledError:
            result = SkillResult(status=SkillStatus.CANCELLED, detail="work order cancelled")
        except Exception as exc:  # noqa: BLE001 - 異常系
            logger.exception("[%s] work order execution crashed", self.machine_id)
            result = SkillResult(status=SkillStatus.FAILED, detail=f"exception: {exc}")
        finally:
            if safety_task is not None:
                safety_task.cancel()
        await self._emit_progress(wo.task_id, sender, result)

    def _start_safety(self, abort: asyncio.Event, task_id: str = "", sender: str = "") -> asyncio.Task[Any] | None:
        try:
            from cap_bench.contract import SafetyLimits
            from cap_bench.machine_agents.safety import SafetyMonitor
            limits = self._registry.safety(self.machine_id) if self._registry else SafetyLimits()

            def _on_trip(trip: Any) -> None:
                # safety trip を CAP イベントへ昇格: SafetyEvent (危険報告) + HandoverEvent (teleop 要求)。
                asyncio.create_task(self._emit_safety_handover(task_id, sender, trip))

            mon = SafetyMonitor(self._hal, self.machine_id, abort, limits=limits,
                                geofence=_geofence_from_env(), on_trip=_on_trip)
            return asyncio.create_task(mon.watch())
        except Exception:  # noqa: BLE001
            logger.exception("[%s] safety monitor failed to start", self.machine_id)

    async def _emit_safety_handover(self, task_id: str, sender: str, trip: Any) -> None:
        """safety trip を CAP の SafetyEvent + HandoverEvent として Site へ報告する。

        自律で復帰不能な安全事象 (geofence/slope/estop) なので、motion を止めた事実 (SafetyEvent) と
        teleop への引き継ぎ要求 (HandoverEvent, operator_required) を上げる。
        """
        if self._client is None:
            return
        from cap.v0.core import events_pb2
        reason = getattr(trip, "reason", "safety")
        detail = getattr(trip, "detail", "")
        recv = sender or self.site_agent_id
        hreason = {
            "estop": events_pb2.HANDOVER_REASON_ESTOP_ACTIVE,
            "geofence": events_pb2.HANDOVER_REASON_SAFETY_EVENT,
            "slope": events_pb2.HANDOVER_REASON_SAFETY_EVENT,
        }.get(reason, events_pb2.HANDOVER_REASON_SAFETY_EVENT)
        try:
            se = events_pb2.SafetyEvent(
                machine_id=self.machine_id, task_id=task_id, event_type=reason,
                severity=common_pb2.FAULT_SEVERITY_CRITICAL, summary=detail, motion_inhibited=True)
            await self._client.send(wrap_safety_event(make_header(sender_id=self.machine_id, receiver_id=recv), se))
            he = events_pb2.HandoverEvent(
                machine_id=self.machine_id, task_id=task_id,
                requested_mode=common_pb2.MACHINE_MODE_TELEOP, reason=f"safety trip: {reason} — {detail}",
                operator_required=True, handover_reason=hreason,
                handover_severity=events_pb2.HANDOVER_SEVERITY_OPERATOR_REQUIRED)
            await self._client.send(wrap_handover_event(make_header(sender_id=self.machine_id, receiver_id=recv), he))
            logger.info("[%s] emitted SafetyEvent + HandoverEvent (reason=%s)", self.machine_id, reason)
        except Exception:  # noqa: BLE001
            logger.exception("[%s] safety/handover emit failed", self.machine_id)
            return None

    async def _run_skill_deterministic(self, wo: Any, abort: asyncio.Event) -> SkillResult:
        skill = self.skills.get(wo.skill)
        if skill is None:
            return SkillResult(status=SkillStatus.FAILED, detail=f"unknown skill '{wo.skill}'")
        params = work_order_params(wo)
        preflight = validate_skill_preflight(self._hal, wo.skill, params)
        if preflight is not None:
            return preflight
        return await skill.run(self._hal, params, abort=abort)

    async def _run_cognitive(self, wo: Any, sender: str, abort: asyncio.Event) -> SkillResult:
        from cap_bench.machine_agents.cognitive import run_cognitive_loop
        model = self._model_client
        if model is None:
            from cap_bench.agent import AnthropicModelClient
            model = AnthropicModelClient()
            self._model_client = model

        def report_cb(ratio: float, summary: str) -> None:
            asyncio.create_task(self._emit_running(wo.task_id, sender, ratio, summary))

        return await run_cognitive_loop(
            self._hal, self.machine_id, self.skills, wo, abort,
            model=model, model_name=self._settings.machine_model, report_cb=report_cb,
            telemetry=self._telemetry,
            # 共有キャンバスは dashboard をリレーに使う (Site が push, ここで GET)。
            canvas_url=self._settings.dashboard_url,
            # CAP 調整層クライアント: cognitive が予約/握手 tool で使う。
            coord=self._coord,
            # 経路生成は pangaea oracle のみ。無効/不可なら plan_path が失敗し、local planner へは切り替えない。
            plan_oracle=self._plan_oracle,
        )

    async def _emit_running(self, task_id: str, sender: str, ratio: float, summary: str) -> None:
        # report_cb から fire-and-forget タスクとして起動されるため、send 失敗を自己ガードする
        # (投げっぱなしタスクの例外は asyncio に消えアプリ logger に乗らない。_emit_safety_handover と同様)。
        if self._client is None:
            return
        from cap.v0.core import events_pb2
        header = make_header(sender_id=self.machine_id, receiver_id=sender)
        ev = events_pb2.ProgressEvent(
            task_id=task_id, machine_id=self.machine_id,
            state=common_pb2.TASK_STATE_RUNNING, completion_ratio=float(ratio), summary=summary,
        )
        try:
            await self._client.send(wrap_progress_event(header, ev))
        except Exception:  # noqa: BLE001 - 途中経過 progress の送信失敗は致命でない (本体 WorkOrder は継続)
            logger.exception("[%s] running-progress emit failed (task=%s)", self.machine_id, task_id)

    async def _emit_progress(self, task_id: str, sender: str, result: SkillResult) -> None:
        if self._client is None:
            return
        # ProgressEvent (events.proto) は state (TaskState enum) + summary を持つ。
        # TaskState は common.proto で定義: TASK_STATE_SUCCEEDED / FAILED / CANCELLED 等。
        # Phase 1 では FINAL 状態のみ送る。
        from cap.v0.core import events_pb2
        header = make_header(sender_id=self.machine_id, receiver_id=sender)
        state_map = {
            SkillStatus.SUCCEEDED: common_pb2.TASK_STATE_SUCCEEDED,
            SkillStatus.FAILED: common_pb2.TASK_STATE_FAILED,
            SkillStatus.TIMEOUT: common_pb2.TASK_STATE_FAILED,
            SkillStatus.CANCELLED: common_pb2.TASK_STATE_CANCELLED,
        }
        ev = events_pb2.ProgressEvent(
            task_id=task_id,
            machine_id=self.machine_id,
            state=state_map[result.status],
            completion_ratio=1.0 if result.status == SkillStatus.SUCCEEDED else 0.0,
            summary=result.detail,
        )
        await self._client.send(wrap_progress_event(header, ev))
        logger.info(
            "[%s] task=%s skill done: %s — %s",
            self.machine_id, task_id, result.status.value, result.detail,
        )

    def _on_cancel_work_order(self, cancel: Any) -> None:
        logger.info("[%s] CancelWorkOrder: task=%s", self.machine_id, cancel.task_id)
        # まず graceful に abort (skill / ReAct / safety が観測) → 続けて hard cancel
        if self._abort is not None:
            self._abort.set()
        if self._running_skill is not None and not self._running_skill.done():
            self._running_skill.cancel()

    # ── 起動 / 停止 ──────────────────────────────────────────────────────
    async def run(self) -> None:
        # boot-time contract 検証 (strict 配備なら ERROR で停止)
        try:
            from cap_bench.contract import validate_or_raise
            if self._registry is not None:
                validate_or_raise(self._registry)
        except Exception:  # noqa: BLE001
            if self._settings.validation_strict:
                raise
            logger.exception("[%s] contract validation issue (non-strict: continuing)", self.machine_id)
        # dashboard telemetry (cognitive 推論ログ配信)。CAP_DASHBOARD_URL 未設定なら no-op。
        from cap_bench.dashboard import TelemetrySink
        self._telemetry = TelemetrySink(self._settings.dashboard_url or None, self.machine_id, "machine")
        self._telemetry.start()
        self._client = MachineAgentClient(
            machine_id=self.machine_id,
            site_agent_id=self.site_agent_id,
            server_address=self._server_address,
            manifest=self.build_manifest(),
            heartbeat_fn=self.build_heartbeat,
            on_frame=self.on_frame,
        )
        # CAP 調整層: 共有資源の予約 + 他機との握手 (client.send で frame を上げ、on_frame で status/dialogue を受ける)
        from cap_bench.coordination import MachineCoordinationClient
        self._coord = MachineCoordinationClient(self.machine_id, self.site_agent_id, self._client.send)
        logger.info(
            "[%s] connecting to %s as %s",
            self.machine_id, self._server_address, self.__class__.__name__,
        )
        try:
            await self._client.run()
        finally:
            if self._telemetry is not None:
                await self._telemetry.aclose()
            if self._plan_oracle is not None:
                await self._plan_oracle.aclose()


def parse_common_args() -> tuple[str, str]:
    """CLI 共通引数 (--server / --robot-id) を解析する。

    Returns:
        (server_address, robot_id_override or "")
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--server",
        default=os.environ.get("CAP_SERVER", "localhost:50051"),
        help="Site Agent gRPC エンドポイント (env: CAP_SERVER)",
    )
    parser.add_argument(
        "--robot-id",
        default="",
        help="operasim 機体 ID を上書き (省略時は機種既定値)",
    )
    args = parser.parse_args()
    return args.server, args.robot_id
