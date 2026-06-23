"""CAP_* 環境変数 / エンドポイント / モデル ID を 1 つの pydantic モデルに集約。

各所に散らばった `os.environ.get("CAP_...", default)` を typed な SSoT にする。
env 名の typo はここだけ見れば分かり、default の不整合も防げる。
"""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict

from cap_bench.types import HalBackend, MachineMode

# モデル ID (Anthropic)。Site=戦略 (高性能), Machine=戦術 (高速)。
DEFAULT_SITE_MODEL = "claude-sonnet-4-6"
DEFAULT_MACHINE_MODEL = "claude-haiku-4-5-20251001"

# ネットワーク既定 (operasim HTTP / fusion_viz ingest / pathplan oracle / CAP gRPC)
DEFAULT_OPERASIM_PORT = 8100
DEFAULT_FUSION_VIZ_PORT = 8101
DEFAULT_PATHPLAN_PORT = 8102
DEFAULT_CAP_PORT = 50051


def _truthy(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "")


def _csv_items(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


class CapSettings(BaseModel):
    """実行時設定。`CapSettings.from_env()` で env から構築する。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hal_backend: HalBackend = HalBackend.HTTP
    machine_mode: MachineMode = MachineMode.DETERMINISTIC
    deployment: str = "mac-local"
    validation_strict: bool = False

    cap_server: str = f"localhost:{DEFAULT_CAP_PORT}"
    cap_port: int = DEFAULT_CAP_PORT
    pangaea_url: str = f"http://localhost:{DEFAULT_OPERASIM_PORT}"

    fusion_viz_enabled: bool = True
    fusion_viz_url: str = f"http://localhost:{DEFAULT_FUSION_VIZ_PORT}"

    # ダッシュボード (NL 指示 + 思考ログ, :8200)。"" なら telemetry/goal-poll を無効化。
    dashboard_url: str = ""

    # pangaea 経路計画オラクル (in-process 既定 / pathplan addon :8102)。無効 or 到達不可なら plan_path は失敗。
    pangaea_planner_enabled: bool = True
    pangaea_plan_url: str = f"http://localhost:{DEFAULT_PATHPLAN_PORT}"

    # 現場地形 (DEM)。"" / "flat" / "slope:<deg>[:<heading>]" / "*.npy" / "*.csv"。
    # 地形が入ると fused terrain の worst_slope と canvas no-go に使われる。
    site_terrain: str = ""
    terrain_no_go_slope_deg: float = 30.0
    terrain_no_go_tile_m: float = 2.0
    terrain_no_go_max_obstacles: int = 512
    # 斜度を評価する空間スケール [m]。DEM セル (0.5m) 単位の生勾配は車体下の微地形 (0.3m の段差で
    # ~30deg) を no-go と誤検出するので、車体スケール (~3m) に平滑化してから斜度を測る。0/負で平滑化なし。
    terrain_no_go_eval_scale_m: float = 3.0

    # Agent を起動していないが Unity/現場には存在する機体。Site/Fusion が read-only で pose を購読し、
    # fleet/canvas に machine obstacle として載せる。後で Machine Agent を追加すると同じ id が active になる。
    observed_machines: tuple[str, ...] = ()

    # 平均場制御 (major-minor MFC, mean_field.proto)。Site (major player) が現場の人口状態を
    # 集約した MeanFieldSnapshot + shadow price をキャンバス/可視化に載せる (Phase A は観測のみ)。
    # eta = 価格の双対上昇法学習率 λ_{t+1}(z)=[λ_t(z)+η(occ_t(z)-cap(z))]_+。
    mean_field_enabled: bool = True
    mean_field_eta: float = 0.5
    # best-response scorer の externality (混雑 shadow price) 項の重み。price-aware assignment の
    # A/B 用: 0.0 で混雑を無視 (price-OFF, 最近傍/幾何最小に戻る)、>0 で混雑回避が効く (price-ON)。
    mean_field_best_response_w_ext: float = 1.0

    # 仮想カメラリグ (論文/README 撮影用, オプション・既定 OFF)。ON にすると cap が唯一の camera
    # pose master となり Unity + fusion_viz が同一視点で追従する。実機運用には不要 (観測専用)。
    camera_rig_enabled: bool = False
    camera_rig_topic: str = "/viz/camera_rig"
    camera_fov_deg: float = 50.0
    # Unity の ScreenCapture 出力先 (orchestrator と共有)。Unity は <dir>/unity_view_<token>.png に書く。
    unity_shot_dir: str = ""

    site_model: str = DEFAULT_SITE_MODEL
    machine_model: str = DEFAULT_MACHINE_MODEL

    operasim_assets: str | None = None

    @classmethod
    def from_env(cls) -> CapSettings:
        env = os.environ
        return cls(
            hal_backend=HalBackend(env.get("CAP_HAL_BACKEND", HalBackend.HTTP.value).lower()),
            machine_mode=MachineMode(env.get("CAP_MACHINE_MODE", MachineMode.DETERMINISTIC.value).lower()),
            deployment=env.get("CAP_DEPLOYMENT", "mac-local"),
            validation_strict=_truthy("CAP_VALIDATION_STRICT", "0"),
            cap_server=env.get("CAP_SERVER", f"localhost:{DEFAULT_CAP_PORT}"),
            cap_port=int(env.get("CAP_PORT", str(DEFAULT_CAP_PORT))),
            pangaea_url=env.get("CAP_PANGAEA_URL", f"http://localhost:{DEFAULT_OPERASIM_PORT}"),
            fusion_viz_enabled=_truthy("CAP_FUSION_VIZ", "1"),
            fusion_viz_url=env.get("CAP_FUSION_VIZ_URL", f"http://localhost:{DEFAULT_FUSION_VIZ_PORT}"),
            dashboard_url=env.get("CAP_DASHBOARD_URL", ""),
            pangaea_planner_enabled=_truthy("CAP_PANGAEA_PLANNER", "1"),
            pangaea_plan_url=env.get("CAP_PANGAEA_PLAN_URL", f"http://localhost:{DEFAULT_PATHPLAN_PORT}"),
            site_terrain=env.get("CAP_SITE_TERRAIN", ""),
            terrain_no_go_slope_deg=float(env.get("CAP_TERRAIN_NO_GO_SLOPE_DEG", "30.0")),
            terrain_no_go_tile_m=float(env.get("CAP_TERRAIN_NO_GO_TILE_M", "2.0")),
            terrain_no_go_max_obstacles=int(env.get("CAP_TERRAIN_NO_GO_MAX_OBSTACLES", "512")),
            terrain_no_go_eval_scale_m=float(env.get("CAP_TERRAIN_NO_GO_EVAL_SCALE_M", "3.0")),
            observed_machines=_csv_items(env.get("CAP_OBSERVED_MACHINES", "")),
            mean_field_enabled=_truthy("CAP_MEAN_FIELD", "1"),
            mean_field_eta=float(env.get("CAP_MEAN_FIELD_ETA", "0.5")),
            mean_field_best_response_w_ext=float(env.get("CAP_MEAN_FIELD_W_EXT", "1.0")),
            camera_rig_enabled=_truthy("CAP_CAMERA_RIG", "0"),
            camera_rig_topic=env.get("CAP_CAMERA_RIG_TOPIC", "/viz/camera_rig"),
            camera_fov_deg=float(env.get("CAP_CAMERA_FOV_DEG", "50.0")),
            unity_shot_dir=env.get("CAP_UNITY_SHOT_DIR", ""),
            site_model=env.get("CAP_SITE_MODEL", DEFAULT_SITE_MODEL),
            machine_model=env.get("CAP_MACHINE_MODEL", DEFAULT_MACHINE_MODEL),
            operasim_assets=env.get("CAP_OPERASIM_ASSETS"),
        )
