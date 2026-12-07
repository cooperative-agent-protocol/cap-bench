"""Consolidates the CAP_* environment variables / endpoints / model IDs into a single pydantic model.

Turns the `os.environ.get("CAP_...", default)` calls scattered everywhere into a typed SSoT.
env-name typos are visible in just this one place, and default inconsistencies are prevented too.
"""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict

from cap_bench.types import HalBackend, MachineMode

# Model IDs (Anthropic). Site = strategy (high capability), Machine = tactics (fast).
DEFAULT_SITE_MODEL = "claude-sonnet-4-6"
DEFAULT_MACHINE_MODEL = "claude-haiku-4-5-20251001"

# Network defaults (simulator HTTP bridge / fusion_viz ingest / pathplan oracle / CAP gRPC)
DEFAULT_SIM_BRIDGE_PORT = 8100
DEFAULT_FUSION_VIZ_PORT = 8101
DEFAULT_PATHPLAN_PORT = 8102
DEFAULT_CAP_PORT = 50051


def _truthy(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "")


def _csv_items(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


class CapSettings(BaseModel):
    """Runtime settings. Build from env with `CapSettings.from_env()`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hal_backend: HalBackend = HalBackend.HTTP
    machine_mode: MachineMode = MachineMode.DETERMINISTIC
    deployment: str = "mac-local"
    validation_strict: bool = False

    cap_server: str = f"localhost:{DEFAULT_CAP_PORT}"
    cap_port: int = DEFAULT_CAP_PORT
    sim_bridge_url: str = f"http://localhost:{DEFAULT_SIM_BRIDGE_PORT}"

    fusion_viz_enabled: bool = True
    fusion_viz_url: str = f"http://localhost:{DEFAULT_FUSION_VIZ_PORT}"

    # Dashboard (NL instructions + reasoning log, :8200). "" disables telemetry/goal-poll.
    dashboard_url: str = ""

    # Field runtime path-planning oracle (in-process by default / pathplan service :8102). plan_path fails if disabled or unreachable.
    planner_oracle_enabled: bool = True
    planner_oracle_url: str = f"http://localhost:{DEFAULT_PATHPLAN_PORT}"

    # Site terrain (DEM). "" / "flat" / "slope:<deg>[:<heading>]" / "*.npy" / "*.csv".
    # When terrain is loaded it is used for the fused terrain's worst_slope and the canvas no-go.
    site_terrain: str = ""
    terrain_no_go_slope_deg: float = 30.0
    terrain_no_go_tile_m: float = 2.0
    terrain_no_go_max_obstacles: int = 512
    # Spatial scale [m] at which to evaluate slope. The raw gradient at DEM-cell granularity (0.5m)
    # misdetects micro-terrain under the vehicle (a 0.3m step gives ~30deg) as no-go, so slope is
    # measured after smoothing to the vehicle scale (~3m). 0/negative means no smoothing.
    terrain_no_go_eval_scale_m: float = 3.0

    # Machines whose Agent is not launched but that exist in Unity/the site. Site/Fusion subscribe to
    # their pose read-only and place them on fleet/canvas as machine obstacles. Adding a Machine Agent
    # later makes the same id active.
    observed_machines: tuple[str, ...] = ()

    # Mean-field control (major-minor MFC, mean_field.proto). The Site (major player) aggregates the
    # site's population state and places a MeanFieldSnapshot + shadow price onto the canvas/visualization
    # (Phase A is observation only).
    # eta = the dual ascent learning rate of the price λ_{t+1}(z)=[λ_t(z)+η(occ_t(z)-cap(z))]_+.
    mean_field_enabled: bool = True
    mean_field_eta: float = 0.5
    # Weight of the externality (congestion shadow price) term in the best-response scorer. For A/B of
    # price-aware assignment: 0.0 ignores congestion (price-OFF, falls back to nearest/geometric minimum),
    # >0 enables congestion avoidance (price-ON).
    mean_field_best_response_w_ext: float = 1.0

    # Virtual camera rig (for paper/README capture, optional, OFF by default). When ON, cap becomes the
    # single camera-pose master and Unity + fusion_viz follow the same viewpoint. Not needed for real
    # operation (observation only).
    camera_rig_enabled: bool = False
    camera_rig_topic: str = "/viz/camera_rig"
    camera_fov_deg: float = 50.0
    # Unity's ScreenCapture output destination (shared with the orchestrator). Unity writes to <dir>/unity_view_<token>.png.
    unity_shot_dir: str = ""

    site_model: str = DEFAULT_SITE_MODEL
    machine_model: str = DEFAULT_MACHINE_MODEL

    simulator_assets: str | None = None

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
            sim_bridge_url=env.get("CAP_SIM_BRIDGE_URL", f"http://localhost:{DEFAULT_SIM_BRIDGE_PORT}"),
            fusion_viz_enabled=_truthy("CAP_FUSION_VIZ", "1"),
            fusion_viz_url=env.get("CAP_FUSION_VIZ_URL", f"http://localhost:{DEFAULT_FUSION_VIZ_PORT}"),
            dashboard_url=env.get("CAP_DASHBOARD_URL", ""),
            planner_oracle_enabled=_truthy("CAP_PLANNER_ORACLE", "1"),
            planner_oracle_url=env.get("CAP_PLANNER_ORACLE_URL", f"http://localhost:{DEFAULT_PATHPLAN_PORT}"),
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
            simulator_assets=env.get("CAP_SIMULATOR_ASSETS"),
        )
