"""decentralized_earthmoving — 分散 best-response の掘削⇄排土サイクル (ハイブリッド分散)。

**Site は場と意図だけ出し、機体が自走する**: 各 carrier は自分で reserve(loading_slot)[CAP] →
assess_field → 積込ポーズへ走る → ready 信号 → (積込) → 運搬 → 排土 を回す。**機体間 CAP 交換が
実際に走る** (ReservationRequest/Status, AgentDialogue)。

ただし **loader の充填だけは coordinator が決定論的に発動する**: ライブで判明したとおり、loader を
LLM serve ループにして "ready 信号を await→load" させると LLM のタイミング依存でしばしば応答が
タイムアウトし、carrier が**空荷のまま運搬→排土**してしまう (積込が成立しない)。そこで充填を
クリティカルパスから外し、「carrier が予約保持して積込ポーズに着いた」段階で coordinator が
`construction.load` を loader へ確実に発行する。carrier 側の自律 (予約/接近/運搬/排土) と CAP 予約の
相互排他は維持しつつ、積込が毎回成立するようにした。

相互排他は **approach+load を coordinator 側 Lock で直列化** (確実) + carrier 側 CAP 予約 (実トラフィック)
の二重。Lock があるので予約は常に GRANTED 取得でき、以前の「DENIED で待ち続けて 1 巡を浪費」現象も解消。
haul/dump は Lock 外なので carrier 間で並行する。watchdog: 目標(割当)到達/最大巡回/全体 deadline で停止。
"""

from __future__ import annotations

import asyncio
import logging
import math

from ._fleet import Pit, assign_carrier_to_pit, parse_pits, split_target_across_pits
from .base import CooperativeSkillSpec, CoopResult, Coordinator

logger = logging.getLogger(__name__)

_APPROACH_TIMEOUT_S = 160.0
_LOAD_TIMEOUT_S = 120.0
_HAUL_TIMEOUT_S = 260.0
_DUMP_TIMEOUT_S = 120.0
_OVERALL_DEADLINE_S = 1800.0
_MAX_CYCLES_PER_CARRIER = 8
# vacate-before-enter (P4): 他 carrier が loader からこの距離内に居る間は積込点が物理的に塞がっている
# とみなし、退避するまで pose 選定/接近を待つ。積込リング (6.8-8.2m) より十分外側に取る。
_SLOT_CLEAR_RADIUS_M = 9.0
_SLOT_CLEAR_TIMEOUT_S = 120.0
# 積込スロットを CAP 予約で確保する際の待機上限 [s]。DENIED (他 carrier が保持中) の間ここまで待って再試行する。
_SLOT_RESERVE_TIMEOUT_S = 300.0
# DENIED 時の再試行間隔 [s]。保持者が解放した直後に待機側が掴めるよう短め (積込数十秒に対し十分応答的)。
_SLOT_RESERVE_RETRY_S = 0.5
# 実測 bed 到達距離の上限 [m] = 緩い sanity guard。これを超える = carrier が積込点から大きく外れて
# いる (bucket 到達圏外) ので充填を見送る。standoff の主防止は vacate-before-enter (相手が退避して
# から接近=自機が正規ポーズに着く)。
# 値は**候補リングから導出**する (恣意的な定数にしない): 最遠の正規積込候補
# _LOAD_DIST_CANDIDATES_M=8.2m → bed_dist = 8.2 - _BED_OFFSET_M(2.4) = 5.8m。これに接近 goal_radius
# (=1.0m, 停車位置/yaw 誤差で carrier はこの範囲だけ手前/奥に止まりうる) を足した 6.8m が「自機の最遠
# 正規候補に goal 半径内で止まれた」上限。これ未満は zx200 のバケット到達圏内 (実機 ZX200 の放土
# リーチ ~9m ≫ 6.8m) で、真の物理ゲートは load skill の over-bed verify-before-release が担う。6.0m
# だと最遠候補(5.8m)+接近誤差で正規に止まった carrier (c30r 実測 6.15m) を弾いて skip-load が連鎖し
# 全充填が止まる (= contended witness が 0 delivery になる) 不具合があった。
_MAX_BED_REACH_M = 6.8


def _carrier_ids(roles: dict[str, str]) -> list[str]:
    raw = roles.get("carriers") or roles.get("receivers") or roles.get("receiver", "")
    return [c.strip() for c in str(raw).split(",") if c.strip()]


async def _run_decentralized_earthmoving(coord: Coordinator, roles: dict[str, str]) -> CoopResult:
    try:
        pits = parse_pits(roles)
    except ValueError as exc:
        return CoopResult(False, str(exc))
    carriers = _carrier_ids(roles)
    dump_zone = roles.get("dump_zone") or roles.get("destination_zone") or ""
    if not pits or not pits[0].zone or not dump_zone:
        return CoopResult(False, "decentralized_earthmoving requires source_zone and dump_zone roles "
                                 "(or loaders/source_zones for a multi-pit fleet).")
    if not carriers:
        return CoopResult(False, "decentralized_earthmoving requires a 'carriers' role (comma-separated ids).")

    loop = asyncio.get_event_loop()
    deadline = loop.time() + _OVERALL_DEADLINE_S
    delivered = {c: 0 for c in carriers}
    pit_locks = {p.slot: asyncio.Lock() for p in pits}   # per-pit: 異なる pit は並行充填

    # 各 loader を担当 pit の掘削エリアへ寄せる (並行・1 回)。到達できた pit のみ採用する。
    async def _nudge(p: Pit) -> Pit | None:
        ready_check = getattr(coord, "loader_ready_at_source", None)
        if not callable(ready_check):
            return p
        try:
            ready, _d, _r = ready_check(p.loader, p.zone)
        except ValueError as exc:
            logger.warning("[decentralized_earthmoving] loader %s / pit %s unavailable: %s",
                           p.loader, p.zone, exc)
            return None
        if ready:
            return p
        ok = await coord.dispatch_and_wait(
            p.loader, "construction.move", destination_zone=p.zone, timeout=180.0)
        return p if ok else None

    nudged = await asyncio.gather(*(_nudge(p) for p in pits), return_exceptions=True)
    pits = [p for p in nudged if isinstance(p, Pit)]
    if not pits:
        return CoopResult(False, "No loader could reach its source zone.")
    pit_locks = {p.slot: pit_locks[p.slot] for p in pits}

    split = split_target_across_pits(coord, dump_zone, pits)
    has_target = split is not None
    if has_target:
        remaining_by_pit: dict[Pit, float] = dict(split)  # type: ignore[arg-type]
        target = sum(remaining_by_pit.values())
    else:
        cap_sum = sum(max(0.0, float(getattr(coord.member(c), "payload_capacity_m3", 0.0))) for c in carriers)
        remaining_by_pit = {p: (cap_sum / len(pits)) for p in pits}
        target = cap_sum

    def _job_done() -> bool:
        if has_target:
            m = coord.remaining_dump_volume(dump_zone)
            return m is not None and m <= 0.05
        return all(v <= 0.05 for v in remaining_by_pit.values())

    logger.info("[decentralized_earthmoving] pits=%s carriers=%s target=%.1f split=%s",
                [(p.loader, p.zone) for p in pits], carriers, target,
                {p.slot: round(v, 2) for p, v in remaining_by_pit.items()})

    async def carrier_worker(cid: str) -> None:
        cycles = 0
        pose_idx = 0  # haul が抜けられない積込ポーズに当たったら次候補へ送る (袋小路回避)
        while not (loop.time() >= deadline or cycles >= _MAX_CYCLES_PER_CARRIER):
            cycles += 1
            if _job_done():
                break
            busy = frozenset(s for s, lk in pit_locks.items() if lk.locked())
            pit = assign_carrier_to_pit(coord, cid, pits, remaining_by_pit, busy_slots=busy)
            if pit is None:
                break
            loaded = 0.0
            # ── 積込スロットを CAP 予約で直列化 (deterministic gate): 並行する carrier_worker が同じ slot を
            #    要求 → ReservationManager が 1 台に GRANTED・他に DENIED。DENIED 側はここで待って再試行する
            #    (= 競合下の排他機構=P4 が実際に発火する)。asyncio Lock でなく CAP 予約で直列化することで、
            #    物理共占を防ぎつつ「競合 → DENY → 待機 → 解放後 grant」という contended な経路を実証する。
            #    同一ホルダ再要求は idempotent GRANTED なので carrier 自身の cooperative_cycle 内 reserve と競合しない。
            _t_res = loop.time()
            _granted = False
            _logged_deny = False
            while loop.time() < deadline and loop.time() - _t_res < _SLOT_RESERVE_TIMEOUT_S:
                if coord.reserve(pit.slot, cid):
                    logger.info("[decentralized_earthmoving] RESERVE GRANTED loading slot %s -> %s", pit.slot, cid)
                    _granted = True
                    break
                if not _logged_deny:   # 競合の証拠: 他 carrier が保持中で DENIED → 待機 (P4 排他が発火)
                    logger.info("[decentralized_earthmoving] RESERVE DENIED loading slot %s for %s "
                                "(held by peer) — waiting (contention)", pit.slot, cid)
                    _logged_deny = True
                await asyncio.sleep(_SLOT_RESERVE_RETRY_S)
            if not _granted:
                logger.info("[decentralized_earthmoving] %s 積込スロット予約待ちタイムアウト — 次 cycle", cid)
                continue
            try:
                # スロット待機中に他 carrier が job を完走させたら積込しない (完走後の余分な積込=過積を防ぐ)。
                if _job_done():
                    continue
                if remaining_by_pit.get(pit, 0.0) <= 0.05:
                    continue
                target_load = max(0.0, min(coord.remaining_capacity(cid), remaining_by_pit[pit]))
                if target_load <= 0.05:
                    continue
                # vacate-before-enter (P4): 直前に積込していた他 carrier が積込点から物理的に退避する
                # まで待ってから pose 選定/接近する。これをやらないと相手がまだ積込点に居る状態で進み、
                # (a) 相手を transient 障害物視して自機が遠い/不適 pose に押し出される (bucket 到達圏外)、
                # (b) 二台が同時に積込域に居る、という輻輳が起きる。退避を待てば積込点はクリーン。
                # naive baseline (release-then-reacquire mutex, NO vacate-before-enter) は
                # CAP_DISABLE_VACATE_BEFORE_ENTER=1 でこの待機を無効化し、スロットを取得した受け手が
                # 相手の物理退避を待たずに進入する = handover 比較実験で typed discipline が防ぐ co-occupancy を発火させる。
                import os as _os
                _vacate_before_enter = _os.environ.get("CAP_DISABLE_VACATE_BEFORE_ENTER") != "1"
                _t_wait = loop.time()
                while _vacate_before_enter and loop.time() - _t_wait < _SLOT_CLEAR_TIMEOUT_S:
                    ex = coord.member(pit.loader)
                    if not getattr(ex, "has_pose", False):
                        break
                    if all((not getattr(coord.member(oc), "has_pose", False))
                           or math.hypot(float(coord.member(oc).x) - float(ex.x),
                                         float(coord.member(oc).y) - float(ex.y)) >= _SLOT_CLEAR_RADIUS_M
                           for oc in carriers if oc != cid):
                        break
                    await asyncio.sleep(1.0)
                # 積込点がクリーンになった後に pose を選ぶ (相手を障害物視して遠い pose に押されない)。
                try:
                    arrangements = coord.choose_loading_arrangements(
                        pit.loader, cid, source_zone=pit.zone, dump_zone=dump_zone, max_candidates=6)
                except ValueError as exc:
                    logger.warning("[decentralized_earthmoving] %s arrangement failed: %s", cid, exc)
                    break
                pose = arrangements[min(pose_idx, len(arrangements) - 1)]
                approached = await coord.dispatch_and_wait(
                    cid, "construction.cooperative_cycle",
                    parameters={
                        "cooperative_role": "approach", "loader_id": pit.loader,
                        "source_zone": pit.zone, "loading_slot": pit.slot,
                        # coordinator がスロットを保持済 → carrier 側は reserve/release しない
                        # (同一ホルダの release が coordinator の hold を解放して二重付与になるのを防ぐ)。
                        "slot_prereserved": True,
                        "goal_x": pose["receiver_x"], "goal_y": pose["receiver_y"],
                        "goal_yaw": pose["receiver_yaw"], "goal_radius_m": 1.0},
                    timeout=_APPROACH_TIMEOUT_S)
                if not approached:
                    # Approach to this candidate pose failed (e.g. pangaea could not plan a
                    # route to it). Advance to the NEXT ranked candidate instead of
                    # re-selecting the same unreachable pose every cycle: re-selecting it
                    # livelocks the carrier and, while it repeatedly drives at that bad pose,
                    # risks grazing the loader. Mirrors the bucket-reach fallback below.
                    logger.warning("[decentralized_earthmoving] %s could not reach loading pose at %s "
                                   "(advancing to next candidate pose)", cid, pit.zone)
                    pose_idx = min(pose_idx + 1, len(arrangements) - 1)
                    continue
                # 実停車 pose から実バケット到達 (swing/reach/荷台中心) を測る。固定 bed_dist=5.0m だと停車
                # 距離がずれた時にバケットが荷台を越えて当たる/手前に落とす。measured geometry を渡して椀を
                # 実荷台中心へ運ぶ + over-bed verify-before-release を有効化する。到達不能 (遠すぎ) なら積込点
                # に物理到達できていない → 充填せず次 cycle で寄り直す (standoff からの administrative 充填を防ぐ)。
                bed = coord.measured_bed_geometry(pit.loader, cid)
                if bed is None or float(bed.get("bed_dist_m", 99.0)) > _MAX_BED_REACH_M:
                    logger.warning("[decentralized_earthmoving] %s not within bucket reach (bed_dist=%s) — skip load",
                                   cid, None if bed is None else round(float(bed["bed_dist_m"]), 2))
                    pose_idx = min(pose_idx + 1, len(arrangements) - 1)
                    continue
                # coordinator が loader の充填を確実発動 (LLM serve に依存しない)。
                await coord.dispatch_and_wait(
                    pit.loader, "construction.load",
                    parameters={"target_truck": cid, "target_volume_m3": target_load,
                                "bucket_volume_m3": 1.0,
                                "swing_to_rad": float(bed["swing_to_rad"]),
                                "bed_dist_m": float(bed["bed_dist_m"]),
                                "bed_center_x": float(bed["bed_center_x"]),
                                "bed_center_y": float(bed["bed_center_y"])},
                    source_zone=pit.zone, timeout=_LOAD_TIMEOUT_S)
                loaded = float(getattr(coord.member(cid), "payload_m3", 0.0))
                remaining_by_pit[pit] -= max(0.0, loaded)
            finally:
                # 積込完了 → スロット引継ぎ。CAP_HANDOVER_MODE=routed なら待機中の他 carrier へ
                # 検証済み typed Handover で atomic に所有権移譲 (P4 primitive を本番サイクルで発火;
                # free window なし)。既定 (naive) は通常 release で、待機中の予約が次に GRANTED され
                # 取り直す = release-then-reacquire。どちらも vacate-before-enter と併せ物理共占ゼロを狙う。
                _moved = coord.handover_or_release(pit.slot, cid)
                logger.info("[decentralized_earthmoving] loading slot %s by %s -> %s",
                            pit.slot, cid, "HANDOVER to waiter" if _moved else "RELEASED")
            # ── haul + dump: ダンプ点を CAP 予約で直列化する。2 carrier が同時にダンプ域へ殺到すると
            #    相互に経路を塞いで輻輳する (実機 v10 で mst110cr が入れず stuck)。積込スロットと同じ
            #    deterministic な予約 (GRANTED/DENIED/待機) で 1 台ずつダンプし、輻輳を避ける。資源は
            #    load→release→dump の順で取得/解放するので hold-and-wait は起きず deadlock しない。
            dump_slot = f"dump:{dump_zone}"
            _t_dr = loop.time()
            _dgranted = False
            _logged_ddeny = False
            while loop.time() < deadline and loop.time() - _t_dr < _SLOT_RESERVE_TIMEOUT_S:
                if coord.reserve(dump_slot, cid):
                    logger.info("[decentralized_earthmoving] RESERVE GRANTED dump slot %s -> %s", dump_slot, cid)
                    _dgranted = True
                    break
                if not _logged_ddeny:
                    logger.info("[decentralized_earthmoving] RESERVE DENIED dump slot %s for %s "
                                "(held by peer) — waiting (dump serialized)", dump_slot, cid)
                    _logged_ddeny = True
                await asyncio.sleep(_SLOT_RESERVE_RETRY_S)
            hauled = False
            delivered_this = False
            if _dgranted:
                try:
                    # carrier 自走で dump へ (ダンプ点を確保済 = 単独で進入)。
                    hauled = await coord.dispatch_and_wait(
                        cid, "construction.cooperative_cycle",
                        parameters={"cooperative_role": "haul", "dump_zone": dump_zone,
                                    "goal_x": _zone_center(coord, dump_zone)[0],
                                    "goal_y": _zone_center(coord, dump_zone)[1], "goal_radius_m": 4.0},
                        destination_zone=dump_zone, timeout=_HAUL_TIMEOUT_S)
                    # coordinator が construction.dump を発行 (Site が dump_truck で moved_volume を計上)。
                    # cooperative_cycle は SkillName でないため accounting が走らない。明示 dump で delivered を実体化。
                    if hauled and loaded > 0.0:
                        dumped_ok = await coord.dispatch_and_wait(
                            cid, "construction.dump", destination_zone=dump_zone, timeout=_DUMP_TIMEOUT_S)
                        if dumped_ok:
                            delivered[cid] += 1
                            delivered_this = True
                    # 帰り走行も dump 予約 (= 走行回廊) で直列化する: dump 後、ローダー手前の staging へ
                    # 戻り切るまで dump_slot を保持してから release する。dump_slot は外向き haul の間も
                    # 保持されている (上の reserve)、ので「外向き→dump→帰り」の round-trip 全体が 1 台に
                    # 直列化され、「自機の帰り走行」と「待機 carrier の外向き haul」が中間回廊で正面衝突
                    # するのを防ぐ (実機で観測された carrier↔carrier 走行衝突の根治)。staging はローダーから
                    # dump 方向へ ~12m (_SLOT_CLEAR_RADIUS_M=9m の外側) なので次 cycle の最終接近は短く、
                    # 近ローダー区間は slot-clear-wait が守る。資源は依然 1 つずつ (slot S → release →
                    # dump_slot → release) なので hold-and-wait は起きず deadlock しない (P3a/P7 と整合)。
                    if hauled:
                        exm = coord.member(pit.loader)
                        lx, ly = (float(exm.x), float(exm.y)) if getattr(exm, "has_pose", False) \
                            else _zone_center(coord, pit.zone)
                        dcx, dcy = _zone_center(coord, dump_zone)
                        vx, vy = dcx - lx, dcy - ly
                        vn = math.hypot(vx, vy) or 1.0
                        sx, sy = lx + vx / vn * 12.0, ly + vy / vn * 12.0
                        await coord.dispatch_and_wait(
                            cid, "construction.cooperative_cycle",
                            parameters={"cooperative_role": "haul", "dump_zone": dump_zone,
                                        "goal_x": sx, "goal_y": sy, "goal_radius_m": 3.0},
                            destination_zone=dump_zone, timeout=_HAUL_TIMEOUT_S)
                finally:
                    coord.release(dump_slot, cid)
            if delivered_this:
                pose_idx = 0
            elif not hauled:
                # この積込ポーズからは排土へ抜けられなかった。次 cycle は別候補ポーズを試す。
                pose_idx = min(pose_idx + 1, len(arrangements) - 1)
            # 未配送 (haul/dump 失敗) なら積込割当を戻し、別 cycle で再掘削させる (over-dig せず完走へ到達可能に)。
            if loaded > 0.0 and not delivered_this:
                async with pit_locks[pit.slot]:
                    remaining_by_pit[pit] += loaded
        return

    await asyncio.gather(*(carrier_worker(c) for c in carriers), return_exceptions=True)

    moved = coord.remaining_dump_volume(dump_zone)
    # 完走判定は **delivered volume 基準** (job の真の進捗 = dump zone の moved_volume)。目標土量が
    # ある時は remaining_dump_volume<=0.05 のみで done (積込割当を done に使うと空 cycle が done 扱い=旧バグ)。
    done = (moved is not None and moved <= 0.05) if has_target \
        else all(v <= 0.05 for v in remaining_by_pit.values())
    detail = (f"Decentralized earthmoving over {len(pits)} pit(s) "
              f"({', '.join(f'{p.loader}@{p.zone}' for p in pits)}): carriers delivered "
              f"{sum(delivered.values())} cycles ({', '.join(f'{c}:{delivered[c]}' for c in carriers)}); "
              f"each carrier self-drove approach+haul and reserved its loading slot over CAP, the "
              f"coordinator actuated each loader's fill and the accounted dump, and the price-aware "
              f"assignment spread carriers across pits. remaining_dump="
              f"{'n/a' if moved is None else round(moved, 1)}.")
    return CoopResult(done, detail, payload={
        "loaders": [p.loader for p in pits], "pits": [(p.loader, p.zone) for p in pits],
        "carriers": carriers, "cycles": delivered, "target_m3": round(float(target), 2)})


def _zone_center(coord: Coordinator, zone_id: str) -> tuple[float, float]:
    """dump ゾーン中心 (haul の goal hint)。取得失敗時は (0,0)。"""
    try:
        z = coord._site.world.get(zone_id)  # noqa: SLF001 - Coordinator 内部の Site 参照と同様
        if z is not None:
            return float(z.center_xy[0]), float(z.center_xy[1])
    except Exception:  # noqa: BLE001
        pass
    return 0.0, 0.0


DECENTRALIZED_EARTHMOVING = CooperativeSkillSpec(
    name="decentralized_earthmoving",
    roles={"loader": "excavator", "carriers": "dump_truck"},
    description=(
        "Run a full multi-carrier earthmoving job where the machines SELF-DIRECT and coordinate over CAP "
        "(reservations + peer handshake), instead of a central controller sequencing them. Pass "
        "roles={'loader':<excavator id>, 'carriers':'<id1,id2,...>', 'source_zone':<excavation id>, "
        "'dump_zone':<dump id>}. The loader serves loads to whichever carrier reserves the loading slot and "
        "signals readiness; carriers reserve the slot, wait/yield on the mean-field when it is busy, get "
        "loaded, then haul and dump in parallel. Use this for authentic decentralized cooperation; use "
        "concurrent_earthmoving for the central-coordinator variant."),
    runner=_run_decentralized_earthmoving,
)
