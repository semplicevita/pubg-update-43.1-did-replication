#!/usr/bin/env python3
"""Build first-hit PvP combat dataset from raw PUBG match & telemetry .json.gz archives.

Implements the exact cohort, filter, 3D Unreal cm->m distance, 10-second knock
scan, armor state tracking, and deterministic match-ID SHA-256 8:1:1 split rules
described in Section III of the paper (Python 3.10+ standard library only).

Core rules implemented:
  1. Cohort filter: shardId=='steam', gameMode=='squad', isCustomMatch==False,
     matchType in {'official','competitive'}, symmetric UTC pre/post window
     excluding patch deployment date (UTC).
  2. Valid gunfight hit filter (LogPlayerTakeDamage):
     - Both attacker and victim are human players (accountId starts with 'account.')
     - Distinct player & distinct team (no self-damage or teamkill)
     - damageTypeCategory == 'Damage_Gun' (or BRDM-penetrating Lynx AMR)
     - damage > 0, finite, and victim is not already groggy (isDBNO == False, health > 0)
     - Weapon maps to 54-weapon firearm catalog (excludes non-catalog Crossbow)
  3. 3D Euclidean distance (Eq. 1):
       dist_m = sqrt((dx)^2 + (dy)^2 + (dz)^2) / 100.0
     Stratified into 000-025, 025-050, 050-100, 100-200, 200+ m.
  4. Episode definition: first valid hit per (match_id, attacker_id, victim_id)
     with optional re-engagement gap (--regap-s 0 main; 30/60 sensitivity).
  5. 10-second knock label (y_knock_10): 1 iff the victim's earliest subsequent
     state-ending event (LogPlayerMakeGroggy with dBNOId >= 0, or LogPlayerKillV2)
     is a LogPlayerMakeGroggy credited to the same attacker within <= 10.0 s.
     Also records y_suppress_10 (including instant kills within <= 10.0 s).
  6. Victim armor state (vest_lv, helmet_lv) reconstructed from LogItemEquip,
     LogItemUnequip, and LogArmorDestroy prior to / on the attackId.
  7. Match-level SHA-256 8:1:1 split (zero cross-split match leakage):
       bucket = int(sha256("model2-20261105:" + match_id)[:8], 16) % 100
       0..79 -> train, 80..89 -> validation, 90..99 -> test.

Usage:
  python src/01_build_combat_dataset.py \
    --raw-dir data/synthetic_fixture \
    --catalog data/weapon_catalog.csv \
    --out outputs/synthetic_combat.csv \
    --patch-date 2026-09-10 \
    --window-days 15
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

VALID_BODIES = {"ArmShot", "HeadShot", "LegShot", "PelvisShot", "TorsoShot"}
ARMOR_RE = re.compile(r"^Item_(Head|Armor)_.*_Lv(\d)_C$")
OUT_FIELDS = [
    "match_id",
    "match_date",
    "period",
    "split_pooled",
    "split_bucket",
    "jk_fold",
    "idx0",
    "weapon_code",
    "weapon_group",
    "dist_m",
    "dist_bin",
    "body",
    "hp0",
    "hp_bin",
    "damage",
    "vest_lv",
    "helmet_lv",
    "map",
    "match_type",
    "elapsed_s",
    "knock_gap_s",
    "y_knock_10",
    "y_suppress_10",
]


def parse_iso_utc(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).astimezone(timezone.utc)


def load_weapon_catalog(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mapping[row["damage_causer_name"].strip()] = row["weapon_class"].strip()
    return mapping


def match_split(match_id: str) -> tuple[int, str, int]:
    digest = hashlib.sha256(f"model2-20261105:{match_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        split = "train"
    elif bucket < 90:
        split = "validation"
    else:
        split = "test"
    jk_digest = hashlib.sha256(f"model2-jk:{match_id}".encode("utf-8")).hexdigest()
    jk_fold = int(jk_digest[:8], 16) % 10
    return bucket, split, jk_fold


def dist_to_bin(dist_m: float) -> str:
    if not math.isfinite(dist_m) or dist_m <= 0.0:
        return "unknown"
    if dist_m < 25.0:
        return "000-025"
    if dist_m < 50.0:
        return "025-050"
    if dist_m < 100.0:
        return "050-100"
    if dist_m < 200.0:
        return "100-200"
    return "200+"


def hp_to_bin(hp: float | None) -> str:
    if hp is None or not math.isfinite(hp):
        return "unknown"
    if hp >= 99.5:
        return "full"
    if hp >= 75.0:
        return "75-99"
    if hp >= 50.0:
        return "50-75"
    return "<50"


def is_human_account(account_id: str | None) -> bool:
    return isinstance(account_id, str) and account_id.startswith("account.")


def compute_distance_m(attacker: dict, victim: dict) -> float:
    aloc = attacker.get("location") or {}
    vloc = victim.get("location") or {}
    dx = float(aloc.get("x", 0.0)) - float(vloc.get("x", 0.0))
    dy = float(aloc.get("y", 0.0)) - float(vloc.get("y", 0.0))
    dz = float(aloc.get("z", 0.0)) - float(vloc.get("z", 0.0))
    return math.sqrt(dx * dx + dy * dy + dz * dz) / 100.0


def find_match_pairs(raw_dir: Path) -> list[tuple[Path, Path]]:
    matches: dict[str, Path] = {}
    telems: dict[str, Path] = {}
    for p in sorted(raw_dir.rglob("*.json.gz")):
        name = p.name
        if name.startswith("match_"):
            mid = name[len("match_") : -len(".json.gz")]
            matches[mid] = p
        elif name.startswith("telemetry_"):
            mid = name[len("telemetry_") : -len(".json.gz")]
            telems[mid] = p
    pairs = []
    for mid in sorted(matches):
        if mid in telems:
            pairs.append((matches[mid], telems[mid]))
    return pairs


def process_match(
    match_path: Path,
    telem_path: Path,
    weapon_map: dict[str, str],
    pre_start: datetime,
    patch_day_start: datetime,
    post_start: datetime,
    post_end: datetime,
    regap_s: float,
    weapon_groups_keep: set[str],
    counters: dict[str, int],
) -> list[dict]:
    with gzip.open(match_path, "rt", encoding="utf-8") as f:
        m_obj = json.load(f)
    data = m_obj.get("data", {})
    match_id = str(data.get("id", ""))
    attrs = data.get("attributes", {})

    if attrs.get("shardId") != "steam":
        counters["excluded_match_shard"] += 1
        return []
    if attrs.get("gameMode") != "squad":
        counters["excluded_match_mode"] += 1
        return []
    if attrs.get("isCustomMatch") is True:
        counters["excluded_match_custom"] += 1
        return []
    match_type = str(attrs.get("matchType", ""))
    if match_type not in {"official", "competitive"}:
        counters["excluded_match_type"] += 1
        return []

    created_at = parse_iso_utc(str(attrs["createdAt"]))
    if pre_start <= created_at < patch_day_start:
        period = "pre"
    elif post_start <= created_at < post_end:
        period = "post"
    else:
        counters["excluded_match_window"] += 1
        return []

    map_name = str(attrs.get("mapName", "unknown"))
    match_date = created_at.strftime("%Y-%m-%d")
    bucket, split_name, jk_fold = match_split(match_id)

    with gzip.open(telem_path, "rt", encoding="utf-8") as f:
        events = json.load(f)

    counters["eligible_matches"] += 1
    match_start_ts: float | None = None
    armor_state: dict[str, dict[str, int]] = {}
    helmet_broken_on_atk: dict[tuple[str, int], int] = {}

    valid_hits: list[dict] = []
    victim_end_events: dict[str, list[tuple[int, float, str, str | None]]] = {}

    for idx, ev in enumerate(events):
        etype = ev.get("_T")
        d_raw = ev.get("_D")
        if not d_raw:
            continue
        ts = parse_iso_utc(str(d_raw)).timestamp()

        if etype == "LogMatchStart" and match_start_ts is None:
            match_start_ts = ts
            continue

        if etype in ("LogItemEquip", "LogItemUnequip"):
            ch = ev.get("character") or {}
            pid = ch.get("accountId")
            item_id = str((ev.get("item") or {}).get("itemId", ""))
            m = ARMOR_RE.match(item_id)
            if pid and m:
                slot = "helmet" if m.group(1) == "Head" else "vest"
                lv = int(m.group(2))
                st = armor_state.setdefault(pid, {"vest": 0, "helmet": 0})
                if etype == "LogItemEquip":
                    st[slot] = lv
                elif st[slot] == lv:
                    st[slot] = 0
            continue

        if etype == "LogArmorDestroy":
            vic = ev.get("victim") or {}
            vid = vic.get("accountId")
            item_id = str((ev.get("item") or {}).get("itemId", ""))
            atk_id = ev.get("attackId")
            m = ARMOR_RE.match(item_id)
            if vid and m:
                slot = "helmet" if m.group(1) == "Head" else "vest"
                lv = int(m.group(2))
                st = armor_state.setdefault(vid, {"vest": 0, "helmet": 0})
                if slot == "helmet" and atk_id is not None:
                    helmet_broken_on_atk[(vid, int(atk_id))] = lv
                st[slot] = 0
            continue

        if etype == "LogPlayerMakeGroggy":
            att = ev.get("attacker") or {}
            vic = ev.get("victim") or {}
            aid, vid = att.get("accountId"), vic.get("accountId")
            dbno_id = ev.get("dBNOId", -1)
            if (
                is_human_account(aid)
                and is_human_account(vid)
                and aid != vid
                and att.get("teamId") != vic.get("teamId")
                and isinstance(dbno_id, (int, float))
                and dbno_id >= 0
            ):
                victim_end_events.setdefault(vid, []).append((idx, ts, "groggy", aid))
            continue

        if etype == "LogPlayerKillV2":
            vic = ev.get("victim") or {}
            vid = vic.get("accountId")
            fin = ev.get("finisher") or ev.get("killer") or {}
            fid = fin.get("accountId")
            if is_human_account(vid):
                victim_end_events.setdefault(vid, []).append((idx, ts, "kill", fid))
            continue

        if etype != "LogPlayerTakeDamage":
            continue

        counters["raw_damage_events"] += 1
        dmg_cat = str(ev.get("damageTypeCategory", ""))
        causer = str(ev.get("damageCauserName", ""))
        is_gun = (dmg_cat == "Damage_Gun") or (
            dmg_cat == "Damage_Gun_Penetrate_BRDM" and causer == "WeapL6_C"
        )
        if not is_gun:
            counters["excluded_non_gun"] += 1
            continue

        att = ev.get("attacker") or {}
        vic = ev.get("victim") or {}
        aid, vid = att.get("accountId"), vic.get("accountId")
        if not (is_human_account(aid) and is_human_account(vid)):
            counters["excluded_non_human"] += 1
            continue
        if aid == vid or att.get("teamId") == vic.get("teamId"):
            counters["excluded_self_or_team"] += 1
            continue

        dmg = ev.get("damage")
        hp0 = vic.get("health")
        if (
            vic.get("isDBNO") is True
            or dmg is None
            or not math.isfinite(float(dmg))
            or float(dmg) <= 0.0
            or hp0 is None
            or float(hp0) <= 0.0
        ):
            counters["excluded_groggy_or_zero_dmg"] += 1
            continue

        wgroup = weapon_map.get(causer)
        if not wgroup:
            counters["excluded_non_catalog_weapon"] += 1
            continue

        dist_m = compute_distance_m(att, vic)
        body_raw = str(ev.get("damageReason", "other"))
        body = body_raw if body_raw in VALID_BODIES else "other"
        st = armor_state.get(vid, {"vest": 0, "helmet": 0})
        atk_id = ev.get("attackId")
        helmet_lv = st["helmet"]
        if atk_id is not None and (vid, int(atk_id)) in helmet_broken_on_atk:
            helmet_lv = helmet_broken_on_atk[(vid, int(atk_id))]

        valid_hits.append(
            {
                "idx0": idx,
                "ts": ts,
                "aid": aid,
                "vid": vid,
                "weapon_code": causer,
                "weapon_group": wgroup,
                "dist_m": dist_m,
                "body": body,
                "hp0": float(hp0),
                "damage": float(dmg),
                "vest_lv": int(st["vest"]),
                "helmet_lv": int(helmet_lv),
                "elapsed_s": 0.0 if match_start_ts is None else max(0.0, ts - match_start_ts),
            }
        )

    # First valid hit per (attacker, victim) with optional re-engagement gap
    last_ts_by_pair: dict[tuple[str, str], float] = {}
    out_rows: list[dict] = []

    for hit in valid_hits:
        pair_key = (hit["aid"], hit["vid"])
        prev_ts = last_ts_by_pair.get(pair_key)
        last_ts_by_pair[pair_key] = hit["ts"]
        if prev_ts is not None:
            if regap_s <= 0.0 or (hit["ts"] - prev_ts) < regap_s:
                continue

        if hit["weapon_group"] not in weapon_groups_keep:
            continue

        # Earliest subsequent state-ending event (LogPlayerMakeGroggy or LogPlayerKillV2)
        next_end = None
        for end_ev in victim_end_events.get(hit["vid"], []):
            if end_ev[0] > hit["idx0"]:
                next_end = end_ev
                break

        y_knock = 0
        y_suppress = 0
        knock_gap = ""
        if next_end is not None:
            _, end_ts, end_kind, end_actor = next_end
            gap = end_ts - hit["ts"]
            if end_actor == hit["aid"] and 0.0 <= gap <= 10.0:
                if end_kind == "groggy":
                    y_knock = 1
                    y_suppress = 1
                    knock_gap = f"{gap:.3f}"
                elif end_kind == "kill":
                    y_suppress = 1
                    knock_gap = f"{gap:.3f}"

        out_rows.append(
            {
                "match_id": match_id,
                "match_date": match_date,
                "period": period,
                "split_pooled": split_name,
                "split_bucket": bucket,
                "jk_fold": jk_fold,
                "idx0": hit["idx0"],
                "weapon_code": hit["weapon_code"],
                "weapon_group": hit["weapon_group"],
                "dist_m": f"{hit['dist_m']:.3f}",
                "dist_bin": dist_to_bin(hit["dist_m"]),
                "body": hit["body"],
                "hp0": f"{hit['hp0']:.2f}",
                "hp_bin": hp_to_bin(hit["hp0"]),
                "damage": f"{hit['damage']:.3f}",
                "vest_lv": hit["vest_lv"],
                "helmet_lv": hit["helmet_lv"],
                "map": map_name,
                "match_type": match_type,
                "elapsed_s": f"{hit['elapsed_s']:.2f}",
                "knock_gap_s": knock_gap,
                "y_knock_10": y_knock,
                "y_suppress_10": y_suppress,
            }
        )

    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build first-hit PvP combat dataset from raw PUBG match & telemetry .json.gz files."
    )
    parser.add_argument("--raw-dir", required=True, help="Directory containing match_*.json.gz & telemetry_*.json.gz")
    parser.add_argument("--catalog", default="data/weapon_catalog.csv", help="54-weapon damageCauserName CSV")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--patch-date", default="2026-09-10", help="Patch date (YYYY-MM-DD UTC, excluded)")
    parser.add_argument("--window-days", type=int, default=15, help="Symmetric pre/post days (default: 15)")
    parser.add_argument("--regap-s", type=float, default=0.0, help="Re-engagement gap in seconds (0=first hit only)")
    parser.add_argument(
        "--weapon-groups",
        default="AR,LMG",
        help="Comma-separated weapon groups to output (default: AR,LMG)",
    )
    args = parser.parse_args()

    patch_day_start = datetime.fromisoformat(f"{args.patch_date}T00:00:00+00:00")
    pre_start = patch_day_start - timedelta(days=args.window_days)
    post_start = patch_day_start + timedelta(days=1)
    post_end = post_start + timedelta(days=args.window_days)

    weapon_map = load_weapon_catalog(Path(args.catalog))
    keep_groups = {g.strip() for g in args.weapon_groups.split(",") if g.strip()}
    pairs = find_match_pairs(Path(args.raw_dir))

    counters = {
        "eligible_matches": 0,
        "excluded_match_shard": 0,
        "excluded_match_mode": 0,
        "excluded_match_custom": 0,
        "excluded_match_type": 0,
        "excluded_match_window": 0,
        "raw_damage_events": 0,
        "excluded_non_gun": 0,
        "excluded_non_human": 0,
        "excluded_self_or_team": 0,
        "excluded_groggy_or_zero_dmg": 0,
        "excluded_non_catalog_weapon": 0,
    }

    all_rows: list[dict] = []
    for match_p, telem_p in pairs:
        all_rows.extend(
            process_match(
                match_p,
                telem_p,
                weapon_map,
                pre_start,
                patch_day_start,
                post_start,
                post_end,
                args.regap_s,
                keep_groups,
                counters,
            )
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "pairs_found": len(pairs),
        "rows_written": len(all_rows),
        "counters": counters,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
