#!/usr/bin/env python3
"""Official PUBG Developer API Match & Telemetry Collector (Python stdlib only).

Collects paired match metadata (`match_<id>.json.gz`) and telemetry archives
(`telemetry_<id>.json.gz`) using the official PUBG Developer API `/samples`
and `/matches/{id}` endpoints.

Compliance Notice:
  - Requires your own official API key (`PUBG_API_KEY`) from https://developer.pubg.com.
  - Enforces conservative rate-limiting (default 6.5 s between metadata requests;
    official standard limit is 10 requests/minute).
  - Official PUBG API retains matches for approximately 14 days.
  - Do NOT redistribute downloaded raw API data on a stand-alone basis
    (KRAFTON / PUBG Developer Portal Terms of Use).

Usage:
  export PUBG_API_KEY="your_api_key"
  python src/00_collect_pubg_telemetry.py --shard steam --out ./raw_telemetry --max-matches 100
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_BASE = "https://api.pubg.com/shards"


def api_get_json(url: str, api_key: str | None = None, timeout: int = 45) -> bytes:
    headers = {
        "Accept": "application/vnd.api+json",
        "Accept-Encoding": "gzip",
        "User-Agent": "pubg-balance-research-collector/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            return gzip.decompress(raw)
        return raw


def extract_telemetry_url(match_payload: dict) -> str | None:
    included = match_payload.get("included", [])
    for obj in included:
        if obj.get("type") == "asset":
            attrs = obj.get("attributes", {})
            if attrs.get("name") == "telemetry" and attrs.get("URL"):
                return str(attrs["URL"])
    return None


def is_eligible_match(match_payload: dict, shard: str, game_mode: str) -> tuple[bool, str]:
    attrs = match_payload.get("data", {}).get("attributes", {})
    if attrs.get("shardId") != shard:
        return False, f"shard={attrs.get('shardId')}"
    if attrs.get("gameMode") != game_mode:
        return False, f"mode={attrs.get('gameMode')}"
    if attrs.get("isCustomMatch") is True:
        return False, "custom_match"
    if attrs.get("matchType") not in {"official", "competitive"}:
        return False, f"matchType={attrs.get('matchType')}"
    return True, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect paired PUBG match & telemetry .json.gz files via official API."
    )
    parser.add_argument("--shard", default="steam", help="PUBG shard (default: steam)")
    parser.add_argument("--game-mode", default="squad", help="Target gameMode (default: squad)")
    parser.add_argument("--out", required=True, help="Output directory for .json.gz archives")
    parser.add_argument(
        "--sample-start",
        default=None,
        help="Optional ISO-8601 UTC timestamp for /samples?filter[createdAt-start]=...",
    )
    parser.add_argument("--max-matches", type=int, default=50, help="Max eligible matches to save")
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=6.5,
        help="Delay between API calls in seconds (default: 6.5s for 10 RPM tier)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("PUBG_API_KEY", "").strip()
    if not api_key:
        sys.exit("Error: set PUBG_API_KEY environment variable from https://developer.pubg.com")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_url = f"{API_BASE}/{args.shard}/samples"
    if args.sample_start:
        sample_url += f"?filter[createdAt-start]={args.sample_start}"

    print(f"[1/2] Fetching sample match IDs from {sample_url} ...")
    sample_bytes = api_get_json(sample_url, api_key=api_key)
    sample_data = json.loads(sample_bytes.decode("utf-8"))
    match_refs = (
        sample_data.get("data", {})
        .get("relationships", {})
        .get("matches", {})
        .get("data", [])
    )
    match_ids = [m["id"] for m in match_refs if "id" in m]
    print(f"      Received {len(match_ids)} candidate match IDs.")

    saved = 0
    skipped = 0
    for idx, mid in enumerate(match_ids, 1):
        if saved >= args.max_matches:
            break
        match_file = out_dir / f"match_{mid}.json.gz"
        telem_file = out_dir / f"telemetry_{mid}.json.gz"
        if match_file.exists() and telem_file.exists():
            saved += 1
            continue

        time.sleep(args.sleep_sec)
        match_url = f"{API_BASE}/{args.shard}/matches/{mid}"
        try:
            m_bytes = api_get_json(match_url, api_key=api_key)
            m_obj = json.loads(m_bytes.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            print(f"  [{idx}] HTTP {exc.code} fetching match {mid}; skipping.")
            skipped += 1
            continue

        ok, reason = is_eligible_match(m_obj, args.shard, args.game_mode)
        if not ok:
            skipped += 1
            continue

        telem_url = extract_telemetry_url(m_obj)
        if not telem_url:
            skipped += 1
            continue

        try:
            t_bytes = api_get_json(telem_url, api_key=None, timeout=90)
        except urllib.error.HTTPError as exc:
            print(f"  [{idx}] HTTP {exc.code} fetching telemetry for {mid}; skipping.")
            skipped += 1
            continue

        created = str(m_obj["data"]["attributes"].get("createdAt", "unknown"))[:10]
        day_dir = out_dir / created
        day_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(day_dir / f"match_{mid}.json.gz", "wb") as f:
            f.write(m_bytes)
        with gzip.open(day_dir / f"telemetry_{mid}.json.gz", "wb") as f:
            f.write(t_bytes)
        saved += 1
        print(f"  [saved {saved}/{args.max_matches}] {created} match={mid} ({len(t_bytes):,} B raw JSON)")

    print(f"[2/2] Done. saved={saved}, skipped={skipped}, out={out_dir}")


if __name__ == "__main__":
    main()
