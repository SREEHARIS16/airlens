"""Fetch Bengaluru PM2.5 and PM10 hourly air quality data from OpenAQ v3 API."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_URL = "https://api.openaq.org/v3"
IST_TZ = ZoneInfo("Asia/Kolkata")
UTC_TZ = timezone.utc

# Bounding box covering Greater Bengaluru (min_lon, min_lat, max_lon, max_lat)
BENGALURU_BBOX = "77.3500,12.7500,77.8500,13.2000"

CACHE_DIR = Path(__file__).resolve().parent / "cache"
STATIONS_CACHE_PATH = CACHE_DIR / "bengaluru_stations.json"

MAX_INTERPOLATION_GAP_HOURS = 3
MAX_VALID_UG_M3 = 2000.0
MIN_RECOMMENDED_HOURS = 72


class OpenAQError(RuntimeError):
    """Raised when the OpenAQ v3 API fails or configuration is invalid."""


def get_api_key() -> str:
    """Load OPENAQ_API_KEY from .env or environment without hardcoding."""
    load_dotenv()
    api_key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not api_key:
        raise OpenAQError(
            "OPENAQ_API_KEY is not set. Create a .env file in the project root "
            "with OPENAQ_API_KEY=your_key."
        )
    return api_key


def _parse_utc_timestamp(value: Any) -> Optional[pd.Timestamp]:
    """Parse an OpenAQ timestamp field (dict with 'utc' or ISO string) as UTC."""
    if value is None:
        return None
    raw = value.get("utc") if isinstance(value, dict) else value
    if not raw:
        return None
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts


def to_ist(ts: pd.Timestamp | datetime | str) -> pd.Timestamp:
    """Convert a UTC timestamp to Asia/Kolkata timezone."""
    parsed = pd.to_datetime(ts, utc=True)
    return parsed.tz_convert(IST_TZ)


def format_ist(ts: Optional[pd.Timestamp | datetime | str]) -> str:
    """Format a UTC timestamp as a human-readable Asia/Kolkata string."""
    if ts is None or pd.isna(ts):
        return "N/A"
    return to_ist(ts).strftime("%Y-%m-%d %H:%M IST")


def _request_json(
    session: requests.Session,
    endpoint: str,
    api_key: str,
    params: Optional[Dict[str, Any]] = None,
    max_retries: int = 4,
    timeout: int = 25,
) -> Dict[str, Any]:
    """Perform an OpenAQ v3 GET request with rate-limit and retry handling."""
    url = f"{BASE_URL}{endpoint}"
    headers = {"X-API-Key": api_key, "Accept": "application/json"}

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, headers=headers, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise OpenAQError(f"Network error contacting OpenAQ API: {exc}") from exc

        if resp.status_code in (401, 403):
            raise OpenAQError(
                f"OpenAQ API authentication failed (HTTP {resp.status_code}). "
                "Verify OPENAQ_API_KEY in .env."
            )

        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After") or resp.headers.get(
                "x-ratelimit-reset"
            )
            try:
                wait_s = min(max(float(retry_after), 1.0), 65.0)
            except (TypeError, ValueError):
                wait_s = float(2 ** (attempt + 1))
            if attempt < max_retries - 1:
                time.sleep(wait_s)
                continue
            raise OpenAQError("OpenAQ API rate limit exceeded (HTTP 429).")

        if resp.status_code >= 500:
            last_error = OpenAQError(f"OpenAQ server error HTTP {resp.status_code}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise last_error

        if not resp.ok:
            raise OpenAQError(
                f"OpenAQ API error HTTP {resp.status_code}: {resp.text[:300]}"
            )

        # Respect proactive rate-limit headers when remaining budget is nearly exhausted.
        remaining = resp.headers.get("x-ratelimit-remaining")
        reset = resp.headers.get("x-ratelimit-reset")
        if remaining is not None:
            try:
                if int(remaining) <= 1:
                    sleep_s = min(max(float(reset or 2), 1.0), 62.0)
                    time.sleep(sleep_s)
            except ValueError:
                pass

        return resp.json()

    raise OpenAQError(f"Failed OpenAQ API request after retries: {last_error}")


def _paginate(
    session: requests.Session,
    endpoint: str,
    api_key: str,
    params: Optional[Dict[str, Any]] = None,
    limit: int = 1000,
    max_pages: int = 50,
) -> List[Dict[str, Any]]:
    """Fetch all pages for an OpenAQ v3 list endpoint."""
    all_results: List[Dict[str, Any]] = []
    base_params = dict(params or {})
    base_params["limit"] = limit

    for page in range(1, max_pages + 1):
        base_params["page"] = page
        payload = _request_json(session, endpoint, api_key, params=base_params)
        results = payload.get("results") or []
        if not results:
            break
        all_results.extend(results)

        meta = payload.get("meta") or {}
        found = meta.get("found")
        if isinstance(found, int) and len(all_results) >= found:
            break
        if len(results) < limit:
            break

    return all_results


def _extract_pm_sensors(location: Dict[str, Any]) -> Dict[str, int]:
    """Return mapping {'pm25': sensor_id, 'pm10': sensor_id} if present."""
    sensors: Dict[str, int] = {}
    for sensor in location.get("sensors") or []:
        param = sensor.get("parameter") or {}
        name = (param.get("name") or "").lower().strip()
        if name in ("pm25", "pm10") and sensor.get("id") is not None:
            sensors[name] = int(sensor["id"])
    return sensors


def find_bengaluru_stations(
    hours_window: int = 24,
    use_cache_on_error: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Find Bengaluru stations reporting both PM2.5 and PM10 within the last 24h.

    Returns (stations_list, status_meta).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = pd.Timestamp.now(tz=UTC_TZ)
    cutoff_utc = now_utc - pd.Timedelta(hours=hours_window)

    try:
        api_key = get_api_key()
        with requests.Session() as session:
            locations = _paginate(
                session,
                "/locations",
                api_key,
                params={"bbox": BENGALURU_BBOX, "iso": "IN"},
                limit=100,
                max_pages=10,
            )

            active_stations: List[Dict[str, Any]] = []
            for loc in locations:
                pm_sensors = _extract_pm_sensors(loc)
                if "pm25" not in pm_sensors or "pm10" not in pm_sensors:
                    continue

                loc_last = _parse_utc_timestamp(loc.get("datetimeLast"))
                if loc_last is not None and loc_last < cutoff_utc:
                    continue

                # Verify both PM2.5 and PM10 sensors specifically reported in the window.
                loc_id = int(loc["id"])
                latest_rows = _paginate(
                    session,
                    f"/locations/{loc_id}/latest",
                    api_key,
                    limit=100,
                    max_pages=2,
                )
                sensor_last: Dict[int, pd.Timestamp] = {}
                for row in latest_rows:
                    sid = row.get("sensorsId") or (row.get("sensor") or {}).get("id")
                    ts = _parse_utc_timestamp(row.get("datetime"))
                    if sid is not None and ts is not None:
                        sensor_last[int(sid)] = ts

                pm25_last = sensor_last.get(pm_sensors["pm25"])
                pm10_last = sensor_last.get(pm_sensors["pm10"])
                if (
                    pm25_last is None
                    or pm10_last is None
                    or pm25_last < cutoff_utc
                    or pm10_last < cutoff_utc
                ):
                    continue

                latest_both = min(pm25_last, pm10_last)
                coords = loc.get("coordinates") or {}
                provider = (loc.get("provider") or {}).get("name") or ""
                active_stations.append(
                    {
                        "id": loc_id,
                        "name": loc.get("name") or f"Station {loc_id}",
                        "locality": loc.get("locality") or "Bengaluru",
                        "provider": provider,
                        "latitude": coords.get("latitude"),
                        "longitude": coords.get("longitude"),
                        "pm25_sensor_id": pm_sensors["pm25"],
                        "pm10_sensor_id": pm_sensors["pm10"],
                        "pm25_last_utc": pm25_last.isoformat(),
                        "pm10_last_utc": pm10_last.isoformat(),
                        "last_reported_utc": latest_both.isoformat(),
                    }
                )

            active_stations.sort(
                key=lambda s: s["last_reported_utc"], reverse=True
            )
            payload = {
                "fetched_at_utc": now_utc.isoformat(),
                "stations": active_stations,
            }
            STATIONS_CACHE_PATH.write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            return active_stations, {
                "source": "live",
                "fetched_at_utc": now_utc.isoformat(),
                "error": None,
            }
    except Exception as exc:
        if use_cache_on_error and STATIONS_CACHE_PATH.exists():
            cached = json.loads(STATIONS_CACHE_PATH.read_text(encoding="utf-8"))
            return cached.get("stations", []), {
                "source": "cache",
                "fetched_at_utc": cached.get("fetched_at_utc"),
                "error": str(exc),
            }
        raise


def _clean_sensor_hours(
    rows: List[Dict[str, Any]], col_name: str
) -> Tuple[pd.Series, Dict[str, int]]:
    """Convert raw OpenAQ /sensors/{id}/hours rows to a deduplicated UTC hourly Series."""
    records: List[Tuple[pd.Timestamp, float]] = []
    invalid_count = 0

    for row in rows:
        val = row.get("value")
        period = row.get("period") or {}
        ts = _parse_utc_timestamp(period.get("datetimeTo")) or _parse_utc_timestamp(
            period.get("datetimeFrom")
        )
        if ts is None or val is None:
            invalid_count += 1
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            invalid_count += 1
            continue

        if pd.isna(fval) or fval < 0 or fval > MAX_VALID_UG_M3:
            invalid_count += 1
            continue

        records.append((ts.floor("h"), fval))

    if not records:
        return pd.Series(dtype="float64", name=col_name), {
            "raw_rows": len(rows),
            "invalid_dropped": invalid_count,
            "duplicates_merged": 0,
        }

    df = pd.DataFrame(records, columns=["timestamp_utc", col_name])
    dup_count = int(df.duplicated(subset=["timestamp_utc"]).sum())
    series = (
        df.groupby("timestamp_utc", as_index=True)[col_name]
        .mean()
        .sort_index()
    )
    series.index = pd.DatetimeIndex(series.index, tz=UTC_TZ, name="timestamp_utc")
    return series, {
        "raw_rows": len(rows),
        "invalid_dropped": invalid_count,
        "duplicates_merged": dup_count,
    }


def _interpolate_short_gaps(
    series: pd.Series, max_gap: int = MAX_INTERPOLATION_GAP_HOURS
) -> Tuple[pd.Series, pd.Series, Dict[str, Any]]:
    """Linearly interpolate ONLY interior gaps of length <= max_gap hours.

    Returns (filled_series, is_interpolated_mask, gap_report).
    """
    if series.empty:
        return series.copy(), pd.Series(dtype=bool, index=series.index), {
            "interpolated_hours": 0,
            "remaining_gap_hours": 0,
            "remaining_gap_intervals": [],
        }

    interpolated = series.interpolate(method="linear", limit_area="inside")
    is_na = series.isna()

    # Group contiguous NaN runs
    run_id = (is_na != is_na.shift()).cumsum()
    filled = series.copy()
    interp_mask = pd.Series(False, index=series.index)
    interpolated_hours = 0
    remaining_intervals: List[Dict[str, Any]] = []
    remaining_gap_hours = 0

    first_valid = series.first_valid_index()
    last_valid = series.last_valid_index()

    for _, group_idx in series.groupby(run_id).groups.items():
        if not bool(is_na.loc[group_idx[0]]):
            continue
        start_ts = group_idx[0]
        end_ts = group_idx[-1]
        length = len(group_idx)

        # Only interior gaps have both bounding valid readings
        is_interior = (
            first_valid is not None
            and last_valid is not None
            and start_ts > first_valid
            and end_ts < last_valid
        )
        if is_interior and length <= max_gap:
            filled.loc[group_idx] = interpolated.loc[group_idx]
            interp_mask.loc[group_idx] = True
            interpolated_hours += length
        else:
            remaining_gap_hours += length
            remaining_intervals.append(
                {
                    "start_utc": start_ts.isoformat(),
                    "end_utc": end_ts.isoformat(),
                    "hours": length,
                }
            )

    return filled, interp_mask, {
        "interpolated_hours": interpolated_hours,
        "remaining_gap_hours": remaining_gap_hours,
        "remaining_gap_intervals": remaining_intervals,
    }


def _station_cache_paths(station_id: int) -> Tuple[Path, Path]:
    return (
        CACHE_DIR / f"station_{station_id}.csv",
        CACHE_DIR / f"station_{station_id}_meta.json",
    )


def load_cached_station_data(
    station_id: int,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Load cached hourly DataFrame and metadata for a station if available."""
    csv_path, meta_path = _station_cache_paths(station_id)
    if not csv_path.exists() or not meta_path.exists():
        return None, None
    df = pd.read_csv(csv_path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.set_index("timestamp_utc").sort_index()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return df, meta


def fetch_station_hourly(
    station: Dict[str, Any],
    days: int = 30,
    force_refresh: bool = False,
    use_cache_on_error: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch last `days` days of hourly PM2.5 & PM10 for a station, cache to CSV.

    Returns (df_utc_indexed, meta).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    station_id = int(station["id"])
    csv_path, meta_path = _station_cache_paths(station_id)

    if not force_refresh and csv_path.exists() and meta_path.exists():
        cached_df, cached_meta = load_cached_station_data(station_id)
        if cached_df is not None and cached_meta is not None:
            fetched_at = _parse_utc_timestamp(cached_meta.get("fetched_at_utc"))
            if fetched_at is not None and (
                pd.Timestamp.now(tz=UTC_TZ) - fetched_at
            ) < pd.Timedelta(minutes=30):
                cached_meta["source"] = "cache_fresh"
                return cached_df, cached_meta

    now_utc = pd.Timestamp.now(tz=UTC_TZ)
    start_utc = (now_utc - pd.Timedelta(days=days)).floor("h")
    dt_from = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    dt_to = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        api_key = get_api_key()
        with requests.Session() as session:
            pm25_rows = _paginate(
                session,
                f"/sensors/{int(station['pm25_sensor_id'])}/hours",
                api_key,
                params={"datetime_from": dt_from, "datetime_to": dt_to},
                limit=1000,
                max_pages=5,
            )
            pm10_rows = _paginate(
                session,
                f"/sensors/{int(station['pm10_sensor_id'])}/hours",
                api_key,
                params={"datetime_from": dt_from, "datetime_to": dt_to},
                limit=1000,
                max_pages=5,
            )
    except Exception as exc:
        if use_cache_on_error:
            cached_df, cached_meta = load_cached_station_data(station_id)
            if cached_df is not None and cached_meta is not None:
                cached_meta["source"] = "cache_fallback"
                cached_meta["error"] = str(exc)
                return cached_df, cached_meta
        raise

    pm25_raw, pm25_clean_stats = _clean_sensor_hours(pm25_rows, "pm25")
    pm10_raw, pm10_clean_stats = _clean_sensor_hours(pm10_rows, "pm10")

    if pm25_raw.empty and pm10_raw.empty:
        raise OpenAQError(
            f"Station '{station.get('name')}' returned no valid PM2.5 or PM10 hourly data "
            f"in the last {days} days. Please select another station."
        )

    combined_raw = pd.concat([pm25_raw, pm10_raw], axis=1, sort=True)
    min_ts = combined_raw.index.min()
    max_ts = combined_raw.index.max()
    full_idx = pd.date_range(start=min_ts, end=max_ts, freq="1h", tz=UTC_TZ, name="timestamp_utc")
    aligned = combined_raw.reindex(full_idx)

    pm25_filled, pm25_interp_mask, pm25_gaps = _interpolate_short_gaps(aligned["pm25"])
    pm10_filled, pm10_interp_mask, pm10_gaps = _interpolate_short_gaps(aligned["pm10"])

    out_df = pd.DataFrame(
        {
            "pm25": pm25_filled,
            "pm10": pm10_filled,
            "pm25_raw": aligned["pm25"],
            "pm10_raw": aligned["pm10"],
            "pm25_interpolated": pm25_interp_mask,
            "pm10_interpolated": pm10_interp_mask,
        },
        index=full_idx,
    )
    out_df.index.name = "timestamp_utc"

    last_pm25_ts = pm25_raw.index.max() if not pm25_raw.empty else None
    last_pm10_ts = pm10_raw.index.max() if not pm10_raw.empty else None
    valid_both = out_df[["pm25", "pm10"]].dropna()

    meta: Dict[str, Any] = {
        "station_id": station_id,
        "station_name": station.get("name"),
        "source": "live",
        "fetched_at_utc": now_utc.isoformat(),
        "range_start_utc": min_ts.isoformat(),
        "range_end_utc": max_ts.isoformat(),
        "last_pm25_utc": last_pm25_ts.isoformat() if last_pm25_ts is not None else None,
        "last_pm10_utc": last_pm10_ts.isoformat() if last_pm10_ts is not None else None,
        "total_hours": int(len(out_df)),
        "valid_pm25_hours": int(out_df["pm25"].notna().sum()),
        "valid_pm10_hours": int(out_df["pm10"].notna().sum()),
        "valid_both_hours": int(len(valid_both)),
        "insufficient_data": len(valid_both) < MIN_RECOMMENDED_HOURS,
        "cleaning": {
            "pm25": pm25_clean_stats,
            "pm10": pm10_clean_stats,
        },
        "gaps": {
            "pm25": pm25_gaps,
            "pm10": pm10_gaps,
        },
        "error": None,
    }

    csv_df = out_df.reset_index()
    csv_df["timestamp_utc"] = csv_df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    csv_df.to_csv(csv_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return out_df, meta


if __name__ == "__main__":
    print("Searching Bengaluru OpenAQ v3 stations active in the last 24h...")
    stations, st_meta = find_bengaluru_stations()
    print(f"Found {len(stations)} station(s) [source={st_meta['source']}]:")
    for s in stations:
        print(
            f"  - [{s['id']}] {s['name']} ({s['provider']}) | "
            f"last={format_ist(s['last_reported_utc'])}"
        )

    if not stations:
        print("No active Bengaluru stations with both PM2.5 and PM10 found.")
    else:
        chosen = stations[0]
        print(f"\nFetching 30 days hourly data for [{chosen['id']}] {chosen['name']}...")
        df, data_meta = fetch_station_hourly(chosen, days=30, force_refresh=True)
        print(
            f"Rows: {data_meta['total_hours']} | "
            f"Valid PM2.5: {data_meta['valid_pm25_hours']} | "
            f"Valid PM10: {data_meta['valid_pm10_hours']}"
        )
        print(
            f"Last PM2.5: {format_ist(data_meta['last_pm25_utc'])} | "
            f"Last PM10: {format_ist(data_meta['last_pm10_utc'])}"
        )
        print("PM2.5 gaps:", data_meta["gaps"]["pm25"])
        print("PM10 gaps:", data_meta["gaps"]["pm10"])
        if data_meta["insufficient_data"]:
            print(
                f"WARNING: Station has fewer than {MIN_RECOMMENDED_HOURS} valid hours; "
                "consider selecting another station."
            )
        print("\nLatest 5 rows (IST display):")
        tail = df.tail(5).copy()
        tail.index = tail.index.tz_convert(IST_TZ)
        print(tail[["pm25", "pm10", "pm25_interpolated", "pm10_interpolated"]])
