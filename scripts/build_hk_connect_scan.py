from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from scripts.al_brooks_signals import normalize_ohlcv, summarize_al_brooks
except Exception:
    normalize_ohlcv = None
    summarize_al_brooks = None

try:
    import akshare as ak
except Exception:
    ak = None

WATCHLIST_CANDIDATES = [
    ROOT / "data" / "watchlist_hk_connect.json",
    ROOT / "data" / "watchlist_500.json",
    ROOT / "watchlist_hk_connect.json",
]

OUT_SIGNALS_JSON = ROOT / "docs" / "signals.json"
OUT_RESULTS_JSON = ROOT / "docs" / "scan_results.json"

DEFAULT_TICKERS = [
    {"ticker": "01177.HK", "name": "中國生物製藥", "sector": "BIOTECH"},
    {"ticker": "02899.HK", "name": "紫金礦業", "sector": "GOLD"},
    {"ticker": "06693.HK", "name": "赤峰黃金", "sector": "GOLD"},
    {"ticker": "00700.HK", "name": "騰訊控股", "sector": "HK_CONNECT_CORE"},
    {"ticker": "09988.HK", "name": "阿里巴巴-W", "sector": "HK_CONNECT_CORE"},
    {"ticker": "09880.HK", "name": "優必選", "sector": "ROBOTICS"},
    {"ticker": "00697.HK", "name": "首程控股", "sector": "ROBOTICS"},
    {"ticker": "02276.HK", "name": "康耐特光學", "sector": "TECH_HARDWARE"},
]

REQUEST_TIMEOUT = 8
MAX_RUNTIME_SECONDS = 480


def normalize_hk_ticker(raw: Any) -> str:
    if isinstance(raw, dict):
        raw = raw.get("ticker") or raw.get("symbol") or raw.get("code") or ""
    text = str(raw).strip().upper()
    if not text:
        return ""
    if text.endswith(".HK"):
        digits = "".join(ch for ch in text[:-3] if ch.isdigit())
        return f"{digits.zfill(4)}.HK" if digits else ""
    digits = "".join(ch for ch in text if ch.isdigit())
    return f"{digits.zfill(4)}.HK" if digits else ""


def load_watchlist_meta() -> list[dict[str, str]]:
    for path in WATCHLIST_CANDIDATES:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        raw_items: list[Any] = []
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            for key in ("tickers", "symbols", "rows", "items"):
                val = data.get(key)
                if isinstance(val, list):
                    raw_items = val
                    break

        items: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in raw_items:
            norm = normalize_hk_ticker(item)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            if isinstance(item, dict):
                items.append(
                    {
                        "ticker": norm,
                        "name": str(item.get("name") or ""),
                        "sector": str(item.get("sector") or "HK_CONNECT"),
                    }
                )
            else:
                items.append(
                    {
                        "ticker": norm,
                        "name": "",
                        "sector": "HK_CONNECT",
                    }
                )
        if items:
            return items

    return [dict(item) for item in DEFAULT_TICKERS]


def _fallback_normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]).lower() for c in out.columns]
    else:
        out.columns = [str(c).lower() for c in out.columns]
    if not {"open", "high", "low", "close"}.issubset(out.columns):
        return pd.DataFrame()
    for col in ("open", "high", "low", "close", "volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["open", "high", "low", "close"]).sort_index()


def _fallback_summarize(ticker: str, df: pd.DataFrame) -> dict[str, Any]:
    clean = _fallback_normalize_ohlcv(df)
    if len(clean) < 25:
        return {
            "ticker": ticker,
            "ab_state": "NA",
            "ab_signal": "NONE",
            "ab_priority": 0,
            "ab_stop_ref": None,
            "ab_ema20_dist_pct": None,
        }
    c = clean["close"]
    ema20 = c.ewm(span=20, adjust=False).mean()
    last_c = float(c.iloc[-1])
    last_ema = float(ema20.iloc[-1])
    state = "BULL" if last_c > last_ema else "BEAR"
    return {
        "ticker": ticker,
        "ab_state": state,
        "ab_signal": "NONE",
        "ab_priority": 0,
        "ab_stop_ref": round(float(clean["low"].tail(3).min()), 4),
        "ab_ema20_dist_pct": round((last_c / last_ema - 1.0) * 100.0, 2) if last_ema else None,
    }


def _fetch_stooq_hk_daily(session: requests.Session, ticker: str) -> tuple[pd.DataFrame, str | None]:
    digits = "".join(ch for ch in ticker.replace(".HK", "") if ch.isdigit())
    if not digits:
        return pd.DataFrame(), "invalid_hk_ticker"
    candidates = [f"{int(digits)}.hk", f"{digits.zfill(4)}.hk"]
    last_err: str | None = None
    for sym in candidates:
        url = f"https://stooq.com/q/d/l/?s={sym}&i=d"
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            text = resp.text.strip()
            if not text or "No data" in text or "Date,Open" not in text:
                last_err = f"stooq_empty:{sym}"
                continue
            df = pd.read_csv(io.StringIO(text))
            if "Date" not in df.columns:
                last_err = f"stooq_no_date:{sym}"
                continue
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
            clean = _fallback_normalize_ohlcv(df).tail(180)
            if not clean.empty:
                return clean, None
        except Exception as exc:
            last_err = f"stooq_err:{sym}:{exc}"
    return pd.DataFrame(), last_err


def _fetch_akshare_hk_sina(ticker: str) -> tuple[pd.DataFrame, str | None]:
    if ak is None:
        return pd.DataFrame(), "akshare_not_installed"
    fn = getattr(ak, "stock_hk_hist_sina", None)
    if fn is None:
        return pd.DataFrame(), "akshare_missing_stock_hk_hist_sina"
    code = "".join(ch for ch in ticker.replace(".HK", "") if ch.isdigit()).zfill(5)
    try:
        raw = fn(symbol=code)
        if raw is None or raw.empty:
            return pd.DataFrame(), "akshare_empty"
        df = raw.copy()
        for date_col in ("date", "Date", "日期"):
            if date_col in df.columns:
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                df = df.dropna(subset=[date_col]).set_index(date_col)
                break
        clean = _fallback_normalize_ohlcv(df).tail(180)
        if clean.empty:
            return pd.DataFrame(), "akshare_clean_empty"
        return clean, None
    except Exception as exc:
        return pd.DataFrame(), f"akshare_err:{exc}"


def _fetch_yfinance_hk(ticker: str) -> tuple[pd.DataFrame, str | None]:
    norm_fn = normalize_ohlcv or _fallback_normalize_ohlcv
    try:
        hist = yf.Ticker(ticker).history(period="6mo", interval="1d", auto_adjust=True)
        clean = norm_fn(hist)
        if not clean.empty:
            return clean, None
        return pd.DataFrame(), "yf_history_empty"
    except Exception as exc:
        return pd.DataFrame(), f"yf_history_err:{exc}"


def fetch_hk_history(session: requests.Session, ticker: str) -> tuple[pd.DataFrame, str, str | None]:
    errors: list[str] = []

    stooq_df, stooq_err = _fetch_stooq_hk_daily(session, ticker)
    if not stooq_df.empty:
        return stooq_df, "stooq", None
    if stooq_err:
        errors.append(stooq_err)

    ak_df, ak_err = _fetch_akshare_hk_sina(ticker)
    if not ak_df.empty:
        return ak_df, "akshare_sina", None
    if ak_err:
        errors.append(ak_err)

    yf_df, yf_err = _fetch_yfinance_hk(ticker)
    if not yf_df.empty:
        return yf_df, "yfinance", None
    if yf_err:
        errors.append(yf_err)

    return pd.DataFrame(), "NONE", " | ".join(errors) or "empty_ohlcv"


def compute_extra_metrics(ticker: str, df: pd.DataFrame) -> dict[str, Any]:
    norm_fn = normalize_ohlcv or _fallback_normalize_ohlcv
    clean = norm_fn(df)
    if clean.empty:
        return {
            "ticker": ticker,
            "ab_asof_date": None,
            "last_close": None,
            "chg_1d_pct": None,
            "vol_ratio_20": None,
        }

    close = clean["close"]
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    chg_1d_pct = round((last_close / prev_close - 1.0) * 100.0, 2) if prev_close else None

    vol_ratio_20 = None
    if "volume" in clean.columns and len(clean) >= 20:
        vol_avg = float(clean["volume"].tail(20).mean())
        vol_last = float(clean["volume"].iloc[-1])
        if vol_avg > 0 and np.isfinite(vol_avg) and np.isfinite(vol_last):
            vol_ratio_20 = round(vol_last / vol_avg, 2)

    asof_idx = clean.index[-1]
    asof_str = asof_idx.strftime("%Y-%m-%d") if hasattr(asof_idx, "strftime") else str(asof_idx)[:10]

    return {
        "ticker": ticker,
        "ab_asof_date": asof_str,
        "last_close": round(last_close, 4),
        "chg_1d_pct": chg_1d_pct,
        "vol_ratio_20": vol_ratio_20,
    }


def scan_ticker(session: requests.Session, ticker: str) -> dict[str, Any]:
    df, source, err = fetch_hk_history(session, ticker)
    if df.empty:
        return {
            "ticker": ticker,
            "ab_state": "ERROR",
            "ab_signal": "NA",
            "ab_watch_5": "NA",
            "ab_priority": 0,
            "ab_stop_ref": None,
            "ab_ema20_dist_pct": None,
            "ab_asof_date": None,
            "last_close": None,
            "chg_1d_pct": None,
            "vol_ratio_20": None,
            "data_source": source,
            "error": err,
        }

    try:
        if summarize_al_brooks is not None:
            info_2 = summarize_al_brooks(ticker, df, lookback_bars=2)
            info_5 = summarize_al_brooks(ticker, df, lookback_bars=5)
            watch_5 = info_5.get("ab_signal", "NONE")
        else:
            info_2 = _fallback_summarize(ticker, df)
            watch_5 = "NONE"

        metrics = compute_extra_metrics(ticker, df)
        row = {**info_2, **metrics, "ab_watch_5": watch_5, "data_source": source}
        if row.get("ab_asof_date") is None:
            row["ab_state"] = "NA"
            row["ab_signal"] = "NA"
            row["ab_watch_5"] = "NA"
        return row
    except Exception as exc:
        return {
            "ticker": ticker,
            "ab_state": "ERROR",
            "ab_signal": "NA",
            "ab_watch_5": "NA",
            "ab_priority": 0,
            "ab_stop_ref": None,
            "ab_ema20_dist_pct": None,
            "ab_asof_date": None,
            "last_close": None,
            "chg_1d_pct": None,
            "vol_ratio_20": None,
            "data_source": source,
            "error": str(exc),
        }


def main() -> None:
    start_ts = time.monotonic()
    watchlist = load_watchlist_meta()
    rows: list[dict[str, Any]] = []
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    for idx, meta in enumerate(watchlist, start=1):
        if time.monotonic() - start_ts > MAX_RUNTIME_SECONDS:
            print(
                f"[WARN] Reached runtime cap at {idx}/{len(watchlist)} "
                f"({meta['ticker']}), stopping early."
            )
            break
        row = scan_ticker(session, meta["ticker"])
        row["name"] = meta["name"]
        row["sector"] = meta["sector"]
        rows.append(row)
        print(
            f"[{idx}/{len(watchlist)}] {meta['ticker']} ({meta['sector']}) -> "
            f"source={row.get('data_source')} signal={row.get('ab_signal')} "
            f"watch5={row.get('ab_watch_5')} err={row.get('error')}"
        )

    rows.sort(
        key=lambda r: (
            abs(int(r.get("ab_priority") or 0)),
            int(r.get("ab_priority") or 0),
            float(r.get("vol_ratio_20") or 0.0),
            float(r.get("ab_ema20_dist_pct") or -999.0),
        ),
        reverse=True,
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(rows),
        "error_count": sum(1 for r in rows if r.get("error")),
        "bull_triggers": sum(
            1 for r in rows if r.get("ab_signal") in {"BO+FT_BULL", "H2_BUY", "H1_BUY"}
        ),
        "rows": rows,
    }

    OUT_SIGNALS_JSON.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    OUT_SIGNALS_JSON.write_text(serialized, encoding="utf-8")
    OUT_RESULTS_JSON.write_text(serialized, encoding="utf-8")
    print(
        f"Wrote {len(rows)} rows (errors={payload['error_count']}) "
        f"to {OUT_SIGNALS_JSON} and {OUT_RESULTS_JSON}"
    )


if __name__ == "__main__":
    main()
