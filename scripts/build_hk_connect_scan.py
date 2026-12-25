from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from scripts.al_brooks_signals import normalize_ohlcv, summarize_al_brooks
except Exception:
    normalize_ohlcv = None
    summarize_al_brooks = None

WATCHLIST_CANDIDATES = [
    ROOT / "data" / "watchlist_hk_connect.json",
    ROOT / "data" / "watchlist_500.json",
    ROOT / "watchlist_hk_connect.json",
]

OUT_SIGNALS_JSON = ROOT / "docs" / "signals.json"
OUT_RESULTS_JSON = ROOT / "docs" / "scan_results.json"

DEFAULT_TICKERS = [
    "01177.HK",
    "02899.HK",
    "06693.HK",
    "00700.HK",
    "09988.HK",
    "09880.HK",
    "00697.HK",
    "02276.HK",
]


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


def load_watchlist() -> list[str]:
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

        tickers: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            norm = normalize_hk_ticker(item)
            if norm and norm not in seen:
                seen.add(norm)
                tickers.append(norm)
        if tickers:
            return tickers
    return DEFAULT_TICKERS.copy()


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


def scan_ticker(ticker: str) -> dict[str, Any]:
    try:
        df = yf.download(
            ticker,
            period="6mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if summarize_al_brooks is not None:
            info = summarize_al_brooks(ticker, df, lookback_bars=2)
        else:
            info = _fallback_summarize(ticker, df)

        metrics = compute_extra_metrics(ticker, df)
        row = {**info, **metrics}
        if row.get("ab_asof_date") is None:
            row["ab_state"] = "NA"
            row["ab_signal"] = "NA"
        return row
    except Exception as exc:
        return {
            "ticker": ticker,
            "ab_state": "ERROR",
            "ab_signal": "NA",
            "ab_priority": 0,
            "ab_stop_ref": None,
            "ab_ema20_dist_pct": None,
            "ab_asof_date": None,
            "last_close": None,
            "chg_1d_pct": None,
            "vol_ratio_20": None,
            "error": str(exc),
        }


def main() -> None:
    tickers = load_watchlist()
    rows = [scan_ticker(t) for t in tickers]

    rows.sort(
        key=lambda r: (
            abs(int(r.get("ab_priority") or 0)),
            int(r.get("ab_priority") or 0),
            float(r.get("vol_ratio_20") or 0.0),
        ),
        reverse=True,
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(rows),
        "bull_triggers": sum(
            1 for r in rows if r.get("ab_signal") in {"BO+FT_BULL", "H2_BUY", "H1_BUY"}
        ),
        "rows": rows,
    }

    OUT_SIGNALS_JSON.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    OUT_SIGNALS_JSON.write_text(serialized, encoding="utf-8")
    OUT_RESULTS_JSON.write_text(serialized, encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {OUT_SIGNALS_JSON} and {OUT_RESULTS_JSON}")


if __name__ == "__main__":
    main()
