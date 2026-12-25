from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yfinance as yf

from scripts.al_brooks_signals import summarize_al_brooks

ROOT = Path(__file__).resolve().parents[1]
WATCHLIST_PATH = ROOT / "data" / "watchlist_hk_connect.json"
OUT_JSON = ROOT / "docs" / "signals.json"


def normalize_hk_ticker(raw: str) -> str:
    t = raw.strip().upper()
    if t.endswith(".HK"):
        code = t[:-3].zfill(4)
        return f"{code}.HK"
    return f"{t.zfill(4)}.HK"


def main() -> None:
    payload = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
    tickers = [normalize_hk_ticker(t) for t in payload.get("tickers", [])]

    rows = []
    for ticker in tickers:
        try:
            df = yf.download(ticker, period="6mo", interval="1d", auto_adjust=True, progress=False)
            info = summarize_al_brooks(ticker, df, lookback_bars=2)
            info["ab_asof_date"] = (
                df.index[-1].strftime("%Y-%m-%d") if df is not None and not df.empty else None
            )
        except Exception as exc:
            info = {
                "ticker": ticker,
                "ab_state": "ERROR",
                "ab_signal": "NA",
                "ab_priority": 0,
                "ab_stop_ref": None,
                "ab_ema20_dist_pct": None,
                "ab_asof_date": None,
                "error": str(exc),
            }
        rows.append(info)

    rows.sort(key=lambda r: (abs(r.get("ab_priority", 0)), r.get("ab_priority", 0)), reverse=True)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(rows),
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
