"""
AI Stock Day-Trading Agent — signals only
Educational starter implementation. It does NOT place trades.

Data source: Yahoo Finance via yfinance (may be delayed, incomplete, or unavailable).
Run:
    pip install -r requirements.txt
    python ai_stock_day_trading_agent.py

Optional:
    python ai_stock_day_trading_agent.py --capital 750 --symbols SPY QQQ AAPL MSFT NVDA AMD
"""

from __future__ import annotations

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

ET = ZoneInfo("America/New_York")


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate indicators on 5-minute OHLCV candles."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing OHLCV columns: {required - set(df.columns)}")

    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

    # Session VWAP, reset by trading date.
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    session_date = pd.Series(df.index.date, index=df.index)
    cum_pv = (typical * df["Volume"]).groupby(session_date).cumsum()
    cum_vol = df["Volume"].groupby(session_date).cumsum().replace(0, np.nan)
    df["VWAP"] = cum_pv / cum_vol

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df["VOL_AVG20"] = df["Volume"].rolling(20).mean()
    return df


def get_data(symbol: str) -> pd.DataFrame:
    data = yf.download(
        symbol,
        period="5d",
        interval="5m",
        auto_adjust=True,
        progress=False,
        prepost=False,
        threads=False,
    )
    if data.empty:
        raise RuntimeError("No market data returned")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    # Exclude the newest candle because it may still be forming.
    if len(data) > 1:
        data = data.iloc[:-1]
    return add_indicators(data)


def analyze(symbol: str, capital: float) -> dict:
    df = get_data(symbol)
    if len(df) < 30:
        return {"symbol": symbol, "signal": "NO TRADE", "reason": "Not enough candles"}

    last = df.iloc[-1]
    prior = df.iloc[-2]
    needed = ["EMA9", "EMA21", "VWAP", "RSI", "ATR", "VOL_AVG20"]
    if last[needed].isna().any():
        return {"symbol": symbol, "signal": "NO TRADE", "reason": "Indicators not ready"}

    # Long-only starter strategy. This is a setup alert, not an order instruction.
    trend_ok = last["EMA9"] > last["EMA21"] and last["Close"] > last["VWAP"]
    momentum_ok = 50 <= last["RSI"] <= 70
    volume_ok = last["Volume"] >= 1.2 * last["VOL_AVG20"]
    breakout_ok = last["Close"] > prior["High"]

    checks = {
        "trend above EMA9/EMA21 and VWAP": bool(trend_ok),
        "RSI between 50 and 70": bool(momentum_ok),
        "volume at least 1.2x 20-bar average": bool(volume_ok),
        "close above prior candle high": bool(breakout_ok),
    }

    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        return {
            "symbol": symbol,
            "signal": "NO TRADE",
            "price": float(last["Close"]),
            "rsi": float(last["RSI"]),
            "reason": "Not all confirmations passed: " + "; ".join(failed),
        }

    entry = float(last["Close"])
    stop = entry - 1.5 * float(last["ATR"])
    risk_per_share = entry - stop
    risk_budget = capital * 0.005
    max_position_value = capital * 0.20

    if risk_per_share <= 0 or stop <= 0:
        return {"symbol": symbol, "signal": "NO TRADE", "reason": "Invalid stop distance"}

    shares_by_risk = int(risk_budget // risk_per_share)
    shares_by_allocation = int(max_position_value // entry)
    shares = min(shares_by_risk, shares_by_allocation)

    if shares < 1:
        return {
            "symbol": symbol,
            "signal": "WATCH — TOO SMALL",
            "price": entry,
            "stop": stop,
            "reason": "One share exceeds the risk or 20% allocation limit.",
        }

    target = entry + 2 * risk_per_share
    return {
        "symbol": symbol,
        "signal": "BUY WATCH",
        "bar_time": str(df.index[-1]),
        "price": entry,
        "stop": stop,
        "target_2R": target,
        "shares_max": shares,
        "planned_risk": shares * risk_per_share,
        "position_value": shares * entry,
        "rsi": float(last["RSI"]),
        "reason": "All four long-setup confirmations passed. Wait for your own review.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Signals-only stock day-trading scanner")
    parser.add_argument("--capital", type=float, default=750.0)
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD"],
    )
    args = parser.parse_args()

    if not 500 <= args.capital <= 1000:
        print("Note: configured capital is outside the initial $500–$1,000 design range.")

    print("\nAI STOCK DAY-TRADING AGENT — SIGNALS ONLY")
    print(f"Account model: ${args.capital:,.2f}")
    print(f"Risk budget/trade (0.5%): ${args.capital * 0.005:.2f}")
    print(f"Daily stop threshold (1%): ${args.capital * 0.01:.2f}")
    print(f"Scan time: {datetime.now(ET).strftime('%Y-%m-%d %I:%M:%S %p ET')}")
    print("Data may be delayed. Confirm quotes and candle closes with your broker.\n")

    for symbol in args.symbols:
        try:
            result = analyze(symbol.upper(), args.capital)
            print("-" * 72)
            for key, value in result.items():
                if isinstance(value, float):
                    print(f"{key:>16}: {value:,.2f}")
                else:
                    print(f"{key:>16}: {value}")
        except Exception as exc:
            print("-" * 72)
            print(f"{symbol.upper():>16}: DATA ERROR — {exc}")

    print("\nNo trades were placed. Review every signal manually.")
    print("This starter does not track open positions or enforce a live daily loss lock.")


if __name__ == "__main__":
    main()
