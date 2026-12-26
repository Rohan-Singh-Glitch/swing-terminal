#!/usr/bin/env python3
"""
NSE Evening Swing Scanner — Fresh IPO Inside Bar + Tight Base + Volume Dry-Up
-----------------------------------------------------------------------------
Built for an evening post-market routine (after 3:30 PM IST).
Scans a watchlist (<= 100 NSE symbols) for:
  1. Fresh IPO Inside Bars (3 to 20 trading days post-listing, e.g., Atomberg / Oravel / Encube style)
  2. Tight IPO Bases (21 to 55 trading days) & Tight Bases near the 50 EMA
  3. Inside Bar (today's high <= yesterday's high and today's low >= yesterday's low)
  4. Volume dry-up (vs prior day & Day-1 IPO listing spike or 20-day average)
  5. Ready-to-enter FYERS Automate numbers (Pivot, Limit Cap, Stop-Loss, Qty, +2R BE, +3R 50% Target)

Usage:
  pip install yfinance pandas numpy
  python swing_scanner.py --watchlist watchlist.txt --capital 20000
  python swing_scanner.py --symbols ATOMBERG,ORAVEL,ENCUBE,BEL,CDSL --capital 20000
  python swing_scanner.py --watchlist watchlist.txt --ipo-only --csv
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None  # Handled gracefully in main() so offline tests still work


# -----------------------------
# Configurable Rulebook Defaults
# -----------------------------
DEFAULT_CAPITAL_PER_TRADE = 20_000.0
MAX_WATCHLIST_SIZE = 100
MIN_CANDLES_REQUIRED = 3    # Catch brand-new IPOs as early as Day 3!
FRESH_IPO_MAX_DAYS = 20     # Brand-new IPO inside-bar window (3-20 sessions)
IPO_BASE_MAX_DAYS = 55      # Maturing IPO base before 50 EMA stabilizes
MIN_STOP_PCT = 1.0
IDEAL_STOP_MAX_PCT = 3.5    # Your 2% to 3.5% stop rule
LIMIT_BUFFER_PCT = 0.5      # Max limit order buffer above pivot
PIVOT_TICK_BUFFER_PCT = 0.05
TICK_SIZE = 0.05            # Standard NSE equity tick size

REGIME_INDICES = {
    "Nifty 50": ["^NSEI", "NIFTYBEES.NS"],
    "Nifty Midcap 150": ["NIFTY_MIDCAP_150.NS", "MID150BEES.NS", "^NSEMDCP50"],
    "Nifty MidSmallcap 400": ["NIFTY_MIDSML_400.NS", "MIDSML400.NS", "MIDSMALL.NS"],
}

SAMPLE_WATCHLIST = [
    "TRENT", "DIXON", "BEL", "HAL", "CDSL",
    "BSE", "MCX", "KPITTECH", "PERSISTENT", "COFORGE",
    "POLYCAB", "CGPOWER", "CUMMINSIND", "SIEMENS", "ABB",
]


@dataclass
class ScanResult:
    symbol: str
    setup_type: str
    days_listed: int
    score: int
    close: float
    inside_bar: bool
    vol_dryup: bool
    upper_half_close: bool
    close_pos_pct: float
    range_10d_pct: float
    ema50_dist_pct: Optional[float]
    up_dn_vol_ratio: float
    pivot_buy: float
    limit_cap: float
    stop_loss: float
    stop_pct: float
    stop_fits_rule: bool
    qty: int
    be_trigger_2r: float
    target_50pct_3r: float
    ema10: float
    ema21: float
    listing_day_high: Optional[float]
    ldh_dist_pct: Optional[float]
    ldh_breakout_pivot: Optional[float]
    rs_vs_nifty_20d: Optional[float]
    stage2_hh_hl: bool
    is_linear: bool
    linearity_r2: float
    above_10_21_ema: bool
    strong_volume: bool
    checklist_passed: int
    notes: str


@dataclass
class IndexRegime:
    name: str
    ticker: str
    close: float
    ema20: float
    ema50: float
    ret_20d_pct: float
    above_20ema: bool
    above_50ema: bool


def round_tick(price: float, direction: str = "nearest") -> float:
    """Round a price to the nearest NSE ₹0.05 tick."""
    if direction == "up":
        return round(math.ceil(price / TICK_SIZE) * TICK_SIZE, 2)
    if direction == "down":
        return round(math.floor(price / TICK_SIZE) * TICK_SIZE, 2)
    return round(round(price / TICK_SIZE) * TICK_SIZE, 2)


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize yfinance OHLCV columns (handles both flat and MultiIndex columns)."""
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()
    df = df[needed].dropna().copy()
    return df


def analyze_stock(
    symbol: str,
    df: pd.DataFrame,
    capital_per_trade: float = DEFAULT_CAPITAL_PER_TRADE,
    max_stop_pct: float = IDEAL_STOP_MAX_PCT,
    nifty_df: Optional[pd.DataFrame] = None,
) -> Optional[ScanResult]:
    """
    Evaluate a single stock's daily OHLCV dataframe against the rulebook:
      - Fresh IPO Inside Bars (3 to 20 daily candles post-listing)
      - Maturing IPO Bases (21 to 55 candles) & Tight Bases near 50 EMA
      - Strict Inside Bar + Volume dry-up + 20-candle buyer control
      - Position sizing & FYERS Automate order levels
    """
    df = normalize_df(df)
    days_listed = len(df)
    if days_listed < MIN_CANDLES_REQUIRED:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    ema10 = close.ewm(span=min(10, days_listed), adjust=False).mean()
    ema21 = close.ewm(span=min(21, days_listed), adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    vol_ma20 = vol.rolling(min(20, days_listed), min_periods=2).mean()

    t_high, t_low, t_close, t_vol = (
        float(high.iloc[-1]),
        float(low.iloc[-1]),
        float(close.iloc[-1]),
        float(vol.iloc[-1]),
    )
    p_high, p_low, p_vol = (
        float(high.iloc[-2]),
        float(low.iloc[-2]),
        float(vol.iloc[-2]),
    )
    day1_vol = float(vol.iloc[0])
    day1_high = float(high.iloc[0])
    cur_ema10 = float(ema10.iloc[-1])
    cur_ema21 = float(ema21.iloc[-1])
    cur_ema50 = float(ema50.iloc[-1])
    cur_vol_ma20 = float(vol_ma20.iloc[-1]) if not np.isnan(vol_ma20.iloc[-1]) else p_vol

    if t_close <= 0 or t_high <= 0:
        return None

    is_fresh_ipo = days_listed <= FRESH_IPO_MAX_DAYS
    is_ipo_base = FRESH_IPO_MAX_DAYS < days_listed < IPO_BASE_MAX_DAYS

    # 1. Inside Bar check (strict)
    inside_bar = (t_high <= p_high) and (t_low >= p_low)

    # 2. Closing position within today's bar (upper 50% = buyers absorbing supply)
    bar_range = max(t_high - t_low, 1e-9)
    close_pos_pct = ((t_close - t_low) / bar_range) * 100.0
    upper_half_close = close_pos_pct >= 50.0

    # 3. Volume dry-up check (IPO-aware: compares vs Day-1 listing spike as well)
    if is_fresh_ipo:
        vol_dryup = (t_vol < p_vol) and (t_vol <= day1_vol * 0.40)
    else:
        vol_dryup = (t_vol < p_vol) and (t_vol < cur_vol_ma20)

    # 4. Buyer vs Seller volume ratio (uses available candles up to 20)
    last20 = df.tail(20)
    green_days = last20[last20["Close"] >= last20["Open"]]
    red_days = last20[last20["Close"] < last20["Open"]]
    avg_green_vol = float(green_days["Volume"].mean()) if len(green_days) > 0 else 0.0
    avg_red_vol = float(red_days["Volume"].mean()) if len(red_days) > 0 else 1.0
    up_dn_vol_ratio = avg_green_vol / max(avg_red_vol, 1.0)

    # 5. Tightness check (for Fresh IPOs, exclude Day-1 listing wick if >= 4 candles)
    if is_fresh_ipo and days_listed >= 4:
        tight_slice = df.iloc[1:].tail(min(5, days_listed - 1))
    else:
        tight_slice = df.tail(min(10, days_listed))
    slice_high = float(tight_slice["High"].max())
    slice_low = float(tight_slice["Low"].min())
    range_10d_pct = ((slice_high - slice_low) / t_close) * 100.0
    is_tight_base = range_10d_pct <= (14.0 if is_fresh_ipo else 12.0)

    # Recent volatility contraction
    daily_pct_range = (high - low) / close
    if days_listed >= 10:
        atr5 = float(daily_pct_range.tail(5).mean())
        atr20 = float(daily_pct_range.tail(min(20, days_listed)).mean())
        is_contracting = atr5 < (atr20 * 0.85) if atr20 > 0 else False
    else:
        # For 3-9 day IPOs, check if today's % range is smaller than prior day & Day 1
        is_contracting = float(daily_pct_range.iloc[-1]) < float(daily_pct_range.iloc[-2])

    # 6. Setup classification
    ema50_dist_pct: Optional[float] = None
    near_50_ema = False
    if is_fresh_ipo:
        setup_type = "FRESH_IPO_IB" if inside_bar else "FRESH_IPO"
    elif is_ipo_base:
        setup_type = "IPO_BASE"
    else:
        ema50_dist_pct = ((t_close - cur_ema50) / cur_ema50) * 100.0
        near_50_ema = (-2.0 <= ema50_dist_pct <= 12.0) and (t_close >= cur_ema50 * 0.98)
        if near_50_ema and is_tight_base:
            setup_type = "50EMA_TIGHT"
        elif is_tight_base:
            setup_type = "FLAG_TIGHT"
        else:
            setup_type = "WATCH"

    # 7. Exact FYERS Automate Order Levels (anchored to Inside Bar)
    pivot_buy = round_tick(t_high * (1 + PIVOT_TICK_BUFFER_PCT / 100.0), "up")
    limit_cap = round_tick(pivot_buy * (1 + LIMIT_BUFFER_PCT / 100.0), "up")
    natural_sl = round_tick(t_low * (1 - PIVOT_TICK_BUFFER_PCT / 100.0), "down")
    stop_pct = ((pivot_buy - natural_sl) / pivot_buy) * 100.0
    stop_fits_rule = MIN_STOP_PCT <= stop_pct <= max_stop_pct

    effective_sl = natural_sl
    sl_note = ""
    if stop_pct > max_stop_pct:
        effective_sl = round_tick(pivot_buy * (1 - max_stop_pct / 100.0), "down")
        sl_note = f"Bar {stop_pct:.1f}% > {max_stop_pct:.1f}% cap"

    risk_per_share = max(pivot_buy - effective_sl, TICK_SIZE)
    qty = max(int(capital_per_trade // pivot_buy), 1)
    be_trigger_2r = round_tick(pivot_buy + 2.0 * risk_per_share, "up")
    target_50pct_3r = round_tick(pivot_buy + 3.0 * risk_per_share, "up")

    # 8. Composite Score (0 to 100)
    score = 0
    notes_list: List[str] = []

    if inside_bar:
        score += 30
        notes_list.append("IB")
    if is_tight_base:
        score += 20
        notes_list.append(f"Tight{len(tight_slice)}d")
    if is_contracting:
        score += 10
        notes_list.append("Contracting")
    listing_day_high: Optional[float] = None
    ldh_dist_pct: Optional[float] = None
    ldh_breakout_pivot: Optional[float] = None
    if is_fresh_ipo or is_ipo_base:
        listing_day_high = round(day1_high, 2)
        ldh_dist_pct = round(((t_close - day1_high) / day1_high) * 100.0, 1)
        ldh_breakout_pivot = round_tick(day1_high * (1 + PIVOT_TICK_BUFFER_PCT / 100.0), "up")

    if is_fresh_ipo:
        score += 15
        notes_list.append(f"Day-{days_listed} IPO")
    elif is_ipo_base or near_50_ema:
        score += 15
        notes_list.append("IPO Base" if is_ipo_base else "Near50EMA")

    if ldh_dist_pct is not None:
        if -6.0 <= ldh_dist_pct <= 2.0:
            score = min(100, score + 10)
            notes_list.append(f"NearLDH({ldh_breakout_pivot:.2f})")
        elif ldh_dist_pct > 2.0:
            notes_list.append(f"AboveLDH({listing_day_high:.2f})")
    if vol_dryup:
        score += 15
        notes_list.append("VolDryUp")
    if upper_half_close:
        score += 5
    if up_dn_vol_ratio >= 1.15:
        score += 5
        notes_list.append("Buyers>Sellers")
    # 8b. Relative Strength vs Nifty 50 (over available window up to 20 sessions)
    rs_vs_nifty_20d: Optional[float] = None
    if nifty_df is not None and not nifty_df.empty and len(df) >= 3:
        lookback = min(20, len(df) - 1, len(nifty_df) - 1)
        if lookback >= 2:
            stk_ret = ((float(close.iloc[-1]) / float(close.iloc[-1 - lookback])) - 1.0) * 100.0
            n_close = nifty_df["Close"]
            n_ret = ((float(n_close.iloc[-1]) / float(n_close.iloc[-1 - lookback])) - 1.0) * 100.0
            rs_vs_nifty_20d = round(stk_ret - n_ret, 1)
            if rs_vs_nifty_20d >= 5.0:
                score = min(100, score + 5)
                notes_list.append(f"RS+{rs_vs_nifty_20d:.1f}%")

    # 8c. 4-Point Clean Structure Checklist:
    #   1) Stage 2 (Higher Highs & Higher Lows)
    if days_listed >= 40:
        recent20_hi, prior20_hi = float(high.iloc[-20:].max()), float(high.iloc[-40:-20].max())
        recent20_lo, prior20_lo = float(low.iloc[-20:].min()), float(low.iloc[-40:-20].min())
        ema50_rising = float(ema50.iloc[-1]) > float(ema50.iloc[-10])
        stage2_hh_hl = (t_close >= cur_ema50) and ema50_rising and (recent20_hi >= prior20_hi * 0.99) and (recent20_lo > prior20_lo)
    else:
        # For fresh IPOs: constructive upper-half hold or higher low vs initial low
        mid_ipo = (float(high.max()) + float(low.min())) / 2.0
        stage2_hh_hl = (t_close >= mid_ipo) and (float(low.iloc[-1]) >= float(low.min()))

    #   2) Linear price action (smooth trend via R^2 on last <=20 closes + low chop)
    lin_window = close.tail(min(20, days_listed)).to_numpy(dtype=float)
    if len(lin_window) >= 5 and np.std(lin_window) > 0:
        x_idx = np.arange(len(lin_window), dtype=float)
        corr = float(np.corrcoef(x_idx, lin_window)[0, 1])
        linearity_r2 = round(corr * corr, 2) if not np.isnan(corr) else 0.0
    else:
        linearity_r2 = 0.0
    daily_rets = close.pct_change().tail(min(20, days_listed)).abs()
    wild_days = int((daily_rets > 0.06).sum())
    is_linear = (linearity_r2 >= 0.60 and wild_days <= 2) or (is_tight_base and wild_days <= 1)

    #   3) Above 10 & 21 EMA
    above_10_21_ema = (t_close >= cur_ema10) and (t_close >= cur_ema21)

    #   4) Strong volumes (buyer participation)
    strong_volume = (up_dn_vol_ratio >= 1.15) or (is_fresh_ipo and vol_dryup)

    checklist_passed = int(stage2_hh_hl) + int(is_linear) + int(above_10_21_ema) + int(strong_volume)
    if checklist_passed == 4:
        score = min(100, score + 10)
        notes_list.append("4/4Check")

    if sl_note:
        notes_list.append(sl_note)

    return ScanResult(
        symbol=symbol.replace(".NS", ""),
        setup_type=setup_type,
        days_listed=days_listed,
        score=score,
        close=round(t_close, 2),
        inside_bar=inside_bar,
        vol_dryup=vol_dryup,
        upper_half_close=upper_half_close,
        close_pos_pct=round(close_pos_pct, 1),
        range_10d_pct=round(range_10d_pct, 1),
        ema50_dist_pct=round(ema50_dist_pct, 1) if ema50_dist_pct is not None else None,
        up_dn_vol_ratio=round(up_dn_vol_ratio, 2),
        pivot_buy=pivot_buy,
        limit_cap=limit_cap,
        stop_loss=effective_sl,
        stop_pct=round(stop_pct, 2),
        stop_fits_rule=stop_fits_rule,
        qty=qty,
        be_trigger_2r=be_trigger_2r,
        target_50pct_3r=target_50pct_3r,
        ema10=round(cur_ema10, 2),
        ema21=round(cur_ema21, 2),
        listing_day_high=listing_day_high,
        ldh_dist_pct=ldh_dist_pct,
        ldh_breakout_pivot=ldh_breakout_pivot,
        rs_vs_nifty_20d=rs_vs_nifty_20d,
        stage2_hh_hl=stage2_hh_hl,
        is_linear=is_linear,
        linearity_r2=linearity_r2,
        above_10_21_ema=above_10_21_ema,
        strong_volume=strong_volume,
        checklist_passed=checklist_passed,
        notes=", ".join(notes_list),
    )


def load_watchlist(watchlist_path: Optional[Path], symbols_arg: Optional[str]) -> List[str]:
    """Load NSE symbols from CLI flag or watchlist file (creating a sample if absent)."""
    if symbols_arg:
        raw = [s.strip().upper() for s in symbols_arg.split(",") if s.strip()]
    else:
        path = watchlist_path or Path("watchlist.txt")
        if not path.exists():
            path.write_text("\n".join(SAMPLE_WATCHLIST) + "\n", encoding="utf-8")
            print(f"[i] Created starter watchlist at {path.resolve()} — replace with your <=100 symbols.")
        raw = [
            line.strip().upper()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    seen = set()
    clean: List[str] = []
    for sym in raw:
        base = sym.replace(".NS", "").replace("NSE:", "").replace("-EQ", "")
        if base and base not in seen:
            seen.add(base)
            clean.append(base)

    if len(clean) > MAX_WATCHLIST_SIZE:
        print(
            f"[!] Warning: Watchlist has {len(clean)} symbols (rulebook cap is {MAX_WATCHLIST_SIZE}). "
            f"Trimming to first {MAX_WATCHLIST_SIZE}."
        )
        clean = clean[:MAX_WATCHLIST_SIZE]
    return clean


NSE_UDIFF_URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{date_str}_F_0000.csv.zip"
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/zip,application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/",
}


def parse_udiff_bhavcopy_bytes(raw_bytes: bytes, symbols_set: set[str]) -> pd.DataFrame:
    """Parse a zipped NSE UDiFF CM Bhavcopy CSV and filter to requested EQ/BE/SM symbols."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            return pd.DataFrame()
        with zf.open(csv_names[0]) as fh:
            df = pd.read_csv(fh, low_memory=False)

    df.columns = [str(c).strip() for c in df.columns]
    sym_col = "TckrSymb" if "TckrSymb" in df.columns else "SYMBOL"
    srs_col = "SctySrs" if "SctySrs" in df.columns else "SERIES"
    dt_col = "TradDt" if "TradDt" in df.columns else "TIMESTAMP"
    o_col = "OpnPric" if "OpnPric" in df.columns else "OPEN"
    h_col = "HghPric" if "HghPric" in df.columns else "HIGH"
    l_col = "LwPric" if "LwPric" in df.columns else "LOW"
    c_col = "ClsPric" if "ClsPric" in df.columns else "CLOSE"
    v_col = "TtlTradgVol" if "TtlTradgVol" in df.columns else "TOTTRDQTY"

    needed = [sym_col, o_col, h_col, l_col, c_col, v_col]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()

    if srs_col in df.columns:
        df = df[df[srs_col].astype(str).str.strip().isin({"EQ", "BE", "SM", "ST", "BZ"})]

    df[sym_col] = df[sym_col].astype(str).str.strip().str.upper()
    if symbols_set:
        df = df[df[sym_col].isin(symbols_set)]
    if df.empty:
        return pd.DataFrame()

    out = pd.DataFrame({
        "Symbol": df[sym_col].values,
        "Date": pd.to_datetime(df[dt_col].values) if dt_col in df.columns else pd.NaT,
        "Open": pd.to_numeric(df[o_col], errors="coerce").values,
        "High": pd.to_numeric(df[h_col], errors="coerce").values,
        "Low": pd.to_numeric(df[l_col], errors="coerce").values,
        "Close": pd.to_numeric(df[c_col], errors="coerce").values,
        "Volume": pd.to_numeric(df[v_col], errors="coerce").values,
    }).dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    return out


def fetch_nse_bhavcopy_data(
    symbols: Optional[List[str]],
    trading_days: int = 65,
    cache_dir: Path = Path("bhavcopy_cache"),
) -> dict[str, pd.DataFrame]:
    """
    Download and cache official NSE UDiFF daily Bhavcopy zips (includes every Day-1 IPO).
    Note: Raw Bhavcopy prices are unadjusted for historical splits/bonuses.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    symbols_set = set(symbols) if symbols else set()
    frames: List[pd.DataFrame] = []
    found_days = 0
    cursor = datetime.now()

    for _ in range(trading_days * 2 + 20):
        if found_days >= trading_days:
            break
        if cursor.weekday() >= 5:
            cursor -= timedelta(days=1)
            continue

        date_str = cursor.strftime("%Y%m%d")
        cache_file = cache_dir / f"bhavcopy_{date_str}.zip"
        raw_bytes: Optional[bytes] = None

        if cache_file.exists() and cache_file.stat().st_size > 200:
            raw_bytes = cache_file.read_bytes()
        else:
            url = NSE_UDIFF_URL.format(date_str=date_str)
            req = urllib.request.Request(url, headers=NSE_HEADERS)
            try:
                with urllib.request.urlopen(req, timeout=12) as resp:
                    if resp.status == 200:
                        raw_bytes = resp.read()
                        if len(raw_bytes) > 200:
                            cache_file.write_bytes(raw_bytes)
            except Exception:
                raw_bytes = None

        if raw_bytes:
            try:
                day_df = parse_udiff_bhavcopy_bytes(raw_bytes, symbols_set)
                if not day_df.empty:
                    if day_df["Date"].isna().all():
                        day_df["Date"] = pd.Timestamp(cursor.date())
                    frames.append(day_df)
                found_days += 1
            except Exception:
                pass

        cursor -= timedelta(days=1)

    if not frames:
        return {}

    combined = pd.concat(frames, ignore_index=True)
    out: dict[str, pd.DataFrame] = {}
    for sym, grp in combined.groupby("Symbol"):
        g = grp.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").set_index("Date")
        out[str(sym)] = g[["Open", "High", "Low", "Close", "Volume"]].copy()
    return out


def discover_universe(
    all_data: dict[str, pd.DataFrame],
    manual_symbols: List[str],
    max_total: int = MAX_WATCHLIST_SIZE,
    min_ipo_turnover_cr: float = 5.0,
    min_leader_turnover_cr: float = 10.0,
) -> tuple[List[str], dict[str, int]]:
    """
    Build a <=100-stock universe directly from NSE Bhavcopy:
      1. Manual watchlist.txt symbols (always kept first)
      2. All liquid Fresh IPOs (3 to 55 trading days, avg daily turnover >= ₹5 Cr)
      3. Strongest 20-day momentum leaders above 21 & 50 EMA (turnover >= ₹10 Cr)
    """
    selected: List[str] = []
    seen: set[str] = set()
    counts = {"manual": 0, "fresh_ipo": 0, "leaders": 0}

    # 1. Keep manual watchlist pins first
    for sym in manual_symbols:
        if sym in all_data and sym not in seen and len(selected) < max_total:
            selected.append(sym)
            seen.add(sym)
            counts["manual"] += 1

    # 2. Auto-discover all liquid Fresh IPOs (3 to 55 trading days in Bhavcopy)
    ipo_candidates: List[tuple[float, str]] = []
    leader_candidates: List[tuple[float, str]] = []

    for sym, df in all_data.items():
        if sym in seen or df is None or len(df) < MIN_CANDLES_REQUIRED:
            continue
        days = len(df)
        close = df["Close"]
        vol = df["Volume"]
        avg_turnover_cr = float((close * vol).tail(min(20, days)).mean()) / 1e7

        if days < IPO_BASE_MAX_DAYS:
            if avg_turnover_cr >= min_ipo_turnover_cr:
                ipo_candidates.append((avg_turnover_cr, sym))
        else:
            if avg_turnover_cr < min_leader_turnover_cr or days < 50:
                continue
            cur = float(close.iloc[-1])
            ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
            ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
            if cur >= ema21 and cur >= ema50:
                ret20 = ((cur / float(close.iloc[-21])) - 1.0) * 100.0
                leader_candidates.append((ret20, sym))

    # Add highest-liquidity Fresh IPOs first
    ipo_candidates.sort(reverse=True)
    for _, sym in ipo_candidates:
        if len(selected) >= max_total:
            break
        selected.append(sym)
        seen.add(sym)
        counts["fresh_ipo"] += 1

    # Fill remaining slots up to max_total with strongest 20-day leaders
    leader_candidates.sort(reverse=True)
    for _, sym in leader_candidates:
        if len(selected) >= max_total:
            break
        selected.append(sym)
        seen.add(sym)
        counts["leaders"] += 1

    return selected, counts


def fetch_daily_data(symbols: List[str], period: str = "6mo") -> dict[str, pd.DataFrame]:
    """Batch-download daily OHLCV data from Yahoo Finance for NSE (.NS) symbols."""
    if yf is None:
        raise RuntimeError("Missing 'yfinance'. Install it with: pip install yfinance pandas numpy")

    tickers = [f"{s}.NS" for s in symbols]
    data = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    out: dict[str, pd.DataFrame] = {}
    if len(tickers) == 1:
        out[symbols[0]] = normalize_df(data)
    else:
        for sym, tkr in zip(symbols, tickers):
            if tkr in data.columns.get_level_values(0):
                out[sym] = normalize_df(data[tkr])
    return out


def evaluate_index_df(name: str, ticker: str, df: pd.DataFrame) -> Optional[IndexRegime]:
    df = normalize_df(df)
    if len(df) < 21:
        return None
    c = df["Close"]
    ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    cur = float(c.iloc[-1])
    ret20 = ((cur / float(c.iloc[-21])) - 1.0) * 100.0
    return IndexRegime(
        name=name,
        ticker=ticker,
        close=round(cur, 2),
        ema20=round(ema20, 2),
        ema50=round(ema50, 2),
        ret_20d_pct=round(ret20, 2),
        above_20ema=cur >= ema20,
        above_50ema=cur >= ema50,
    )


def fetch_market_regime(period: str = "6mo") -> tuple[List[IndexRegime], Optional[pd.DataFrame]]:
    """Fetch Nifty 50, Nifty Midcap 150, and Nifty MidSmallcap 400 (with ETF/proxy fallbacks)."""
    if yf is None:
        return [], None
    regimes: List[IndexRegime] = []
    nifty_df: Optional[pd.DataFrame] = None
    for name, candidates in REGIME_INDICES.items():
        for ticker in candidates:
            try:
                raw = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
                df = normalize_df(raw)
                if len(df) >= 21:
                    reg = evaluate_index_df(name, ticker, df)
                    if reg is not None:
                        regimes.append(reg)
                        if name == "Nifty 50":
                            nifty_df = df
                        break
            except Exception:
                continue
    return regimes, nifty_df


def summarize_regime(regimes: List[IndexRegime]) -> tuple[str, float]:
    """Return (regime_label, position_size_multiplier) prioritizing MidSmallcap 400 & Midcap 150."""
    if not regimes:
        return "UNKNOWN (default 100%)", 1.0
    above_count = sum(1 for r in regimes if r.above_20ema)
    midsml = next((r for r in regimes if "MidSmallcap" in r.name), None)
    if above_count == len(regimes):
        return "STRONG UPTREND -> Full Size (100%, 4 slots)", 1.0
    if above_count == 0:
        return "WEAK / RISK-OFF -> Cash / Defensive (25% max)", 0.25
    if midsml is not None and not midsml.above_20ema:
        return "CAUTIOUS (MidSmallcap 400 < 20EMA) -> Half Size (50%, max 2 slots)", 0.5
    return "MIXED REGIME -> Half Size (50%, max 2 slots)", 0.5


def print_report(
    results: List[ScanResult],
    show_all: bool,
    ipo_only: bool,
    capital: float,
    regimes: Optional[List[IndexRegime]] = None,
) -> None:
    """Print a clean terminal table of focus-list candidates and FYERS Automate levels."""
    pool = results
    if ipo_only:
        pool = [r for r in pool if r.setup_type in ("FRESH_IPO_IB", "FRESH_IPO", "IPO_BASE")]

    if not show_all:
        filtered = [r for r in pool if r.inside_bar and r.score >= 45]
    else:
        filtered = [r for r in pool if r.score >= 35]

    filtered.sort(
        key=lambda r: (r.setup_type == "FRESH_IPO_IB", r.inside_bar, r.stop_fits_rule, r.score),
        reverse=True,
    )

    print("\n" + "=" * 118)
    if regimes:
        label, _ = summarize_regime(regimes)
        print(f" MARKET REGIME: {label}")
        for idx in regimes:
            st = "ABOVE 20EMA" if idx.above_20ema else "BELOW 20EMA"
            print(f"   - {idx.name:<22} ({idx.ticker:<19}): {idx.close:>9.2f} | 20EMA: {idx.ema20:>9.2f} | 20d: {idx.ret_20d_pct:+5.1f}% [{st}]")
        print("-" * 118)
    print(f" NSE EVENING SWING SCANNER  |  Capital/Trade: ₹{capital:,.0f}  |  Matches: {len(filtered)} / {len(results)} scanned")
    print("=" * 118)

    if not filtered:
        print(" No high-conviction Inside Bar + Tight Base / Fresh IPO setups found today.")
        print(" Tip: Re-run with --show-all to inspect developing tight bases without an inside bar.")
        print("=" * 118 + "\n")
        return

    header = (
        f"{'SYMBOL':<11} {'SETUP':<12} {'AGE':>4} {'SCR':>3} {'IB':>2} {'DRY':>3} "
        f"{'PIVOT':>9} {'LIM_CAP':>9} {'STOP':>9} {'SL%':>5} {'QTY':>5} "
        f"{'+2R BE':>9} {'+3R 50%':>9}  NOTES"
    )
    print(header)
    print("-" * 118)
    for r in filtered[:20]:
        ib_flag = "Y" if r.inside_bar else "-"
        dry_flag = "Y" if r.vol_dryup else "-"
        age_str = f"{r.days_listed}d" if r.days_listed < 55 else "55d+"
        sl_flag = f"{r.stop_pct:>4.1f}%"
        print(
            f"{r.symbol:<11} {r.setup_type:<12} {age_str:>4} {r.score:>3} {ib_flag:>2} {dry_flag:>3} "
            f"{r.pivot_buy:>9.2f} {r.limit_cap:>9.2f} {r.stop_loss:>9.2f} {sl_flag:>5} {r.qty:>5} "
            f"{r.be_trigger_2r:>9.2f} {r.target_50pct_3r:>9.2f}  {r.notes}"
        )
    print("-" * 118)
    print(" Execution checklist for FYERS Automate (top 4-5 names):")
    print("   1. Run your 10-second chart check (fresh IPOs: verify shrinking red/consolidation volume vs Day 1).")
    print("   2. Trigger after 9:25 AM: LTP crosses above PIVOT and LTP <= LIM_CAP.")
    print("   3. Attach STOP immediately; shift SL to (PIVOT * 1.006) once +2R BE hits.")
    print("   4. Book 50% at +3R 50%, trail remaining 50% on daily close below 10EMA/21EMA (or prior day low on <10d IPOs).")
    print("=" * 118 + "\n")


def format_telegram_message(
    results: List[ScanResult],
    regimes: Optional[List[IndexRegime]],
    capital: float,
    dashboard_url: str = "https://rohan-singh-glitch.github.io/swing-terminal/",
) -> str:
    """Build a concise mobile-friendly HTML Telegram message with top 5 setups."""
    today_str = datetime.now().strftime("%d %b %Y")
    lines = [f"<b>📈 NSE SWING FOCUS LIST — {today_str}</b>"]

    if regimes:
        label, _ = summarize_regime(regimes)
        lines.append(f"<b>Regime:</b> {label}")
        idx_bits = []
        for r in regimes:
            icon = "🟢" if r.above_20ema else "🔴"
            short = r.name if r.name == "Nifty 50" else r.name.replace("Nifty ", "")
            idx_bits.append(f"{icon} {short}")
        lines.append(" | ".join(idx_bits))

    lines.append(f"<b>Per-Trade Size:</b> ₹{capital:,.0f}")
    lines.append("")

    focus = [r for r in results if r.inside_bar and r.score >= 45]
    focus.sort(
        key=lambda r: (r.setup_type == "FRESH_IPO_IB", r.checklist_passed == 4, r.stop_fits_rule, r.score),
        reverse=True,
    )

    if not focus:
        lines.append("<i>No high-conviction Inside Bar / Fresh IPO setups today. Stay patient and protect capital.</i>")
    else:
        lines.append(f"<b>Top {min(len(focus), 5)} Setups (after 9:25 AM):</b>")
        for r in focus[:5]:
            ipo_tag = f" [Day-{r.days_listed} IPO]" if r.days_listed <= 20 else ""
            rs_tag = f" | RS {r.rs_vs_nifty_20d:+.1f}%" if r.rs_vs_nifty_20d is not None else ""
            lines.append(
                f"• <b>{r.symbol}</b>{ipo_tag} ({r.checklist_passed}/4{rs_tag}) — Score {r.score}"
            )
            lines.append(
                f"  Buy: <code>{r.pivot_buy:.2f}</code> (Cap <code>{r.limit_cap:.2f}</code>) | SL: <code>{r.stop_loss:.2f}</code> ({r.stop_pct:.1f}%) | Qty: <b>{r.qty}</b>"
            )
            extra = f" | LDH: <code>{r.ldh_breakout_pivot:.2f}</code>" if r.ldh_breakout_pivot else ""
            lines.append(
                f"  +2R BE: <code>{r.be_trigger_2r:.2f}</code> | +3R 50%: <code>{r.target_50pct_3r:.2f}</code>{extra}"
            )

    lines.append("")
    lines.append(f'🔗 <a href="{dashboard_url}">Open Full Terminal &amp; IB Calc</a>')
    return "\n".join(lines)


def send_telegram_alert(message_html: str) -> bool:
    """Send HTML message via Telegram Bot API using TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID env vars."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[i] Telegram skipped (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set).")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": message_html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                print("[+] Sent Focus List alert to Telegram.")
                return True
            print(f"[!] Telegram returned HTTP {resp.status}")
            return False
    except Exception as exc:
        print(f"[!] Telegram send failed: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evening NSE Swing Scanner (Fresh IPO Inside Bar + Tight 50 EMA Base + Volume Dry-Up)"
    )
    parser.add_argument("--watchlist", type=Path, default=Path("watchlist.txt"), help="Path to watchlist.txt (<=100 symbols)")
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated NSE symbols (overrides --watchlist)")
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL_PER_TRADE, help="Capital per trade in INR (default: 20000)")
    parser.add_argument("--max-stop", type=float, default=IDEAL_STOP_MAX_PCT, help="Max stop-loss %% (default: 3.5)")
    parser.add_argument("--ipo-only", action="store_true", help="Only show Fresh IPO (3-20d) and IPO Base (<55d) setups")
    parser.add_argument("--show-all", action="store_true", help="Also show tight bases without an inside bar")
    parser.add_argument("--source", choices=["auto", "bhavcopy", "yfinance"], default="auto", help="Data source (default: auto = NSE Bhavcopy with yfinance fallback)")
    parser.add_argument("--csv", action="store_true", help="Export results to focus_list_YYYY-MM-DD.csv and latest_scan.csv")
    parser.add_argument("--write-latest", action="store_true", help="Also write latest_scan.csv and latest_regime.json for GitHub Pages")
    parser.add_argument("--telegram", action="store_true", help="Send top focus setups to Telegram via env secrets")
    parser.add_argument("--auto-discover", action="store_true", help="Auto-discover all liquid Fresh IPOs + top RS leaders (up to 100 total) from NSE Bhavcopy")
    args = parser.parse_args()

    symbols = load_watchlist(args.watchlist, args.symbols)
    if not symbols:
        print("[!] Watchlist is empty.")
        return 1

    print("[*] Checking Market Regime (Nifty 50, Nifty Midcap 150, Nifty MidSmallcap 400)...")
    regimes, nifty_df = fetch_market_regime()
    _, size_mult = summarize_regime(regimes)
    effective_capital = round(args.capital * size_mult, 2)

    data_map: dict[str, pd.DataFrame] = {}
    if args.source in ("auto", "bhavcopy"):
        if args.auto_discover:
            print("[*] Fetching full NSE UDiFF Bhavcopy to auto-discover Fresh IPOs & top RS leaders...")
            all_bhav = fetch_nse_bhavcopy_data(None)
            if all_bhav:
                symbols, counts = discover_universe(all_bhav, symbols, max_total=MAX_WATCHLIST_SIZE)
                data_map = {sym: all_bhav[sym] for sym in symbols if sym in all_bhav}
                print(
                    f"[+] Auto-discovered {len(symbols)} stocks "
                    f"({counts['manual']} manual + {counts['fresh_ipo']} fresh IPOs + {counts['leaders']} RS leaders)."
                )
        else:
            print(f"[*] Fetching official NSE UDiFF Bhavcopy for {len(symbols)} symbols...")
            data_map = fetch_nse_bhavcopy_data(symbols)
            if data_map:
                print(f"[+] Loaded {len(data_map)}/{len(symbols)} symbols from NSE Bhavcopy.")

        if not data_map:
            if args.source == "bhavcopy":
                print("[!] Could not fetch NSE Bhavcopy files (check network/market holiday).")
                return 1
            print("[!] NSE Bhavcopy unavailable from this IP; falling back to yfinance on watchlist.txt...")

    if not data_map and args.source in ("auto", "yfinance"):
        print(f"[*] Fetching daily EOD candles via yfinance for {len(symbols)} NSE symbols...")
        try:
            data_map = fetch_daily_data(symbols)
        except Exception as exc:
            print(f"[!] Data fetch failed: {exc}")
            return 1

    results: List[ScanResult] = []
    for sym in symbols:
        df = data_map.get(sym)
        if df is not None and not df.empty:
            res = analyze_stock(
                sym, df, capital_per_trade=effective_capital, max_stop_pct=args.max_stop, nifty_df=nifty_df
            )
            if res is not None:
                results.append(res)

    print_report(results, show_all=args.show_all, ipo_only=args.ipo_only, capital=effective_capital, regimes=regimes)

    if (args.csv or args.write_latest) and results:
        df_out = pd.DataFrame([asdict(r) for r in results]).sort_values(
            by=["inside_bar", "score"], ascending=False
        )
        if args.csv:
            out_file = Path(f"focus_list_{datetime.now().strftime('%Y-%m-%d')}.csv")
            df_out.to_csv(out_file, index=False)
            print(f"[i] Exported full scan to {out_file.resolve()}")
        if args.write_latest:
            df_out.to_csv(Path("latest_scan.csv"), index=False)
            regime_payload = {
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
                "nifty50": next((r.above_20ema for r in regimes if r.name == "Nifty 50"), True),
                "midcap150": next((r.above_20ema for r in regimes if "Midcap 150" in r.name), True),
                "midsml400": next((r.above_20ema for r in regimes if "MidSmallcap 400" in r.name), True),
            }
            Path("latest_regime.json").write_text(json.dumps(regime_payload, indent=2), encoding="utf-8")
            print("[i] Updated latest_scan.csv and latest_regime.json for web UI.")

    if args.telegram:
        dash_url = os.environ.get("DASHBOARD_URL", "https://rohan-singh-glitch.github.io/swing-terminal/")
        msg = format_telegram_message(results, regimes, effective_capital, dashboard_url=dash_url)
        send_telegram_alert(msg)

    return 0


if __name__ == "__main__":
    sys.exit(main())