import os
import json
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

BINANCE_BASE_URL = os.getenv("BINANCE_BASE_URL", "https://data-api.binance.vision")
ALPHA_BASE_URL = os.getenv("ALPHA_BASE_URL", "https://www.binance.com")
QUOTE_ASSET = os.getenv("QUOTE_ASSET", "USDT")

MIN_DAILY_VOLUME_USD = float(os.getenv("MIN_DAILY_VOLUME_USD", "1000000"))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.25"))
MIN_ORDERBOOK_DEPTH_USD = float(os.getenv("MIN_ORDERBOOK_DEPTH_USD", "15000"))
MAX_CANDIDATES_FOR_GEMINI = int(os.getenv("MAX_CANDIDATES_FOR_GEMINI", "6"))
COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", "180"))
SIGNIFICANT_PRICE_CHANGE_PCT = float(os.getenv("SIGNIFICANT_PRICE_CHANGE_PCT", "3.0"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

STATE_FILE = Path(os.getenv("STATE_FILE", "alert_state.json"))
REQUEST_TIMEOUT = 15

EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "GBP", "TRY", "BRL",
    "AEUR", "EURI", "USDE", "USD1", "RLUSD", "PAXG"
}


def load_state() -> Dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: Dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def get_json(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def fetch_spot_usdt_symbols() -> List[Dict[str, Any]]:
    tickers = get_json(f"{BINANCE_BASE_URL}/api/v3/ticker/24hr")
    candidates = []
    for t in tickers:
        symbol = t.get("symbol", "")
        if not symbol.endswith(QUOTE_ASSET):
            continue
        base = symbol[: -len(QUOTE_ASSET)]
        if base in EXCLUDED_BASES or base.endswith(("UP", "DOWN", "BULL", "BEAR")):
            continue
        try:
            quote_vol = float(t.get("quoteVolume", 0.0))
            last_price = float(t.get("lastPrice", 0.0))
            price_change_pct = float(t.get("priceChangePercent", 0.0))
        except (TypeError, ValueError):
            continue
        if last_price <= 0 or quote_vol < MIN_DAILY_VOLUME_USD:
            continue
        candidates.append({
            "market": "Spot",
            "symbol": symbol,
            "display_name": symbol,
            "price": last_price,
            "volume_24h_usd": quote_vol,
            "change_24h_pct": price_change_pct,
        })
    candidates.sort(key=lambda x: x["volume_24h_usd"], reverse=True)
    return candidates


def fetch_alpha_usdt_symbols() -> List[Dict[str, Any]]:
    try:
        res = get_json(f"{ALPHA_BASE_URL}/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list")
        tokens = res.get("data", []) if isinstance(res, dict) else []
    except Exception as e:
        print(f"Alpha list unavailable: {e}")
        return []

    candidates = []
    for t in tokens:
        alpha_id = t.get("alphaId", "")
        token_sym = t.get("symbol", "")
        if not alpha_id or not token_sym:
            continue
        try:
            vol24 = float(t.get("volume24h", 0.0) or 0.0)
            price = float(t.get("price", 0.0) or 0.0)
            chg24 = float(t.get("percentChange24h", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if price <= 0 or vol24 < MIN_DAILY_VOLUME_USD:
            continue
        pair_symbol = f"{alpha_id}{QUOTE_ASSET}"
        candidates.append({
            "market": "Alpha",
            "symbol": pair_symbol,
            "display_name": f"{token_sym} (Alpha)",
            "price": price,
            "volume_24h_usd": vol24,
            "change_24h_pct": chg24,
        })
    candidates.sort(key=lambda x: x["volume_24h_usd"], reverse=True)
    return candidates


def check_spread_and_depth(market: str, symbol: str) -> Optional[Dict[str, float]]:
    if market == "Alpha":
        res = get_json(f"{ALPHA_BASE_URL}/bapi/defi/v1/public/alpha-trade/fullDepth", params={"symbol": symbol, "limit": 50})
        book = res.get("data", {}) if isinstance(res, dict) else {}
    else:
        book = get_json(f"{BINANCE_BASE_URL}/api/v3/depth", params={"symbol": symbol, "limit": 50})

    bids = book.get("bids", [])
    asks = book.get("asks", [])
    if not bids or not asks:
        return None
    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    if best_bid <= 0 or best_ask <= 0:
        return None
    mid = (best_bid + best_ask) / 2.0
    spread_pct = ((best_ask - best_bid) / mid) * 100.0
    if spread_pct > MAX_SPREAD_PCT:
        return None
    lower_bound = mid * 0.99
    upper_bound = mid * 1.01
    bid_depth_usd = sum(float(p) * float(q) for p, q in bids if float(p) >= lower_bound)
    ask_depth_usd = sum(float(p) * float(q) for p, q in asks if float(p) <= upper_bound)
    if min(bid_depth_usd, ask_depth_usd) < MIN_ORDERBOOK_DEPTH_USD:
        return None
    return {
        "spread_pct": round(spread_pct, 4),
        "bid_depth_1pct_usd": round(bid_depth_usd, 2),
        "ask_depth_1pct_usd": round(ask_depth_usd, 2),
        "bid_ask_ratio": round(bid_depth_usd / max(ask_depth_usd, 1.0), 2),
    }


def fetch_klines(market: str, symbol: str, interval: str, limit: int = 120) -> List[Dict[str, float]]:
    if market == "Alpha":
        res = get_json(
            f"{ALPHA_BASE_URL}/bapi/defi/v1/public/alpha-trade/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
        )
        raw = res.get("data", []) if isinstance(res, dict) else []
    else:
        raw = get_json(
            f"{BINANCE_BASE_URL}/api/v3/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
        )
    return [
        {
            "open_time": int(k[0]),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
            "quote_volume": float(k[7]) if len(k) > 7 else float(k[5]) * float(k[4]),
        }
        for k in raw
    ]


def ema(values: List[float], period: int) -> List[float]:
    if not values:
        return []
    k = 2.0 / (period + 1)
    result = [values[0]]
    for val in values[1:]:
        result.append(val * k + result[-1] * (1.0 - k))
    return result


def compute_rsi(closes: List[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def find_independent_sr_and_trendline(candles: List[Dict[str, float]]) -> Dict[str, Any]:
    if len(candles) < 25:
        raise ValueError("Not enough candles")
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    volumes = [c["quote_volume"] for c in candles]
    last_candle = candles[-1]
    prev_candle = candles[-2]
    current_price = last_candle["close"]

    swing_highs: List[Tuple[int, float]] = []
    swing_lows: List[Tuple[int, float]] = []
    window = 3
    for i in range(window, len(candles) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            swing_highs.append((i, highs[i]))
        if lows[i] == min(lows[i - window : i + window + 1]):
            swing_lows.append((i, lows[i]))

    supports = sorted({round(p, 8) for _, p in swing_lows if p <= current_price}, reverse=True)[:3]
    resistances = sorted({round(p, 8) for _, p in swing_highs if p >= current_price})[:3]

    support_trend_slope = None
    resistance_trend_slope = None
    if len(swing_lows) >= 2:
        (i1, p1), (i2, p2) = swing_lows[-2], swing_lows[-1]
        if i2 > i1 and p1 > 0:
            support_trend_slope = round(((p2 - p1) / p1) / (i2 - i1) * 100, 4)
    if len(swing_highs) >= 2:
        (i1, p1), (i2, p2) = swing_highs[-2], swing_highs[-1]
        if i2 > i1 and p1 > 0:
            resistance_trend_slope = round(((p2 - p1) / p1) / (i2 - i1) * 100, 4)

    ema20 = ema(closes, 20)[-1]
    ema50 = ema(closes, 50)[-1]
    rsi14 = compute_rsi(closes, 14)

    avg_vol_20 = sum(volumes[-21:-1]) / 20.0 if len(volumes) >= 21 else (sum(volumes) / max(len(volumes), 1))
    vol_ratio = round(volumes[-1] / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0

    if current_price > ema20 > ema50:
        trend = "صاعد"
    elif current_price < ema20 < ema50:
        trend = "هابط"
    else:
        trend = "عرضي / انتقالي"

    nearest_support = supports[0] if supports else min(lows[-30:])
    dist_to_support_pct = round(((current_price - nearest_support) / current_price) * 100, 2)

    candle_range = max(last_candle["high"] - last_candle["low"], 1e-12)
    is_bullish_candle = last_candle["close"] > last_candle["open"]
    close_position = (last_candle["close"] - last_candle["low"]) / candle_range
    is_bullish_engulfing = (
        is_bullish_candle
        and prev_candle["close"] < prev_candle["open"]
        and last_candle["close"] >= prev_candle["open"]
        and last_candle["open"] <= prev_candle["close"]
    )

    return {
        "trend": trend,
        "close": current_price,
        "ema20": round(ema20, 8),
        "ema50": round(ema50, 8),
        "rsi14": rsi14,
        "volume_ratio_vs_avg20": vol_ratio,
        "supports": supports,
        "resistances": resistances,
        "dist_to_nearest_support_pct": dist_to_support_pct,
        "support_trendline_slope_pct": support_trend_slope,
        "resistance_trendline_slope_pct": resistance_trend_slope,
        "is_bullish_candle": is_bullish_candle and close_position >= 0.55,
        "is_bullish_engulfing": is_bullish_engulfing,
    }


def evaluate_three_strategies(
    tf4h: Dict[str, Any],
    tf1h: Dict[str, Any],
    tf15m: Dict[str, Any],
    depth_info: Dict[str, float],
) -> Optional[Dict[str, Any]]:
    near_hr_support = tf1h["dist_to_nearest_support_pct"] <= 2.5 or tf4h["dist_to_nearest_support_pct"] <= 3.5
    ascending_trendline = (
        (tf1h["support_trendline_slope_pct"] is not None and tf1h["support_trendline_slope_pct"] > 0)
        or (tf4h["support_trendline_slope_pct"] is not None and tf4h["support_trendline_slope_pct"] > 0)
    )
    s1_passed = near_hr_support or (ascending_trendline and tf1h["dist_to_nearest_support_pct"] <= 4.0)

    rsi_healthy = (28 <= tf1h["rsi14"] <= 64) and (tf15m["rsi14"] >= tf1h["rsi14"] or tf15m["rsi14"] >= 45)
    ema_reclaim_15m = tf15m["close"] > tf15m["ema20"]
    candle_confirm = tf15m["is_bullish_candle"] or tf15m["is_bullish_engulfing"]
    s2_passed = rsi_healthy and ema_reclaim_15m and candle_confirm

    volume_spike = tf15m["volume_ratio_vs_avg20"] >= 1.35 or tf1h["volume_ratio_vs_avg20"] >= 1.25
    orderbook_support = depth_info["bid_ask_ratio"] >= 0.95
    s3_passed = volume_spike and orderbook_support

    if not (s1_passed and s2_passed and s3_passed):
        return None

    setup_type = "استمرار صاعد" if tf4h["trend"] ==
