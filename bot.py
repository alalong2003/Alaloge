import os
import json
import math
import time
import base64
import argparse
import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import requests

# =========================
# الإعدادات العامة (ENV)
# =========================
BINANCE_BASE_URL = os.getenv("BINANCE_BASE_URL", "https://data-api.binance.vision")
ALPHA_BASE_URL = os.getenv("ALPHA_BASE_URL", "https://www.binance.com")
QUOTE_ASSET = os.getenv("QUOTE_ASSET", "USDT")

# فلاتر السيولة المعتمدة
MIN_DAILY_VOLUME_USD = float(os.getenv("MIN_DAILY_VOLUME_USD", "1000000"))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.25"))
MIN_ORDERBOOK_DEPTH_USD = float(os.getenv("MIN_ORDERBOOK_DEPTH_USD", "15000"))

# حد أدنى لقوة التوافق الفني (مقياس إرشادي وليس احتمال ربح)
MIN_SCORE_TO_ALERT = int(os.getenv("MIN_SCORE_TO_ALERT", "70"))
MIN_RR_RATIO = float(os.getenv("MIN_RR_RATIO", "1.5"))
MAX_STOP_PCT = float(os.getenv("MAX_STOP_PCT", "4.0"))
MAX_CANDIDATES_FOR_GEMINI = int(os.getenv("MAX_CANDIDATES_FOR_GEMINI", "6"))
MAX_ALERTS_PER_SCAN = int(os.getenv("MAX_ALERTS_PER_SCAN", "10"))
COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", "180"))
SIGNIFICANT_PRICE_CHANGE_PCT = float(os.getenv("SIGNIFICANT_PRICE_CHANGE_PCT", "3.0"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

STATE_FILE = Path(os.getenv("STATE_FILE", "alert_state.json"))
CHARTS_DIR = Path(os.getenv("CHARTS_DIR", "charts"))
REQUEST_TIMEOUT = 15

EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "GBP", "TRY", "BRL",
    "AEUR", "EURI", "USDE", "USD1", "RLUSD", "PAXG"
}


def load_state() -> Dict[str, Any]:
    if STATE_FILE.exists():
        try:
            value = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError):
            # Keep the damaged file for diagnosis; start with a clean in-memory state.
            return {}
    return {}


def save_state(state: Dict[str, Any]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = STATE_FILE.with_suffix(STATE_FILE.suffix + ".tmp")
    tmp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(STATE_FILE)


def get_json(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as exc:
            last_error = exc
            status = exc.response.status_code if exc.response is not None else 0
            if status not in {408, 425, 429, 500, 502, 503, 504} or attempt == 2:
                raise
            retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
            try:
                delay = min(10.0, max(0.0, float(retry_after))) if retry_after else 0.8 * (2 ** attempt)
            except (TypeError, ValueError):
                delay = 0.8 * (2 ** attempt)
            time.sleep(delay)
        except (requests.ConnectionError, requests.Timeout, ValueError) as exc:
            last_error = exc
            if attempt == 2:
                raise
            time.sleep(0.8 * (2 ** attempt))
    assert last_error is not None
    raise last_error


# =========================
# 1. جلب بيانات Spot و Alpha
# =========================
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
        if not all(math.isfinite(v) for v in (quote_vol, last_price, price_change_pct)):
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
        tokens = (res.get("data") if isinstance(res, dict) else None) or []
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
            liq_usd = float(t.get("liquidity", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (vol24, price, chg24, liq_usd)):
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
            "liquidity_usd": liq_usd,
            "change_24h_pct": chg24,
        })
    candidates.sort(key=lambda x: x["volume_24h_usd"], reverse=True)
    return candidates


def check_spread_and_depth(market: str, symbol: str) -> Optional[Dict[str, float]]:
    if market == "Alpha":
        res = get_json(f"{ALPHA_BASE_URL}/bapi/defi/v1/public/alpha-trade/fullDepth", params={"symbol": symbol, "limit": 50})
        book = (res.get("data") if isinstance(res, dict) else None) or {}
    else:
        book = get_json(f"{BINANCE_BASE_URL}/api/v3/depth", params={"symbol": symbol, "limit": 50})

    if not isinstance(book, dict):
        return None
    bids = book.get("bids", [])
    asks = book.get("asks", [])
    if not isinstance(bids, list) or not isinstance(asks, list) or not bids or not asks:
        return None
    try:
        best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
    except (IndexError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and v > 0 for v in (best_bid, best_ask)) or best_bid >= best_ask:
        return None
    mid = (best_bid + best_ask) / 2.0
    spread_pct = ((best_ask - best_bid) / mid) * 100.0
    if not math.isfinite(spread_pct) or spread_pct > MAX_SPREAD_PCT:
        return None
    lower_bound = mid * 0.99
    upper_bound = mid * 1.01

    def valid_depth(levels: List[Any], side: str) -> float:
        total = 0.0
        for level in levels:
            try:
                price, quantity = float(level[0]), float(level[1])
            except (IndexError, TypeError, ValueError):
                continue
            if not math.isfinite(price) or not math.isfinite(quantity) or price <= 0 or quantity <= 0:
                continue
            if (side == "bid" and price >= lower_bound) or (side == "ask" and price <= upper_bound):
                total += price * quantity
        return total

    bid_depth_usd = valid_depth(bids, "bid")
    ask_depth_usd = valid_depth(asks, "ask")
    if min(bid_depth_usd, ask_depth_usd) < MIN_ORDERBOOK_DEPTH_USD:
        return None
    return {
        "spread_pct": round(spread_pct, 4),
        "bid_depth_1pct_usd": round(bid_depth_usd, 2),
        "ask_depth_1pct_usd": round(ask_depth_usd, 2),
        "bid_ask_ratio": round(bid_depth_usd / max(ask_depth_usd, 1.0), 2),
    }


def fetch_klines(market: str, symbol: str, interval: str, limit: int = 240) -> List[Dict[str, float]]:
    if market == "Alpha":
        res = get_json(
            f"{ALPHA_BASE_URL}/bapi/defi/v1/public/alpha-trade/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
        )
        raw = (res.get("data") if isinstance(res, dict) else None) or []
    else:
        raw = get_json(
            f"{BINANCE_BASE_URL}/api/v3/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
        )
    parsed = []
    for k in raw:
        if not isinstance(k, (list, tuple)) or len(k) < 6:
            continue
        try:
            ot = int(k[0])
            ot_ms = ot * 1000 if ot < 1_000_000_000_000 else ot
            op, hi, lo, cl, vol = float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])
            qvol = float(k[7]) if len(k) > 7 and k[7] is not None else vol * cl
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (op, hi, lo, cl, vol, qvol)):
            continue
        parsed.append({
            "open_time": ot_ms,
            "open": op,
            "high": hi,
            "low": lo,
            "close": cl,
            "volume": vol,
            "quote_volume": qvol,
        })
    interval_ms = {"1h": 60 * 60_000, "4h": 4 * 60 * 60_000}.get(interval)
    if interval_ms is None:
        raise ValueError(f"Unsupported interval: {interval}")
    now_ms = int(time.time() * 1000)
    return [c for c in parsed if c["open_time"] + interval_ms <= now_ms]


def fetch_klines_paginated(market: str, symbol: str, interval: str, total_limit: int = 1000) -> List[Dict[str, float]]:
    if market != "Spot" or total_limit <= 1000:
        return fetch_klines(market, symbol, interval, min(total_limit, 1000))
    interval_ms = {"1h": 60 * 60_000, "4h": 4 * 60 * 60_000}[interval]
    now_ms = int(time.time() * 1000)
    all_candles: List[Dict[str, float]] = []
    end_time: Optional[int] = None
    remaining = total_limit
    while remaining > 0:
        batch = min(remaining, 1000)
        params: Dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": batch}
        if end_time is not None:
            params["endTime"] = end_time
        raw = get_json(f"{BINANCE_BASE_URL}/api/v3/klines", params=params)
        parsed = [
            {
                "open_time": int(k[0]) * (1000 if int(k[0]) < 1_000_000_000_000 else 1),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "quote_volume": float(k[7]) if len(k) > 7 else float(k[5]) * float(k[4]),
            }
            for k in raw
        ]
        closed = [c for c in parsed if c["open_time"] + interval_ms <= now_ms]
        if not closed:
            break
        all_candles = closed + all_candles
        end_time = closed[0]["open_time"] - 1
        remaining -= len(closed)
        if len(parsed) < batch:
            break
    return all_candles[-total_limit:]


# =========================
# 2. المؤشرات الفنية وقراءة بنية الشارت (4h و 1h فقط)
# =========================
def ema_series(values: List[float], period: int) -> List[float]:
    if not values:
        return []
    k = 2.0 / (period + 1)
    result = [values[0]]
    for val in values[1:]:
        result.append(val * k + result[-1] * (1.0 - k))
    return result


def compute_rsi_series(closes: List[float], period: int = 14) -> List[float]:
    if len(closes) < 2:
        return [50.0]
    series = [50.0] * len(closes)
    if len(closes) < period + 1:
        return series
    changes = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    def _to_rsi(g: float, l: float) -> float:
        if g == 0 and l == 0:
            return 50.0
        if l == 0:
            return 100.0
        return round(100.0 - (100.0 / (1.0 + g / l)), 2)

    series[period] = _to_rsi(avg_gain, avg_loss)
    for idx in range(period, len(changes)):
        avg_gain = ((period - 1) * avg_gain + gains[idx]) / period
        avg_loss = ((period - 1) * avg_loss + losses[idx]) / period
        series[idx + 1] = _to_rsi(avg_gain, avg_loss)
    return series


def compute_rsi(closes: List[float], period: int = 14) -> float:
    return compute_rsi_series(closes, period)[-1]


def cluster_pivot_zones(pivots: List[Tuple[int, float]], tolerance: float) -> List[Dict[str, Any]]:
    if not pivots:
        return []
    groups: List[List[Tuple[int, float]]] = []
    for point in sorted(pivots, key=lambda item: item[1]):
        if not groups:
            groups.append([point])
            continue
        center = sum(price for _, price in groups[-1]) / len(groups[-1])
        if abs(point[1] - center) <= tolerance:
            groups[-1].append(point)
        else:
            groups.append([point])

    zones = []
    for group in groups:
        sorted_g = sorted(group, key=lambda x: x[0])
        distinct_touches: List[Tuple[int, float]] = []
        for idx_p, pr in sorted_g:
            if not distinct_touches or idx_p - distinct_touches[-1][0] >= 6:
                distinct_touches.append((idx_p, pr))
        prices = [price for _, price in distinct_touches]
        center = sum(prices) / len(prices)
        half_width = max(tolerance / 2.0, center * 0.0005)
        zones.append({
            "level": round(center, 8),
            "low": round(center - half_width, 8),
            "high": round(center + half_width, 8),
            "touches": len(distinct_touches),
            "confirmed_repeated": len(distinct_touches) >= 2,
            "first_index": distinct_touches[0][0],
            "last_index": distinct_touches[-1][0],
        })
    return sorted(zones, key=lambda zone: zone["level"])


def fit_pivot_trendline(
    pivots: List[Tuple[int, float]], candles: List[Dict[str, float]], atr: float, role: str
) -> Optional[Dict[str, Any]]:
    points = pivots[-8:]
    if len(points) < 3:
        return None
    xs = [float(i) for i, _ in points]
    ys = [float(price) for _, price in points]
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom <= 0:
        return None
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
    intercept = y_mean - slope * x_mean
    predicted = [intercept + slope * x for x in xs]
    ss_res = sum((y - yhat) ** 2 for y, yhat in zip(ys, predicted))
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    r_squared = 1.0 if ss_tot == 0 else max(0.0, min(1.0, 1.0 - ss_res / ss_tot))

    touch_tolerance = max(atr * 0.70, y_mean * 0.0025)
    touches = sum(abs(y - yhat) <= touch_tolerance for y, yhat in zip(ys, predicted))
    if touches < 2 or r_squared < 0.35:
        return None

    ref_price = max(candles[-1]["close"], 1e-12)
    slope_pct = slope / ref_price * 100.0
    if role == "support" and slope_pct < -0.02:
        return None
    if role == "resistance" and slope_pct > 0.02:
        return None

    direction = "صاعد" if slope_pct > 0.005 else "هابط" if slope_pct < -0.005 else "أفقي"
    start_x = int(xs[0])
    end_x = len(candles) - 1
    start_y = intercept + slope * start_x
    prev_y = intercept + slope * max(end_x - 1, 0)
    now_y = intercept + slope * end_x

    last_c = candles[-1]
    prev_c = candles[-2]
    buf = max(atr * 0.15, now_y * 0.001)
    line_status = "سليم"
    if role == "resistance":
        if prev_c["close"] > prev_y + buf and abs(last_c["low"] - now_y) <= touch_tolerance and last_c["close"] >= now_y - buf:
            line_status = "اختراق وإعادة اختبار خط الاتجاه الهابط"
        elif last_c["close"] > now_y + buf:
            line_status = "اختراق خط الاتجاه الهابط"
    elif role == "support":
        if prev_c["close"] < prev_y - buf and abs(last_c["high"] - now_y) <= touch_tolerance and last_c["close"] <= now_y + buf:
            line_status = "كسر وإعادة اختبار خط الاتجاه الصاعد"
        elif last_c["close"] < now_y - buf:
            line_status = "كسر خط الاتجاه الصاعد"

    return {
        "role": role,
        "direction": direction,
        "slope": slope,
        "intercept": intercept,
        "slope_pct_per_candle": round(slope_pct, 5),
        "r_squared": round(r_squared, 3),
        "touches": touches,
        "pivot_count": len(points),
        "start_index": start_x,
        "end_index": end_x,
        "start_price": round(start_y, 8),
        "projected_price_now": round(now_y, 8),
        "status": line_status,
    }


def _zone_near(zones: List[Dict[str, Any]], price: float, side: str) -> Optional[Dict[str, Any]]:
    if side == "above":
        candidates = [z for z in zones if z["level"] >= price]
        return min(candidates, key=lambda z: z["level"]) if candidates else None
    candidates = [z for z in zones if z["level"] <= price]
    return max(candidates, key=lambda z: z["level"]) if candidates else None


def classify_price_action(
    prev_candle: Dict[str, float],
    last_candle: Dict[str, float],
    support_zones: List[Dict[str, Any]],
    resistance_zones: List[Dict[str, Any]],
    trendline_sup: Optional[Dict[str, Any]],
    trendline_res: Optional[Dict[str, Any]],
    volume_ratio: float,
    atr: float,
) -> Dict[str, Any]:
    prev_close, close = prev_candle["close"], last_candle["close"]
    buffer = max(atr * 0.12, close * 0.0008)
    confirmed_vol = volume_ratio >= 1.25
    bullish_close = last_candle["close"] > last_candle["open"]
    bearish_close = last_candle["close"] < last_candle["open"]

    res_above = _zone_near(resistance_zones, prev_close, "above")
    res_below = _zone_near(resistance_zones, prev_close, "below")
    sup_below = _zone_near(support_zones, prev_close, "below")
    sup_above = _zone_near(support_zones, prev_close, "above")

    if trendline_res and "إعادة اختبار" in trendline_res["status"]:
        return {"classification": trendline_res["status"], "bias": "صاعد", "level": trendline_res["projected_price_now"], "volume_confirmed": confirmed_vol}
    if trendline_sup and "كسر وإعادة اختبار" in trendline_sup["status"]:
        return {"classification": trendline_sup["status"], "bias": "هابط", "level": trendline_sup["projected_price_now"], "volume_confirmed": confirmed_vol}

    if res_above and last_candle["high"] > res_above["high"] + buffer and close <= res_above["high"]:
        return {"classification": "اختراق مقاومة كاذب", "bias": "هابط", "level": res_above["level"], "volume_confirmed": confirmed_vol}
    for rz in resistance_zones:
        if prev_close > rz["high"] + buffer and close <= rz["high"]:
            return {"classification": "اختراق مقاومة كاذب", "bias": "هابط", "level": rz["level"], "volume_confirmed": confirmed_vol}
    if sup_below and last_candle["low"] < sup_below["low"] - buffer and close >= sup_below["low"]:
        return {"classification": "كسر دعم كاذب", "bias": "صاعد", "level": sup_below["level"], "volume_confirmed": confirmed_vol}
    for sz in support_zones:
        if prev_close < sz["low"] - buffer and close >= sz["low"]:
            return {"classification": "كسر دعم كاذب", "bias": "صاعد", "level": sz["level"], "volume_confirmed": confirmed_vol}

    if res_below and prev_close > res_below["high"] and last_candle["low"] <= res_below["high"] + buffer and close > res_below["high"] and bullish_close:
        return {"classification": "إعادة اختبار المقاومة بعد اختراقها", "bias": "صاعد", "level": res_below["level"], "volume_confirmed": confirmed_vol}

    if sup_above and prev_close < sup_above["low"] and last_candle["high"] >= sup_above["low"] - buffer and close < sup_above["low"] and bearish_close:
        return {"classification": "إعادة اختبار الدعم بعد كسره", "bias": "هابط", "level": sup_above["level"], "volume_confirmed": confirmed_vol}

    if res_above and prev_close <= res_above["high"] + buffer and close > res_above["high"] + buffer and bullish_close and confirmed_vol:
        return {"classification": "اختراق مقاومة حقيقي", "bias": "صاعد", "level": res_above["level"], "volume_confirmed": True}
    if res_below and prev_close > res_below["high"] + buffer and close > res_below["high"] + buffer and confirmed_vol:
        return {"classification": "اختراق مقاومة حقيقي", "bias": "صاعد", "level": res_below["level"], "volume_confirmed": True}
    if sup_below and prev_close >= sup_below["low"] - buffer and close < sup_below["low"] - buffer and bearish_close and confirmed_vol:
        return {"classification": "كسر دعم حقيقي", "bias": "هابط", "level": sup_below["level"], "volume_confirmed": True}
    if sup_above and prev_close < sup_above["low"] - buffer and close < sup_above["low"] - buffer and confirmed_vol:
        return {"classification": "كسر دعم حقيقي", "bias": "هابط", "level": sup_above["level"], "volume_confirmed": True}

    if sup_below and last_candle["low"] <= sup_below["high"] + buffer and close > sup_below["high"] and bullish_close:
        return {"classification": "ارتداد من الدعم", "bias": "صاعد", "level": sup_below["level"], "volume_confirmed": confirmed_vol}
    if res_above and last_candle["high"] >= res_above["low"] - buffer and close < res_above["low"] and bearish_close:
        return {"classification": "رفض السعر عند المقاومة", "bias": "هابط", "level": res_above["level"], "volume_confirmed": confirmed_vol}

    if trendline_res and trendline_res["status"] == "اختراق خط الاتجاه الهابط" and bullish_close:
        return {"classification": "اختراق خط الاتجاه الهابط", "bias": "صاعد", "level": trendline_res["projected_price_now"], "volume_confirmed": confirmed_vol}

    return {"classification": "حركة عرضية داخل النطاق", "bias": "محايد", "level": None, "volume_confirmed": confirmed_vol}


def analyze_timeframe(candles: List[Dict[str, float]], timeframe_name: str) -> Dict[str, Any]:
    if len(candles) < 30:
        raise ValueError(f"Not enough candles for {timeframe_name}")

    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    opens = [c["open"] for c in candles]
    volumes = [c["quote_volume"] for c in candles]
    last_candle, prev_candle = candles[-1], candles[-2]
    current_price = last_candle["close"]

    swing_highs: List[Tuple[int, float]] = []
    swing_lows: List[Tuple[int, float]] = []
    window = 3
    for i in range(window, len(candles) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            if not swing_highs or i - swing_highs[-1][0] >= window + 1:
                swing_highs.append((i, highs[i]))
            elif highs[i] > swing_highs[-1][1]:
                swing_highs[-1] = (i, highs[i])
        if lows[i] == min(lows[i - window : i + window + 1]):
            if not swing_lows or i - swing_lows[-1][0] >= window + 1:
                swing_lows.append((i, lows[i]))
            elif lows[i] < swing_lows[-1][1]:
                swing_lows[-1] = (i, lows[i])

    ema9_s = ema_series(closes, 9)
    ema20_s = ema_series(closes, 20)
    ema50_s = ema_series(closes, 50)
    ema200_s = ema_series(closes, 200) if len(closes) >= 200 else []
    ema9 = ema9_s[-1]
    ema20 = ema20_s[-1]
    ema50 = ema50_s[-1]
    ema200 = ema200_s[-1] if ema200_s else None

    ema12_s = ema_series(closes, 12)
    ema26_s = ema_series(closes, 26)
    macd_line = [a - b for a, b in zip(ema12_s, ema26_s)]
    macd_signal = ema_series(macd_line, 9)
    macd_hist = [a - b for a, b in zip(macd_line, macd_signal)]

    rsi_s = compute_rsi_series(closes, 14)
    rsi14 = rsi_s[-1]

    true_ranges = []
    for i, candle in enumerate(candles):
        prev_c = closes[i - 1] if i > 0 else candle["close"]
        true_ranges.append(max(candle["high"] - candle["low"], abs(candle["high"] - prev_c), abs(candle["low"] - prev_c)))
    atr14 = sum(true_ranges[-14:]) / min(len(true_ranges), 14)
    avg_atr50 = sum(true_ranges[-50:]) / min(len(true_ranges), 50)
    tolerance = max(atr14 * 0.50, current_price * 0.0015)

    support_zones = cluster_pivot_zones(swing_lows, tolerance)
    resistance_zones = cluster_pivot_zones(swing_highs, tolerance)

    avg_vol_20 = sum(volumes[-21:-1]) / 20.0 if len(volumes) >= 21 else (sum(volumes) / max(len(volumes), 1))
    vol_ratio = round(volumes[-1] / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0
    ema50_rising = len(ema50_s) >= 6 and ema50_s[-1] > ema50_s[-6]

    if ema200 is not None:
        if current_price > ema50 > ema200 and ema50_rising:
            trend = "صاعد"
        elif current_price < ema50 < ema200 and not ema50_rising:
            trend = "هابط"
        else:
            trend = "عرضي / انتقالي"
    else:
        if current_price > ema20 > ema50 and ema50_rising:
            trend = "صاعد"
        elif current_price < ema20 < ema50 and not ema50_rising:
            trend = "هابط"
        else:
            trend = "عرضي / انتقالي"

    nearest_support = _zone_near(support_zones, current_price, "below")
    nearest_resistance = _zone_near(resistance_zones, current_price, "above")
    trendline_support = fit_pivot_trendline(swing_lows, candles, atr14, "support")
    trendline_resistance = fit_pivot_trendline(swing_highs, candles, atr14, "resistance")

    price_action = classify_price_action(
        prev_candle, last_candle, support_zones, resistance_zones,
        trendline_support, trendline_resistance, vol_ratio, atr14
    )

    full_range = max(last_candle["high"] - last_candle["low"], 1e-12)
    body = abs(last_candle["close"] - last_candle["open"])
    lower_wick = min(last_candle["open"], last_candle["close"]) - last_candle["low"]
    upper_wick = last_candle["high"] - max(last_candle["open"], last_candle["close"])
    close_position = (last_candle["close"] - last_candle["low"]) / full_range
    is_bullish_candle = last_candle["close"] > last_candle["open"] and close_position >= 0.55

    hh_structure = len(swing_highs) >= 2 and swing_highs[-1][1] > swing_highs[-2][1]
    hl_structure = len(swing_lows) >= 2 and swing_lows[-1][1] > swing_lows[-2][1]
    higher_close_5 = len(closes) >= 6 and closes[-1] > max(closes[-6:-1])
    range_20_high = max(highs[-21:-1]) if len(highs) >= 21 else max(highs)
    range_20_low = min(lows[-21:-1]) if len(lows) >= 21 else min(lows)
    range_20_pos = (current_price - range_20_low) / max(range_20_high - range_20_low, 1e-12)

    recent_bull_candles = sum(1 for c in candles[-6:] if c["close"] > c["open"])
    recent_green_vol_ratio = (
        sum(c["quote_volume"] for c in candles[-6:] if c["close"] > c["open"])
        / max(sum(c["quote_volume"] for c in candles[-6:] if c["close"] <= c["open"]), 1.0)
    )

    return {
        "timeframe": timeframe_name,
        "candles": candles,
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
        "trend": trend,
        "close": current_price,
        "open": opens[-1],
        "ema9": round(ema9, 8),
        "ema20": round(ema20, 8),
        "ema50": round(ema50, 8),
        "ema200": round(ema200, 8) if ema200 is not None else None,
        "ema20_prev": round(ema20_s[-2], 8) if len(ema20_s) >= 2 else round(ema20, 8),
        "ema50_prev": round(ema50_s[-2], 8) if len(ema50_s) >= 2 else round(ema50, 8),
        "macd": round(macd_line[-1], 8),
        "macd_prev": round(macd_line[-2], 8) if len(macd_line) >= 2 else 0.0,
        "macd_signal": round(macd_signal[-1], 8),
        "macd_hist": round(macd_hist[-1], 8),
        "macd_hist_prev": round(macd_hist[-2], 8) if len(macd_hist) >= 2 else 0.0,
        "atr14": round(atr14, 8),
        "avg_atr50": round(avg_atr50, 8),
        "rsi14": rsi14,
        "rsi_prev": rsi_s[-2] if len(rsi_s) >= 2 else rsi14,
        "volume_ratio_vs_avg20": vol_ratio,
        "supports": support_zones,
        "resistances": resistance_zones,
        "nearest_support": nearest_support,
        "nearest_resistance": nearest_resistance,
        "trendlines": {"support": trendline_support, "resistance": trendline_resistance},
        "price_action": price_action,
        "dist_to_nearest_support_pct": round(((current_price - nearest_support["level"]) / current_price) * 100, 2) if nearest_support else None,
        "is_bullish_candle": is_bullish_candle,
        "body_ratio": round(body / full_range, 3),
        "lower_wick_ratio": round(lower_wick / full_range, 3),
        "upper_wick_ratio": round(upper_wick / full_range, 3),
        "close_position": round(close_position, 3),
        "hh_structure": hh_structure,
        "hl_structure": hl_structure,
        "higher_close_5": higher_close_5,
        "range_20_pos": round(range_20_pos, 3),
        "recent_bull_candles": recent_bull_candles,
        "recent_green_vol_ratio": round(recent_green_vol_ratio, 2),
    }


# =========================
# 3. تقييم توافق فني شفاف (ليس احتمال ربح أو نسبة نجاح)
# =========================
BULLISH_TRIGGERS = {
    "اختراق مقاومة حقيقي",
    "كسر دعم كاذب",
    "ارتداد من الدعم",
    "إعادة اختبار المقاومة بعد اختراقها",
    "اختراق وإعادة اختبار خط الاتجاه الهابط",
    "اختراق خط الاتجاه الهابط",
}
BEARISH_BLOCKS = {
    "كسر دعم حقيقي",
    "اختراق مقاومة كاذب",
    "رفض السعر عند المقاومة",
    "إعادة اختبار الدعم بعد كسره",
    "كسر وإعادة اختبار خط الاتجاه الصاعد",
}


def score_setup(
    tf4h: Dict[str, Any], tf1h: Dict[str, Any], depth_info: Optional[Dict[str, float]]
) -> Optional[Dict[str, Any]]:
    """Heuristic confluence score (0-100); it is not a calibrated win probability."""
    pa1h, pa4h = tf1h["price_action"], tf4h["price_action"]
    if pa1h["classification"] in BEARISH_BLOCKS or pa4h["classification"] in BEARISH_BLOCKS:
        return None

    trigger_1h = pa1h["classification"] in BULLISH_TRIGGERS
    trigger_4h = pa4h["classification"] in BULLISH_TRIGGERS
    if not (trigger_1h or trigger_4h):
        return None
    if tf4h["trend"] == "هابط" and tf1h["trend"] == "هابط" and pa1h["classification"] not in {"كسر دعم كاذب", "ارتداد من الدعم"}:
        return None

    checks: List[Tuple[str, int, bool]] = [
        ("اتجاه 4h صاعد", 12, tf4h["trend"] == "صاعد"),
        ("اتجاه 1h صاعد", 9, tf1h["trend"] == "صاعد"),
        ("السعر فوق EMA50 على 4h", 5, tf4h["close"] > tf4h["ema50"]),
        ("السعر فوق EMA20 على 1h", 5, tf1h["close"] > tf1h["ema20"]),
        ("EMA20 أعلى من EMA50 على 1h", 4, tf1h["ema20"] > tf1h["ema50"]),
        ("محفز شرائي على 1h", 15, trigger_1h),
        ("محفز شرائي على 4h", 8, trigger_4h),
        ("قمم وقيعان صاعدة على 1h", 5, tf1h["hh_structure"] and tf1h["hl_structure"]),
        ("إغلاق أعلى من قمم آخر 5 شموع على 1h", 3, tf1h["higher_close_5"]),
        ("MACD صاعد على 1h", 5, tf1h["macd"] > tf1h["macd_signal"]),
        ("تحسن زخم MACD على 1h", 3, tf1h["macd_hist"] > tf1h["macd_hist_prev"]),
        ("RSI متوازن على 1h", 4, 48 <= tf1h["rsi14"] <= 70),
        ("RSI يدعم الاتجاه على 4h", 3, 45 <= tf4h["rsi14"] <= 70),
        ("حجم تداول أعلى من المتوسط على 1h", 4, tf1h["volume_ratio_vs_avg20"] >= 1.25),
        ("حجم تداول أعلى من المتوسط على 4h", 3, tf4h["volume_ratio_vs_avg20"] >= 1.15),
        ("أحجام الشموع الخضراء داعمة", 2, tf1h["recent_green_vol_ratio"] >= 1.20),
    ]
    if depth_info is not None:
        checks.extend([
            ("سبريد منخفض", 4, depth_info["spread_pct"] <= min(MAX_SPREAD_PCT, 0.10)),
            ("دفتر الأوامر متوازن لصالح الطلب", 3, depth_info["bid_ask_ratio"] >= 1.10),
            ("سيولة دفتر الأوامر كافية", 3, min(depth_info["bid_depth_1pct_usd"], depth_info["ask_depth_1pct_usd"]) >= MIN_ORDERBOOK_DEPTH_USD * 1.5),
        ])
    matched = [(name, points) for name, points, passed in checks if passed]
    available_weight = sum(points for _, points, _ in checks)
    score = int(round(100.0 * sum(points for _, points in matched) / max(available_weight, 1)))
    if score < MIN_SCORE_TO_ALERT:
        return None

    if score >= 85:
        quality = "قوي"
    elif score >= 75:
        quality = "جيد"
    else:
        quality = "متوسط"

    setup_type = pa1h["classification"] if trigger_1h else pa4h["classification"]
    return {
        "score": score,
        "quality_label": quality,
        "matched_factors_count": len(matched),
        "total_factors_count": len(checks),
        "top_factors": [name for name, _ in sorted(matched, key=lambda x: x[1], reverse=True)[:6]],
        "setup_type": setup_type,
    }


def build_risk_plan_with_resistances(tf4h: Dict[str, Any], tf1h: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Build an illustrative long plan; reject invalid or excessively wide risk."""
    entry = float(tf1h["close"])
    atr = float(tf1h["atr14"])
    if not math.isfinite(entry) or not math.isfinite(atr) or entry <= 0 or atr <= 0:
        return None

    stop = entry - max(1.5 * atr, entry * 0.008)
    support = tf1h.get("nearest_support")
    if support and support.get("low", entry) < entry and (entry - support["low"]) <= 3.0 * atr:
        stop = min(stop, float(support["low"]) - 0.25 * atr)
    if stop <= 0 or stop >= entry:
        return None
    risk = entry - stop
    if risk / entry * 100.0 > MAX_STOP_PCT:
        return None

    resistance_levels = sorted({
        round(float(zone["low"]) - 0.05 * atr, 8)
        for tf in (tf1h, tf4h)
        for zone in tf.get("resistances", [])
        if math.isfinite(float(zone.get("low", 0))) and float(zone["low"]) > entry + 0.5 * risk
    })
    nearest_resistance = tf1h.get("nearest_resistance")
    if nearest_resistance and nearest_resistance.get("low", 0) > entry:
        first_rr = (float(nearest_resistance["low"]) - entry) / risk
        if first_rr < 0.85 and not str(tf1h["price_action"]["classification"]).startswith("اختراق مقاومة"):
            return None

    targets: List[float] = []
    for level in resistance_levels:
        if not targets:
            if (level - entry) / risk >= 1.0:
                targets.append(level)
        elif level >= targets[-1] + 0.6 * risk:
            targets.append(level)
        if len(targets) == 3:
            break
    for multiple in (1.5, 2.5, 3.5):
        if len(targets) >= 3:
            break
        candidate = round(entry + multiple * risk, 8)
        if not targets or candidate > targets[-1] + 0.4 * risk:
            targets.append(candidate)

    targets = sorted(set(targets))[:3]
    if len(targets) < 2:
        return None
    raw_entry_low = min(entry, float(tf1h["ema20"])) if entry > tf1h["ema20"] else entry * 0.996
    entry_low = round(max(raw_entry_low, stop + 0.35 * risk), 8)
    entry_high = round(entry * 1.001, 8)
    stop_rounded = round(stop, 8)
    if not (stop_rounded < entry_low <= entry_high < targets[0] < targets[1]):
        return None
    rr_ratios = [round((target - entry) / risk, 2) for target in targets]
    if rr_ratios[1] < MIN_RR_RATIO:
        return None
    return {
        "entry_low": entry_low,
        "entry_high": entry_high,
        "reference_entry": round(entry, 8),
        "stop_loss": stop_rounded,
        "targets": targets,
        "rr_ratios": rr_ratios,
        "atr14_1h": round(atr, 8),
        "risk_pct": round(risk / entry * 100.0, 3),
    }


# =========================
# 4. رسم الشارت الفعلي (Matplotlib — 1h و 4h فقط)
# =========================
_CHART_TREND_EN = {
    "صاعد": "UP",
    "هابط": "DOWN",
    "عرضي / انتقالي": "RANGE",
}

_CHART_SETUP_EN = {
    "اختراق مقاومة حقيقي": "Confirmed Res Breakout",
    "اختراق مقاومة كاذب": "Fake Res Breakout",
    "كسر دعم حقيقي": "Confirmed Sup Breakdown",
    "كسر دعم كاذب": "Fake Sup Breakdown",
    "ارتداد من الدعم": "Support Bounce",
    "رفض السعر عند المقاومة": "Resistance Rejection",
    "إعادة اختبار المقاومة بعد اختراقها": "Res-to-Sup Retest",
    "إعادة اختبار الدعم بعد كسره": "Sup-to-Res Retest",
    "اختراق وإعادة اختبار خط الاتجاه الهابط": "Down-TL Break & Retest",
    "اختراق خط الاتجاه الهابط": "Down-TL Breakout",
    "كسر وإعادة اختبار خط الاتجاه الصاعد": "Up-TL Break & Retest",
    "كسر خط الاتجاه الصاعد": "Up-TL Breakdown",
    "حركة عرضية داخل النطاق": "Range-Bound",
}

_CHART_TL_DIR_EN = {"صاعد": "UP", "هابط": "DOWN", "أفقي": "FLAT"}


def _plot_timeframe_panel(ax: Any, tf_data: Dict[str, Any], title: str, risk_plan: Optional[Dict[str, Any]] = None) -> None:
    candles = tf_data["candles"][-80:]
    offset = len(tf_data["candles"]) - len(candles)
    n = len(candles)

    ax.set_facecolor("#0f172a")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.7)

    for idx, c in enumerate(candles):
        color = "#22c55e" if c["close"] >= c["open"] else "#ef4444"
        ax.plot([idx, idx], [c["low"], c["high"]], color=color, linewidth=0.9, zorder=2)
        body_low = min(c["open"], c["close"])
        body_h = max(abs(c["close"] - c["open"]), (c["high"] - c["low"]) * 0.04)
        rect = patches.Rectangle((idx - 0.32, body_low), 0.64, body_h, facecolor=color, edgecolor=color, zorder=3)
        ax.add_patch(rect)

    cur_p = tf_data["close"]
    sup_candidates = sorted(
        [z for z in tf_data["supports"] if z["level"] <= cur_p * 1.03] or tf_data["supports"],
        key=lambda z: (abs(z["level"] - cur_p), -z["touches"]),
    )[:3]
    res_candidates = sorted(
        [z for z in tf_data["resistances"] if z["level"] >= cur_p * 0.97] or tf_data["resistances"],
        key=lambda z: (abs(z["level"] - cur_p), -z["touches"]),
    )[:3]

    for z in sorted(sup_candidates, key=lambda x: x["level"]):
        alpha = 0.28 if z["confirmed_repeated"] else 0.14
        lw = 1.6 if z["confirmed_repeated"] else 0.9
        ax.axhspan(z["low"], z["high"], color="#22c55e", alpha=alpha, zorder=1)
        ax.axhline(z["level"], color="#4ade80", linestyle="-", linewidth=lw, alpha=0.85)
        ax.text(n + 0.5, z["level"], f"S {z['level']:.6g} ({z['touches']}x)", color="#86efac", fontsize=7.5, va="center")

    for z in sorted(res_candidates, key=lambda x: x["level"]):
        alpha = 0.28 if z["confirmed_repeated"] else 0.14
        lw = 1.6 if z["confirmed_repeated"] else 0.9
        ax.axhspan(z["low"], z["high"], color="#ef4444", alpha=alpha, zorder=1)
        ax.axhline(z["level"], color="#f87171", linestyle="-", linewidth=lw, alpha=0.85)
        ax.text(n + 0.5, z["level"], f"R {z['level']:.6g} ({z['touches']}x)", color="#fca5a5", fontsize=7.5, va="center")

    sh_x = [i - offset for i, _ in tf_data["swing_highs"] if i >= offset]
    sh_y = [p for i, p in tf_data["swing_highs"] if i >= offset]
    sl_x = [i - offset for i, _ in tf_data["swing_lows"] if i >= offset]
    sl_y = [p for i, p in tf_data["swing_lows"] if i >= offset]
    if sh_x:
        ax.scatter(sh_x, sh_y, color="#f59e0b", marker="v", s=24, zorder=4, label="Pivot High")
    if sl_x:
        ax.scatter(sl_x, sl_y, color="#38bdf8", marker="^", s=24, zorder=4, label="Pivot Low")

    for role, col in (("support", "#38bdf8"), ("resistance", "#f472b6")):
        tl = tf_data["trendlines"].get(role)
        if tl:
            x0 = max(0, tl["start_index"] - offset)
            x1 = n - 1
            y0 = tl["intercept"] + tl["slope"] * (x0 + offset)
            y1 = tl["intercept"] + tl["slope"] * (x1 + offset)
            dir_en = _CHART_TL_DIR_EN.get(tl["direction"], "TL")
            lbl = f"{'Sup' if role == 'support' else 'Res'} TL ({dir_en}, {tl['touches']}t)"
            ax.plot([x0, x1], [y0, y1], color=col, linestyle="-.", linewidth=1.6, zorder=4, label=lbl)

    if risk_plan:
        ax.axhline(risk_plan["reference_entry"], color="#eab308", linestyle=":", linewidth=1.4)
        ax.text(1, risk_plan["reference_entry"], f"ENTRY {risk_plan['reference_entry']:.6g}", color="#fde047", fontsize=8, va="bottom")
        ax.axhline(risk_plan["stop_loss"], color="#ef4444", linestyle="--", linewidth=1.4)
        ax.text(1, risk_plan["stop_loss"], f"SL {risk_plan['stop_loss']:.6g}", color="#fca5a5", fontsize=8, va="bottom")
        for idx_t, t_val in enumerate(risk_plan["targets"], 1):
            ax.axhline(t_val, color="#10b981", linestyle="--", linewidth=1.1, alpha=0.85)
            ax.text(1, t_val, f"T{idx_t} {t_val:.6g}", color="#6ee7b7", fontsize=8, va="bottom")

    ax.set_xlim(-1, n + 14)
    ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold", loc="left", pad=6)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")


def render_chart_png(
    display_name: str,
    market: str,
    score_info: Dict[str, Any],
    tf4h: Dict[str, Any],
    tf1h: Dict[str, Any],
    risk_plan: Dict[str, Any],
) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in display_name)
    out_path = CHARTS_DIR / f"{market}_{safe_name}_{int(time.time())}.png"

    fig = plt.figure(figsize=(14, 8.5), facecolor="#020617")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.26)

    ax1h = fig.add_subplot(gs[0, 0])
    ax4h = fig.add_subplot(gs[1, 0])

    setup_en = _CHART_SETUP_EN.get(score_info["setup_type"], "Bullish Setup")
    t1h_en = _CHART_TREND_EN.get(tf1h["trend"], "RANGE")
    t4h_en = _CHART_TREND_EN.get(tf4h["trend"], "RANGE")
    _plot_timeframe_panel(ax1h, tf1h, f"{display_name} ({market}) | 1h Execution ({t1h_en}) | Technical confluence {score_info['score']}/100 ({score_info['quality_label']}) | {setup_en}", risk_plan)
    _plot_timeframe_panel(ax4h, tf4h, f"4h Macro Structure | Trend: {t4h_en} | RSI: {tf4h['rsi14']}")
    for ax in (ax1h, ax4h):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper left", fontsize=7.5, facecolor="#020617", edgecolor="#334155", labelcolor="#e2e8f0", framealpha=0.85)

    fig.suptitle(
        f"Binance {market} - {display_name} | 4h & 1h Technical Confluence (heuristic score)",
        color="#f1f5f9",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# =========================
# 5. Gemini (قراءة الشارت والتلخيص) + Telegram
# =========================
def analyze_with_gemini(candidate_payload: Dict[str, Any], chart_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    if not GEMINI_API_KEY:
        return None
    system_prompt = (
        "أنت مساعد تحليل فني. اقرأ صورة 1h و4h والبيانات المرفقة، ولخّص السياق والمخاطر بإيجاز في سطرين. "
        "لا تغيّر قرار الإشارة، ولا تعتبر درجة التوافق احتمال ربح، ولا تخترع أسعار دخول أو وقف أو أهداف. "
        "أعد JSON فقط بالشكل: {\"summary_ar\": \"قراءة مختصرة للشارت والمخاطر في سطرين\"}.\n"
    )
    compact_payload = {
        "symbol": candidate_payload["display_name"],
        "market": candidate_payload["market"],
        "score": candidate_payload["score_info"]["score"],
        "quality_label": candidate_payload["score_info"]["quality_label"],
        "matched_factors": f"{candidate_payload['score_info']['matched_factors_count']}/{candidate_payload['score_info']['total_factors_count']}",
        "top_factors": candidate_payload["score_info"].get("top_factors", []),
        "setup_type": candidate_payload["score_info"]["setup_type"],
        "risk_plan": candidate_payload["risk_plan"],
        "trends": {k: candidate_payload["timeframes"][k]["trend"] for k in ("4h", "1h")},
        "price_actions": {k: candidate_payload["timeframes"][k]["price_action"]["classification"] for k in ("4h", "1h")},
    }
    parts: List[Dict[str, Any]] = [{"text": f"{system_prompt}\n{json.dumps(compact_payload, ensure_ascii=False)}"}]
    if chart_path and chart_path.exists():
        img_b64 = base64.b64encode(chart_path.read_bytes()).decode("ascii")
        parts.append({"inline_data": {"mime_type": "image/png", "data": img_b64}})

    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    candidates_models = []
    for m in (GEMINI_MODEL, "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"):
        if m and m not in candidates_models:
            candidates_models.append(m)
    last_err: Optional[Exception] = None
    for model_id in candidates_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        try:
            resp = requests.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=body, timeout=30)
            resp.raise_for_status()
            candidates_out = resp.json().get("candidates") or []
            if not candidates_out or not isinstance(candidates_out[0], dict):
                raise ValueError("Gemini returned no candidates")
            parts_out = candidates_out[0].get("content", {}).get("parts") or []
            out_text = next((part.get("text") for part in parts_out if isinstance(part.get("text"), str)), "")
            parsed = json.loads(out_text)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("summary_ar"), str):
                raise ValueError("Gemini returned an unexpected JSON shape")
            parsed["summary_ar"] = parsed["summary_ar"].strip()[:400]
            return parsed
        except Exception as exc:
            last_err = exc
    if last_err:
        raise last_err
    return None


def should_suppress_alert(state: Dict[str, Any], key: str, setup_type: str, price: float) -> bool:
    prev = state.get(key)
    if not isinstance(prev, dict):
        return False
    try:
        prev_timestamp = float(prev.get("timestamp", 0))
        prev_price = float(prev.get("price", price))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(prev_timestamp) or not math.isfinite(prev_price):
        return False
    elapsed_min = (time.time() - prev_timestamp) / 60.0
    prev_setup = prev.get("setup_type")
    price_diff_pct = abs(price - prev_price) / prev_price * 100.0 if prev_price else 0.0
    return elapsed_min < COOLDOWN_MINUTES and prev_setup == setup_type and price_diff_pct < SIGNIFICANT_PRICE_CHANGE_PCT


def _format_tf_sr(tf: Dict[str, Any]) -> str:
    sup = tf.get("nearest_support")
    res = tf.get("nearest_resistance")
    s_txt = f"{sup['level']} ({sup['touches']}x)" if sup else "-"
    r_txt = f"{res['level']} ({res['touches']}x)" if res else "-"
    return f"دعم {s_txt} | مقاومة {r_txt}"


def send_telegram_alert(
    display_name: str,
    market: str,
    liquidity: Dict[str, Any],
    score_info: Dict[str, Any],
    tf4h: Dict[str, Any],
    tf1h: Dict[str, Any],
    risk_plan: Dict[str, Any],
    summary_ar: str,
    chart_path: Path,
) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"Telegram not configured: {display_name} | chart: {chart_path}")
        return False

    targets_lines = "\n".join(
        f"  T{i}: {t} (R:R {rr}:1)" for i, (t, rr) in enumerate(zip(risk_plan["targets"], risk_plan["rr_ratios"]), 1)
    )
    top_strats = "\n".join(f"  • {html.escape(s)}" for s in score_info.get("top_factors", []))
    full_msg = "\n".join([
        f"<b>إشارة شراء فنية (4h/1h): {html.escape(display_name)} ({html.escape(market)})</b>",
        f"<b>قوة التوافق الفني:</b> {score_info['score']}/100 ({score_info['quality_label']}) — ليست نسبة نجاح أو ضمان ربح",
        f"<b>العوامل الفنية المتحققة:</b> {score_info['matched_factors_count']}/{score_info['total_factors_count']}",
        f"<b>أبرز العوامل:</b>\n{top_strats}",
        f"<b>الإعداد:</b> {html.escape(score_info['setup_type'])}",
        f"<b>الاتجاه:</b> 4h={tf4h['trend']} | 1h={tf1h['trend']}",
        f"<b>المستويات 4h:</b> {_format_tf_sr(tf4h)}",
        f"<b>المستويات 1h:</b> {_format_tf_sr(tf1h)}",
        f"<b>منطقة الدخول:</b> {risk_plan['entry_low']} - {risk_plan['entry_high']}",
        f"<b>وقف الخسارة:</b> {risk_plan['stop_loss']}",
        f"<b>الأهداف:</b>\n{targets_lines}",
        f"<b>السيولة:</b> ${liquidity['volume_24h_usd']:,.0f} | سبريد {liquidity['spread_pct']}%",
        f"<b>قراءة الشارت (Gemini):</b> {html.escape(summary_ar)}",
    ])

    try:
        photo_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        short_caption = (
            f"<b>{html.escape(display_name)} ({html.escape(market)}) | توافق فني {score_info['score']}/100</b>\n"
            f"دخول {risk_plan['entry_low']}–{risk_plan['entry_high']} | وقف {risk_plan['stop_loss']} | هدف أول {risk_plan['targets'][0]}\n"
            "النقاط الفنية ليست احتمال ربح أو ضمانًا."
        )
        caption = full_msg if len(full_msg) <= 1000 else short_caption
        with chart_path.open("rb") as img_f:
            resp = requests.post(
                photo_url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                files={"photo": img_f},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            telegram_result = resp.json()
            if not isinstance(telegram_result, dict) or telegram_result.get("ok") is not True:
                raise RuntimeError(f"Telegram rejected photo: {str(telegram_result)[:240]}")

        if len(full_msg) > 1000:
            safe_msg = full_msg if len(full_msg) <= 4000 else full_msg[:3980] + "\n..."
            msg_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            try:
                resp2 = requests.post(
                    msg_url,
                    json={"chat_id": TELEGRAM_CHAT_ID, "text": safe_msg, "parse_mode": "HTML"},
                    timeout=REQUEST_TIMEOUT,
                )
                resp2.raise_for_status()
                telegram_result = resp2.json()
                if not isinstance(telegram_result, dict) or telegram_result.get("ok") is not True:
                    raise RuntimeError(f"Telegram rejected message: {str(telegram_result)[:240]}")
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                # The photo caption already contains the essential risk plan; don't resend it next scan.
                print(f"Telegram details text failed after photo was delivered: {str(exc)[:180]}")
    except (requests.RequestException, RuntimeError, ValueError) as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = f" (HTTP {exc.response.status_code}: {exc.response.text[:180]})"
        raise RuntimeError(f"Telegram delivery failed{detail}") from None
    return True


# =========================
# 6. التشغيل الدوري والـ Backtesting (4h و 1h فقط)
# =========================
def run_scan_once() -> None:
    print(f"[{datetime.now(timezone.utc).isoformat()}] Scanning Spot + Alpha (4h/1h technical-confluence signals)...")
    state = load_state()

    spot_symbols = fetch_spot_usdt_symbols()
    alpha_symbols = fetch_alpha_usdt_symbols()
    print(f"Liquid Spot: {len(spot_symbols)} | Liquid Alpha: {len(alpha_symbols)}")

    combined = spot_symbols[:70] + alpha_symbols[:40]
    scored_candidates = []

    for item in combined:
        market = item["market"]
        symbol = item["symbol"]
        state_key = f"{market}:{symbol}"
        try:
            depth_info = check_spread_and_depth(market, symbol)
            if not depth_info:
                continue

            tf4h = analyze_timeframe(fetch_klines(market, symbol, "4h", 240), "4h")
            tf1h = analyze_timeframe(fetch_klines(market, symbol, "1h", 240), "1h")

            score_info = score_setup(tf4h, tf1h, depth_info)
            if not score_info:
                continue

            risk_plan = build_risk_plan_with_resistances(tf4h, tf1h)
            if not risk_plan:
                continue

            if should_suppress_alert(state, state_key, score_info["setup_type"], item["price"]):
                continue

            scored_candidates.append({
                "market": market,
                "symbol": symbol,
                "display_name": item["display_name"],
                "state_key": state_key,
                "price": item["price"],
                "score_info": score_info,
                "risk_plan": risk_plan,
                "liquidity": {"volume_24h_usd": round(item["volume_24h_usd"], 2), **depth_info},
                "timeframes": {"4h": tf4h, "1h": tf1h},
            })
        except Exception as e:
            print(f"Skip {state_key}: {e}")

    scored_candidates.sort(key=lambda c: c["score_info"]["score"], reverse=True)
    top_candidates = scored_candidates[:max(0, MAX_ALERTS_PER_SCAN)]
    print(f"Qualified candidates: {len(scored_candidates)} | sending up to {len(top_candidates)} alerts (score >= {MIN_SCORE_TO_ALERT}/100)")

    for alert_index, cand in enumerate(top_candidates):
        try:
            chart_path = render_chart_png(
                cand["display_name"],
                cand["market"],
                cand["score_info"],
                cand["timeframes"]["4h"],
                cand["timeframes"]["1h"],
                cand["risk_plan"],
            )
            gemini_res = {}
            if GEMINI_API_KEY and alert_index < max(0, MAX_CANDIDATES_FOR_GEMINI):
                try:
                    gemini_res = analyze_with_gemini(cand, chart_path=chart_path) or {}
                except Exception as e:
                    print(f"Gemini vision summary unavailable for {cand['display_name']}: {e}")

            summary_ar = gemini_res.get("summary_ar") or "إشارة مبنية على توافق عوامل فنية وسيولة. الدرجة ليست احتمال ربح، وتبقى إدارة المخاطر ضرورية."
            sent = send_telegram_alert(
                cand["display_name"],
                cand["market"],
                cand["liquidity"],
                cand["score_info"],
                cand["timeframes"]["4h"],
                cand["timeframes"]["1h"],
                cand["risk_plan"],
                summary_ar,
                chart_path,
            )
            if sent:
                state[cand["state_key"]] = {
                    "timestamp": time.time(),
                    "setup_type": cand["score_info"]["setup_type"],
                    "price": cand["price"],
                }
                print(f"Alert + chart sent: {cand['display_name']} (technical confluence {cand['score_info']['score']}/100)")
            time.sleep(3)
        except Exception as e:
            print(f"Alert error for {cand['display_name']}: {e}")

    save_state(state)
    print("Done.")


def _summarize_trades(trades: List[float]) -> Dict[str, Any]:
    if not trades:
        return {"trades": 0, "win_rate_pct": 0.0, "total_return_pct": 0.0, "max_drawdown_pct": 0.0, "profit_factor": 0.0}
    equity, peak, max_dd = 1.0, 1.0, 0.0
    wins, gross_win, gross_loss = 0, 0.0, 0.0
    for r in trades:
        if r > 0:
            wins += 1
            gross_win += r
        else:
            gross_loss += abs(r)
        equity *= (1.0 + r)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 99.0
    return {
        "trades": len(trades),
        "win_rate_pct": round((wins / len(trades)) * 100.0, 2),
        "total_return_pct": round((equity - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "profit_factor": pf,
    }


def run_backtest(
    candles_1h: List[Dict[str, float]],
    candles_4h: List[Dict[str, float]],
    fee_pct: float = 0.001,
    slippage_pct: float = 0.0005,
) -> Dict[str, Any]:
    if fee_pct < 0 or slippage_pct < 0:
        raise ValueError("fee_pct and slippage_pct must be non-negative")
    empty = _summarize_trades([])
    if len(candles_1h) < 300 or len(candles_4h) < 240:
        return {
            "overall": empty, "in_sample": empty, "out_of_sample": empty,
            "note": "Insufficient candles: need at least 300 hourly and 240 four-hour candles for warm-up.",
        }

    # Same 240-candle lookback used in live scans. No order-book snapshots exist in this test.
    four_hour_close_times = [c["open_time"] + 4 * 60 * 60_000 for c in candles_4h]
    warmup_idx = None
    from bisect import bisect_right
    for idx in range(239, len(candles_1h) - 1):
        t_now = candles_1h[idx]["open_time"] + 60 * 60_000
        if bisect_right(four_hour_close_times, t_now) >= 240:
            warmup_idx = idx
            break
    if warmup_idx is None or warmup_idx >= len(candles_1h) - 2:
        return {
            "overall": empty, "in_sample": empty, "out_of_sample": empty,
            "note": "Insufficient aligned history after EMA warm-up.",
        }

    available_bars = len(candles_1h) - warmup_idx - 1
    split_idx = min(len(candles_1h) - 1, warmup_idx + max(1, int(available_bars * 0.65)))
    split_time_ms = candles_1h[split_idx]["open_time"]
    train_trades: List[float] = []
    test_trades: List[float] = []
    i = warmup_idx

    while i < len(candles_1h) - 2:
        t_now = candles_1h[i]["open_time"] + 60 * 60_000
        closed_4h = bisect_right(four_hour_close_times, t_now)
        sub4h = candles_4h[max(0, closed_4h - 240):closed_4h]
        sub1h = candles_1h[max(0, i - 239):i + 1]
        if len(sub1h) < 240 or len(sub4h) < 240:
            i += 1
            continue

        tf4h = analyze_timeframe(sub4h, "4h")
        tf1h = analyze_timeframe(sub1h, "1h")
        # Liquidity is unavailable historically; the score is normalized over observable technical factors only.
        score_info = score_setup(tf4h, tf1h, None)
        if not score_info:
            i += 1
            continue
        plan = build_risk_plan_with_resistances(tf4h, tf1h)
        if not plan:
            i += 1
            continue

        entry_idx = i + 1
        entry_price = candles_1h[entry_idx]["open"] * (1.0 + slippage_pct)
        active_stop = plan["stop_loss"]
        targets = plan["targets"]
        if not (plan["entry_low"] <= entry_price <= plan["entry_high"]):
            i += 1
            continue
        if entry_price <= active_stop or entry_price >= targets[0]:
            i += 1
            continue
        if (targets[1] - entry_price) / (entry_price - active_stop) < MIN_RR_RATIO:
            i += 1
            continue

        is_train = entry_idx < split_idx
        window_end = min(i + 31, len(candles_1h))
        if is_train:
            window_end = min(window_end, split_idx)  # No training trade is allowed to cross the OOS boundary.
        if window_end <= entry_idx:
            i += 1
            continue

        exit_idx = window_end - 1
        remaining = 1.0
        leg_weight = 1.0 / len(targets)
        gross_ret = 0.0
        next_target = 0
        stopped = False

        for j in range(entry_idx, window_end):
            bar = candles_1h[j]
            # Conservative OHLC assumption: if stop and target can both be hit, stop is considered first.
            if bar["low"] <= active_stop:
                stop_fill = min(active_stop, bar["open"]) * (1.0 - slippage_pct)
                gross_ret += remaining * ((stop_fill - entry_price) / entry_price)
                remaining = 0.0
                exit_idx = j
                stopped = True
                break

            while next_target < len(targets) and bar["high"] >= targets[next_target]:
                target_fill = max(targets[next_target], bar["open"]) * (1.0 - slippage_pct)
                weight = remaining if next_target == len(targets) - 1 else min(leg_weight, remaining)
                gross_ret += weight * ((target_fill - entry_price) / entry_price)
                remaining -= weight
                if next_target == 0:
                    active_stop = max(active_stop, entry_price * (1.0 + 2.0 * fee_pct))
                next_target += 1
                # If TP1 moved the stop and the same candle also crossed it, conservatively exit the remainder.
                if remaining > 1e-9 and bar["low"] <= active_stop:
                    stop_fill = min(active_stop, bar["open"]) * (1.0 - slippage_pct)
                    gross_ret += remaining * ((stop_fill - entry_price) / entry_price)
                    remaining = 0.0
                    exit_idx = j
                    stopped = True
                    break
            if stopped or remaining <= 1e-9:
                exit_idx = j
                break

        if remaining > 1e-9:
            timeout_fill = candles_1h[exit_idx]["close"] * (1.0 - slippage_pct)
            gross_ret += remaining * ((timeout_fill - entry_price) / entry_price)

        net_ret = gross_ret - (2.0 * fee_pct)
        (train_trades if is_train else test_trades).append(net_ret)
        i = exit_idx + 1

    all_trades = train_trades + test_trades
    return {
        "overall": _summarize_trades(all_trades),
        "in_sample": _summarize_trades(train_trades),
        "out_of_sample": _summarize_trades(test_trades),
        "split_time_utc": datetime.fromtimestamp(split_time_ms / 1000.0, tz=timezone.utc).isoformat(),
        "warmup_candles_1h": warmup_idx,
        "technical_score_only_in_backtest": True,
        "liquidity_note": "Historical order-book data is unavailable; backtest excludes liquidity points, normalizing over technical factors.",
        "same_candle_policy": "Conservative: stop first; after TP1, test the moved stop within the same candle.",
        "fee_per_side_pct": fee_pct * 100.0,
        "slippage_per_side_pct": slippage_pct * 100.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", action="store_true", help="فحص مستمر كل 15 دقيقة وإرسال التنبيهات الفنية")
    parser.add_argument("--backtest", type=str, default="", help="تشغيل اختبار تاريخي لعملة مثل BTCUSDT")
    args = parser.parse_args()

    if args.backtest:
        sym = args.backtest.upper()
        c1h = fetch_klines_paginated("Spot", sym, "1h", 2400)
        c4h = fetch_klines_paginated("Spot", sym, "4h", 1200)
        stats = run_backtest(c1h, c4h)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    elif args.loop:
        while True:
            try:
                run_scan_once()
            except Exception as exc:
                print(f"Loop error: {exc}")
            time.sleep(15 * 60)
    else:
        run_scan_once()
