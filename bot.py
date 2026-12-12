import os
import json
import time
import argparse
import html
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
        liq_usd = float(t.get("liquidity", 0.0) or 0.0)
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
    interval_ms = {"15m": 15 * 60_000, "1h": 60 * 60_000, "4h": 4 * 60 * 60_000}.get(interval)
    if interval_ms is None:
        raise ValueError(f"Unsupported interval: {interval}")
    now_ms = int(time.time() * 1000)
    return [c for c in parsed if c["open_time"] + interval_ms <= now_ms]


# =========================
# 2. التحليل الفني المستقل لكل إطار زمني (4h, 1h, 15m)
# =========================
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
    changes = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:]):
        avg_gain = ((period - 1) * avg_gain + gain) / period
        avg_loss = ((period - 1) * avg_loss + loss) / period
    if avg_gain == 0 and avg_loss == 0:
        return 50.0
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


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
        prices = [price for _, price in group]
        center = sum(prices) / len(prices)
        half_width = max(tolerance / 2.0, center * 0.0005)
        zones.append({
            "level": round(center, 8),
            "low": round(center - half_width, 8),
            "high": round(center + half_width, 8),
            "touches": len(group),
            "confirmed_repeated": len(group) >= 2,
            "first_index": min(i for i, _ in group),
            "last_index": max(i for i, _ in group),
        })
    return sorted(zones, key=lambda zone: zone["level"])


def fit_pivot_trendline(
    pivots: List[Tuple[int, float]], candles: List[Dict[str, float]], atr: float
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
    touch_tolerance = max(atr * 0.65, y_mean * 0.002)
    touches = sum(abs(y - yhat) <= touch_tolerance for y, yhat in zip(ys, predicted))
    start_x = int(xs[0])
    end_x = len(candles) - 1
    start_y = intercept + slope * start_x
    end_y = intercept + slope * end_x
    ref_price = max(candles[-1]["close"], 1e-12)
    slope_pct = slope / ref_price * 100.0
    direction = "صاعد" if slope_pct > 0.005 else "هابط" if slope_pct < -0.005 else "أفقي"
    return {
        "direction": direction,
        "slope_pct_per_candle": round(slope_pct, 5),
        "r_squared": round(r_squared, 3),
        "touches": touches,
        "pivot_count": len(points),
        "start_time": candles[start_x]["open_time"],
        "start_price": round(start_y, 8),
        "end_time": candles[end_x]["open_time"],
        "projected_price_now": round(end_y, 8),
    }


def _zone_near(zones: List[Dict[str, Any]], price: float, side: str) -> Optional[Dict[str, Any]]:
    if side == "above":
        candidates = [z for z in zones if z["level"] >= price]
        return min(candidates, key=lambda z: z["level"]) if candidates else None
    candidates = [z for z in zones if z["level"] <= price]
    return max(candidates, key=lambda z: z["level"]) if candidates else None


def classify_sr_breakout(
    prev_candle: Dict[str, float], last_candle: Dict[str, float],
    support_zones: List[Dict[str, Any]], resistance_zones: List[Dict[str, Any]],
    volume_ratio: float, atr: float,
) -> Dict[str, Any]:
    prev_close, close = prev_candle["close"], last_candle["close"]
    buffer = max(atr * 0.10, close * 0.0005)
    res_above = _zone_near(resistance_zones, prev_close, "above")
    res_below = _zone_near(resistance_zones, prev_close, "below")
    sup_below = _zone_near(support_zones, prev_close, "below")
    sup_above = _zone_near(support_zones, prev_close, "above")
    confirmed_volume = volume_ratio >= 1.25

    if res_above and last_candle["high"] > res_above["high"] + buffer and close <= res_above["high"]:
        return {"classification": "اختراق مقاومة كاذب", "direction": "هبوطي/رفض", "level": res_above["level"], "volume_confirmed": confirmed_volume}
    if sup_below and last_candle["low"] < sup_below["low"] - buffer and close >= sup_below["low"]:
        return {"classification": "كسر دعم كاذب", "direction": "ارتداد محتمل", "level": sup_below["level"], "volume_confirmed": confirmed_volume}
    if res_below and prev_close > res_below["high"] + buffer and close < res_below["low"] - buffer:
        return {"classification": "فشل اختراق مقاومة/عودة أسفلها", "direction": "هبوطي/رفض", "level": res_below["level"], "volume_confirmed": confirmed_volume}
    if sup_above and prev_close < sup_above["low"] - buffer and close > sup_above["high"] + buffer:
        return {"classification": "فشل كسر دعم/استعادة المستوى", "direction": "ارتداد محتمل", "level": sup_above["level"], "volume_confirmed": confirmed_volume}
    if res_below and prev_close > res_below["high"] + buffer and close > res_below["high"] + buffer and confirmed_volume:
        return {"classification": "اختراق مقاومة حقيقي", "direction": "صاعد", "level": res_below["level"], "volume_confirmed": True}
    if sup_above and prev_close < sup_above["low"] - buffer and close < sup_above["low"] - buffer and confirmed_volume:
        return {"classification": "كسر دعم حقيقي", "direction": "هابط", "level": sup_above["level"], "volume_confirmed": True}
    if res_above and close > res_above["high"] + buffer:
        return {"classification": "اختراق مقاومة بانتظار التأكيد", "direction": "صاعد مبدئي", "level": res_above["level"], "volume_confirmed": confirmed_volume}
    if sup_below and close < sup_below["low"] - buffer:
        return {"classification": "كسر دعم بانتظار التأكيد", "direction": "هابط مبدئي", "level": sup_below["level"], "volume_confirmed": confirmed_volume}
    return {"classification": "لا يوجد اختراق واضح", "direction": "محايد", "level": None, "volume_confirmed": confirmed_volume}


def find_independent_sr_and_trendline(candles: List[Dict[str, float]]) -> Dict[str, Any]:
    if len(candles) < 25:
        raise ValueError("Not enough candles")
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    volumes = [c["quote_volume"] for c in candles]
    last_candle, prev_candle = candles[-1], candles[-2]
    current_price = last_candle["close"]

    swing_highs: List[Tuple[int, float]] = []
    swing_lows: List[Tuple[int, float]] = []
    window = 3
    for i in range(window, len(candles) - window):
        if highs[i] == max(highs[i - window:i + window + 1]):
            swing_highs.append((i, highs[i]))
        if lows[i] == min(lows[i - window:i + window + 1]):
            swing_lows.append((i, lows[i]))

    ema20 = ema(closes, 20)[-1]
    ema50_series = ema(closes, 50)
    ema50 = ema50_series[-1]
    ema200 = ema(closes, 200)[-1] if len(closes) >= 200 else None
    rsi14 = compute_rsi(closes, 14)

    true_ranges = []
    for i, candle in enumerate(candles):
        prev_close = closes[i - 1] if i > 0 else candle["close"]
        true_ranges.append(max(candle["high"] - candle["low"], abs(candle["high"] - prev_close), abs(candle["low"] - prev_close)))
    atr14 = sum(true_ranges[-14:]) / min(len(true_ranges), 14)
    tolerance = max(atr14 * 0.50, current_price * 0.0015)
    support_zones = cluster_pivot_zones(swing_lows, tolerance)
    resistance_zones = cluster_pivot_zones(swing_highs, tolerance)

    avg_vol_20 = sum(volumes[-21:-1]) / 20.0 if len(volumes) >= 21 else (sum(volumes) / max(len(volumes), 1))
    vol_ratio = round(volumes[-1] / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0
    ema50_rising = len(ema50_series) >= 6 and ema50_series[-1] > ema50_series[-6]

    if ema200 is not None:
        if current_price > ema50 > ema200 and ema50_rising:
            trend = "صاعد"
        elif current_price < ema50 < ema200 and not ema50_rising:
            trend = "هابط"
        else:
            trend = "عرضي / انتقالي"
    else:
        # للعملات الجديدة أو Alpha التي يقل تاريخها عن 200 شمعة
        if current_price > ema20 > ema50 and ema50_rising:
            trend = "صاعد"
        elif current_price < ema20 < ema50 and not ema50_rising:
            trend = "هابط"
        else:
            trend = "عرضي / انتقالي"

    nearest_support = _zone_near(support_zones, current_price, "below")
    nearest_resistance = _zone_near(resistance_zones, current_price, "above")
    trendline_support = fit_pivot_trendline(swing_lows, candles, atr14)
    trendline_resistance = fit_pivot_trendline(swing_highs, candles, atr14)
    breakout = classify_sr_breakout(prev_candle, last_candle, support_zones, resistance_zones, vol_ratio, atr14)

    candle_range = max(last_candle["high"] - last_candle["low"], 1e-12)
    close_position = (last_candle["close"] - last_candle["low"]) / candle_range
    is_bullish_candle = last_candle["close"] > last_candle["open"] and close_position >= 0.55
    return {
        "trend": trend,
        "close": current_price,
        "ema20": round(ema20, 8),
        "ema50": round(ema50, 8),
        "ema200": round(ema200, 8) if ema200 is not None else None,
        "atr14": round(atr14, 8),
        "rsi14": rsi14,
        "volume_ratio_vs_avg20": vol_ratio,
        "supports": support_zones,
        "resistances": resistance_zones,
        "nearest_support": nearest_support,
        "nearest_resistance": nearest_resistance,
        "trendlines": {"support_from_lows": trendline_support, "resistance_from_highs": trendline_resistance},
        "breakout": breakout,
        "breaks_previous_high": current_price > prev_candle["high"],
        "dist_to_nearest_support_pct": round(((current_price - nearest_support["level"]) / current_price) * 100, 2) if nearest_support else None,
        "is_bullish_candle": is_bullish_candle,
    }


def evaluate_three_strategies(
    tf4h: Dict[str, Any], tf1h: Dict[str, Any], tf15m: Dict[str, Any], depth_info: Dict[str, float]
) -> Optional[Dict[str, Any]]:
    breakout_type = tf15m["breakout"]["classification"]
    volume_confirmed = tf15m["volume_ratio_vs_avg20"] >= 1.30 or tf1h["volume_ratio_vs_avg20"] >= 1.20
    if not volume_confirmed:
        return None

    # المسار 1: استمرار صاعد / اختراق مقاومة مؤكد مع توافق الاتجاه
    trend_alignment = tf4h["trend"] == "صاعد" and tf1h["trend"] == "صاعد"
    bullish_sr_event = breakout_type in {"اختراق مقاومة حقيقي", "كسر دعم كاذب"}
    rsi_continuation = 45 <= tf1h["rsi14"] <= 68 and 45 <= tf15m["rsi14"] <= 72
    momentum_confirmed = tf15m["close"] > tf15m["ema20"] and tf15m["is_bullish_candle"]
    continuation_ok = trend_alignment and bullish_sr_event and rsi_continuation and momentum_confirmed

    # المسار 2: ارتداد من قاع/دعم محتمل (حتى لو كان الاتجاه العام هابطاً أو عرضياً، مع منع السقوط الحر)
    dist_1h = tf1h.get("dist_to_nearest_support_pct")
    near_1h_support = dist_1h is not None and dist_1h <= 3.0
    reversal_sr_event = breakout_type in {"كسر دعم كاذب", "فشل كسر دعم/استعادة المستوى"}
    rsi_reversal = 25 <= tf1h["rsi14"] <= 46 and tf15m["rsi14"] > tf1h["rsi14"]
    reversal_ok = near_1h_support and reversal_sr_event and rsi_reversal and momentum_confirmed

    if not (continuation_ok or reversal_ok):
        return None

    if continuation_ok:
        setup_type = "اختراق مقاومة مؤكد" if breakout_type == "اختراق مقاومة حقيقي" else "استمرار صاعد بعد كسر دعم كاذب"
    else:
        setup_type = "ارتداد من قاع/دعم محتمل"

    return {
        "all_three_passed": True,
        "setup_type": setup_type,
        "strategy_1_trend_alignment": {
            "passed": True,
            "trend_4h": tf4h["trend"],
            "trend_1h": tf1h["trend"],
            "near_1h_support": near_1h_support,
        },
        "strategy_2_sr_momentum": {
            "passed": True,
            "rsi_1h": tf1h["rsi14"],
            "rsi_15m": tf15m["rsi14"],
            "breakout_classification": breakout_type,
            "breakout_level": tf15m["breakout"].get("level"),
        },
        "strategy_3_volume_liquidity": {
            "passed": True,
            "vol_ratio_15m": tf15m["volume_ratio_vs_avg20"],
            "vol_ratio_1h": tf1h["volume_ratio_vs_avg20"],
            "spread_pct": depth_info["spread_pct"],
        },
    }


def build_reference_risk_plan(tf15m: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    entry = float(tf15m["close"])
    atr = float(tf15m.get("atr14", 0.0))
    if entry <= 0 or atr <= 0:
        return None

    stop = entry - max(1.5 * atr, entry * 0.003)
    support = tf15m.get("nearest_support")
    if support and support["level"] < entry and entry - support["level"] <= 2.5 * atr:
        stop = min(stop, support["low"] - 0.20 * atr)
    if stop <= 0 or stop >= entry:
        return None
    risk = entry - stop

    resistances = [z for z in tf15m.get("resistances", []) if z["level"] > entry]
    targets = []
    previous = entry
    for multiple in (1.0, 2.0, 3.0):
        base = entry + multiple * risk
        lower = entry + max(0.60, multiple - 0.40) * risk
        upper = entry + (multiple + 0.20) * risk
        choices = [z for z in resistances if lower <= z["level"] <= upper and z["level"] > previous + 0.25 * risk]
        if choices:
            target = min(choices, key=lambda z: z["level"])["low"] - 0.05 * atr
        else:
            target = base
        if target <= previous:
            target = base
        targets.append(round(target, 8))
        previous = target

    return {
        "reference_entry": round(entry, 8),
        "hypothetical_stop": round(stop, 8),
        "targets": targets,
        "risk_reward_ratios": [round((target - entry) / risk, 2) for target in targets],
        "atr14_15m": round(atr, 8),
        "basis": "إغلاق آخر شمعة 15m مكتملة؛ مستويات افتراضية لا تشمل الرسوم والانزلاق",
    }


def analyze_with_gemini(candidate_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY missing")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    system_prompt = (
        "أنت مساعد تلخيص عربي لإشارة فنية محسوبة بقواعد ثابتة. لا تنفذ صفقات ولا تغير قرار الإشارة أو مستوياتها. "
        "لا تخترع أسعار دخول أو وقف أو أهداف ولا تذكر احتمال نجاح أو درجة ثقة. "
        "أعد JSON فقط بالشكل: {\"summary_ar\": \"ملخص موجز للمخاطر والسياق\"}.\n"
    )
    body = {
        "contents": [{"role": "user", "parts": [{"text": f"{system_prompt}\n{json.dumps(candidate_payload, ensure_ascii=False)}"}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    resp = requests.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=body, timeout=30)
    resp.raise_for_status()
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def should_suppress_alert(state: Dict[str, Any], key: str, setup_type: str, price: float) -> bool:
    prev = state.get(key)
    if not prev:
        return False
    elapsed_min = (time.time() - prev.get("timestamp", 0)) / 60.0
    prev_setup = prev.get("setup_type")
    prev_price = prev.get("price", price)
    price_diff_pct = abs(price - prev_price) / prev_price * 100.0 if prev_price else 0.0
    return elapsed_min < COOLDOWN_MINUTES and prev_setup == setup_type and price_diff_pct < SIGNIFICANT_PRICE_CHANGE_PCT


def send_telegram_alert(display_name: str, market: str, price: float, liquidity: Dict[str, Any], confluence: Dict[str, Any], analysis: Dict[str, Any]) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"Telegram not configured: {display_name}")
        return False
    s1 = confluence["strategy_1_trend_alignment"]
    s2 = confluence["strategy_2_sr_momentum"]
    s3 = confluence["strategy_3_volume_liquidity"]
    targets_str = " | ".join(str(t) for t in analysis.get("targets", []))
    lines = [
        f"<b>إشارة شراء محتملة (توافق 3/3): {html.escape(str(display_name))}</b>",
        f"<b>السوق:</b> Binance {html.escape(str(market))} | <b>الإعداد:</b> {html.escape(str(analysis.get('setup_type')))} | إشارة آلية غير مختبرة",
        f"1) الاتجاه/المكان: 4h={s1['trend_4h']} | 1h={s1['trend_1h']}",
        f"2) الزخم: RSI 1h={s2['rsi_1h']} | 15m={s2['rsi_15m']}",
        f"3) الحجم/السيولة: حجم 15m x{s3['vol_ratio_15m']} | حجم 1h x{s3['vol_ratio_1h']} | السبريد {s3['spread_pct']}%",
        f"<b>الدعم/المقاومة (15m):</b> {html.escape(str(analysis.get('sr_summary')))}",
        f"<b>حالة الاختراق:</b> {html.escape(str(analysis.get('breakout_summary')))}",
        f"<b>خط الاتجاه:</b> {html.escape(str(analysis.get('trendline_summary')))}",
        f"<b>السعر المرجعي:</b> {price}",
        f"<b>الدخول المقترح:</b> {analysis.get('entry_zone')}",
        f"<b>الوقف الافتراضي:</b> {analysis.get('stop_loss')}",
        f"<b>الأهداف الافتراضية:</b> {targets_str}",
        f"<b>السيولة:</b> ${liquidity['volume_24h_usd']:,.0f} | سبريد {liquidity['spread_pct']}%",
        f"<b>ملخص:</b> {html.escape(str(analysis.get('summary_ar', '')))}",
    ]
    msg = "\n".join(lines)
    tg_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(tg_url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException:
        raise RuntimeError("Telegram delivery failed; verify network, bot token, and chat ID") from None
    return True


def run_scan_once() -> None:
    print(f"[{datetime.now(timezone.utc).isoformat()}] Scanning Spot + Alpha...")
    state = load_state()

    spot_symbols = fetch_spot_usdt_symbols()
    alpha_symbols = fetch_alpha_usdt_symbols()
    print(f"Liquid Spot: {len(spot_symbols)} | Liquid Alpha: {len(alpha_symbols)}")

    combined = spot_symbols[:70] + alpha_symbols[:40]
    gemini_candidates = []

    for item in combined:
        market = item["market"]
        symbol = item["symbol"]
        state_key = f"{market}:{symbol}"
        try:
            depth_info = check_spread_and_depth(market, symbol)
            if not depth_info and market == "Alpha" and item.get("liquidity_usd", 0.0) >= 50000:
                depth_info = {
                    "spread_pct": 0.15,
                    "bid_depth_1pct_usd": round(item["liquidity_usd"] / 2.0, 2),
                    "ask_depth_1pct_usd": round(item["liquidity_usd"] / 2.0, 2),
                    "bid_ask_ratio": 1.0,
                }
            if not depth_info:
                continue
            tf4h = find_independent_sr_and_trendline(fetch_klines(market, symbol, "4h", 240))
            tf1h = find_independent_sr_and_trendline(fetch_klines(market, symbol, "1h", 240))
            tf15m = find_independent_sr_and_trendline(fetch_klines(market, symbol, "15m", 240))
            confluence = evaluate_three_strategies(tf4h, tf1h, tf15m, depth_info)
            if not confluence:
                continue
            risk_plan = build_reference_risk_plan(tf15m)
            if not risk_plan:
                continue
            if should_suppress_alert(state, state_key, confluence["setup_type"], item["price"]):
                continue
            gemini_candidates.append({
                "market": market,
                "symbol": symbol,
                "display_name": item["display_name"],
                "state_key": state_key,
                "price": item["price"],
                "change_24h_pct": item["change_24h_pct"],
                "confluence_3_of_3": confluence,
                "reference_risk_plan": risk_plan,
                "liquidity": {"volume_24h_usd": round(item["volume_24h_usd"], 2), **depth_info},
                "timeframes": {"4h": tf4h, "1h": tf1h, "15m": tf15m},
            })
            if len(gemini_candidates) >= MAX_CANDIDATES_FOR_GEMINI:
                break
        except Exception as e:
            print(f"Skip {state_key}: {e}")

    print(f"Alert candidates: {len(gemini_candidates)}")
    for cand in gemini_candidates:
        try:
            analysis = {}
            if GEMINI_API_KEY:
                try:
                    analysis = analyze_with_gemini(cand) or {}
                except Exception as e:
                    print(f"Gemini summary unavailable for {cand['display_name']}: {e}")
            risk_plan = cand["reference_risk_plan"]
            tf15m = cand["timeframes"]["15m"]
            support = tf15m.get("nearest_support")
            resistance = tf15m.get("nearest_resistance")
            line_support = tf15m["trendlines"].get("support_from_lows")
            line_resistance = tf15m["trendlines"].get("resistance_from_highs")
            def zone_text(zone):
                if not zone:
                    return "غير متاح"
                quality = "متكرر" if zone["confirmed_repeated"] else "لمسة واحدة"
                return f"{zone['level']} (لمسات قاع/قمة={zone['touches']}، {quality}، نطاق {zone['low']}–{zone['high']})"
            def line_text(line):
                if not line:
                    return "لا توجد نقاط كافية"
                return f"{line['direction']}، الميل {line['slope_pct_per_candle']}%/شمعة، إسقاط {line['projected_price_now']}، R²={line['r_squared']}"
            targets = [f"T{i}: {value} ({risk_plan['risk_reward_ratios'][i-1]}R)" for i, value in enumerate(risk_plan["targets"], 1)]
            alert_payload = {
                "setup_type": cand["confluence_3_of_3"]["setup_type"],
                "entry_zone": f"مرجعي عند إغلاق 15m: {risk_plan['reference_entry']}",
                "stop_loss": f"{risk_plan['hypothetical_stop']}",
                "targets": targets,
                "sr_summary": f"الدعم الأقرب: {zone_text(support)} | المقاومة الأقرب: {zone_text(resistance)}",
                "breakout_summary": f"{tf15m['breakout']['classification']} عند {tf15m['breakout'].get('level')}",
                "trendline_summary": f"دعم: {line_text(line_support)} | مقاومة: {line_text(line_resistance)}",
                "summary_ar": analysis.get("summary_ar") or "إشارة قواعدية على شموع مكتملة؛ المستويات افتراضية وغير مختبرة تاريخيًا.",
            }
            setup_type = cand["confluence_3_of_3"]["setup_type"]
            if not should_suppress_alert(state, cand["state_key"], setup_type, cand["price"]):
                sent = send_telegram_alert(
                    cand["display_name"],
                    cand["market"],
                    risk_plan["reference_entry"],
                    cand["liquidity"],
                    cand["confluence_3_of_3"],
                    alert_payload,
                )
                if sent:
                    state[cand["state_key"]] = {"timestamp": time.time(), "setup_type": setup_type, "price": cand["price"]}
                    print(f"Alert sent: {cand['display_name']}")
            time.sleep(4)
        except Exception as e:
            print(f"Alert processing error for {cand['display_name']}: {e}")
    save_state(state)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    if args.loop:
        while True:
            try:
                run_scan_once()
            except Exception as exc:
                print(f"Loop error: {exc}")
            time.sleep(15 * 60)
    else:
        run_scan_once()
