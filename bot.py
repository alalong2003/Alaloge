import os
import json
import time
import argparse
import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

# فلاتر السيولة المعتمدة (لا تُعدّل)
MIN_DAILY_VOLUME_USD = float(os.getenv("MIN_DAILY_VOLUME_USD", "1000000"))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.25"))
MIN_ORDERBOOK_DEPTH_USD = float(os.getenv("MIN_ORDERBOOK_DEPTH_USD", "15000"))

MIN_SCORE_TO_ALERT = int(os.getenv("MIN_SCORE_TO_ALERT", "65"))
MIN_RR_RATIO = float(os.getenv("MIN_RR_RATIO", "1.5"))
MAX_CANDIDATES_FOR_GEMINI = int(os.getenv("MAX_CANDIDATES_FOR_GEMINI", "6"))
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
    # استبعاد الشمعة الجارية غير المكتملة لمنع Look-Ahead / Repainting
    return [c for c in parsed if c["open_time"] + interval_ms <= now_ms]


def fetch_klines_paginated(market: str, symbol: str, interval: str, total_limit: int = 1500) -> List[Dict[str, float]]:
    """جلب تاريخ أطول للاختبار التاريخي عبر تقسيم الطلبات مع استبعاد الشمعة المفتوحة."""
    if market != "Spot" or total_limit <= 1000:
        return fetch_klines(market, symbol, interval, min(total_limit, 1000))
    interval_ms = {"15m": 15 * 60_000, "1h": 60 * 60_000, "4h": 4 * 60 * 60_000}[interval]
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
# 2. المؤشرات الفنية والمستويات وخطوط الاتجاه (بدون بيانات مستقبلية)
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
        # عدّ الزيارات المنفصلة فقط (فاصل 6 شموع على الأقل) لمنع تضخيم القمم/القيعان المتجاورة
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
    """
    بناء خط اتجاه مؤكد من القمم/القيعان المحورية فقط:
    - line_support يربط القيعان الصاعدة (Slope > 0) أو الأفقية
    - line_resistance يربط القمم الهابطة (Slope < 0) أو الأفقية
    - يرفض الخطوط العشوائية ذات R^2 منخفض أو أقل من 3 نقاط.
    """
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

    # كسر خط الاتجاه وإعادة اختباره على الشمعتين الأخيرتين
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
    """
    تمييز سلوك السعر عبر إغلاق الشموع المكتملة + الحجم + خطوط الاتجاه:
    1. اختراق مقاومة حقيقي
    2. اختراق مقاومة كاذب
    3. كسر دعم حقيقي
    4. كسر دعم كاذب
    5. ارتداد من الدعم
    6. رفض السعر عند المقاومة
    7. إعادة اختبار المقاومة بعد اختراقها
    8. إعادة اختبار الدعم بعد كسره
    9. كسر/اختراق خط الاتجاه وإعادة اختباره
    """
    prev_close, close = prev_candle["close"], last_candle["close"]
    buffer = max(atr * 0.12, close * 0.0008)
    confirmed_vol = volume_ratio >= 1.25
    bullish_close = last_candle["close"] > last_candle["open"]
    bearish_close = last_candle["close"] < last_candle["open"]

    res_above = _zone_near(resistance_zones, prev_close, "above")
    res_below = _zone_near(resistance_zones, prev_close, "below")
    sup_below = _zone_near(support_zones, prev_close, "below")
    sup_above = _zone_near(support_zones, prev_close, "above")

    # 1) فحص إعادة اختبار خط الاتجاه أو كسره
    if trendline_res and "إعادة اختبار" in trendline_res["status"]:
        return {"classification": trendline_res["status"], "bias": "صاعد", "level": trendline_res["projected_price_now"], "volume_confirmed": confirmed_vol}
    if trendline_sup and "كسر وإعادة اختبار" in trendline_sup["status"]:
        return {"classification": trendline_sup["status"], "bias": "هابط", "level": trendline_sup["projected_price_now"], "volume_confirmed": confirmed_vol}

    # 2) اختراق/كسر كاذب (سواء بذيل شمعة واحدة أو بإغلاق شمعة خارج المنطقة ثم العودة داخلها في الشمعة التالية)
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

    # 3) إعادة اختبار المقاومة بعد اختراقها (تحول المقاومة إلى دعم)
    if res_below and prev_close > res_below["high"] and last_candle["low"] <= res_below["high"] + buffer and close > res_below["high"] and bullish_close:
        return {"classification": "إعادة اختبار المقاومة بعد اختراقها", "bias": "صاعد", "level": res_below["level"], "volume_confirmed": confirmed_vol}

    # 4) إعادة اختبار الدعم بعد كسره (تحول الدعم إلى مقاومة)
    if sup_above and prev_close < sup_above["low"] and last_candle["high"] >= sup_above["low"] - buffer and close < sup_above["low"] and bearish_close:
        return {"classification": "إعادة اختبار الدعم بعد كسره", "bias": "هابط", "level": sup_above["level"], "volume_confirmed": confirmed_vol}

    # 5) اختراق مقاومة حقيقي (من الأسفل للأعلى أو تأكيد إغلاقين + حجم) / كسر دعم حقيقي
    if res_above and prev_close <= res_above["high"] + buffer and close > res_above["high"] + buffer and bullish_close and confirmed_vol:
        return {"classification": "اختراق مقاومة حقيقي", "bias": "صاعد", "level": res_above["level"], "volume_confirmed": True}
    if res_below and prev_close > res_below["high"] + buffer and close > res_below["high"] + buffer and confirmed_vol:
        return {"classification": "اختراق مقاومة حقيقي", "bias": "صاعد", "level": res_below["level"], "volume_confirmed": True}
    if sup_below and prev_close >= sup_below["low"] - buffer and close < sup_below["low"] - buffer and bearish_close and confirmed_vol:
        return {"classification": "كسر دعم حقيقي", "bias": "هابط", "level": sup_below["level"], "volume_confirmed": True}
    if sup_above and prev_close < sup_above["low"] - buffer and close < sup_above["low"] - buffer and confirmed_vol:
        return {"classification": "كسر دعم حقيقي", "bias": "هابط", "level": sup_above["level"], "volume_confirmed": True}

    # 6) ارتداد من الدعم / رفض عند المقاومة
    if sup_below and last_candle["low"] <= sup_below["high"] + buffer and close > sup_below["high"] and bullish_close:
        return {"classification": "ارتداد من الدعم", "bias": "صاعد", "level": sup_below["level"], "volume_confirmed": confirmed_vol}
    if res_above and last_candle["high"] >= res_above["low"] - buffer and close < res_above["low"] and bearish_close:
        return {"classification": "رفض السعر عند المقاومة", "bias": "هابط", "level": res_above["level"], "volume_confirmed": confirmed_vol}

    # 7) اختراق خط اتجاه هابط
    if trendline_res and trendline_res["status"] == "اختراق خط الاتجاه الهابط" and bullish_close:
        return {"classification": "اختراق خط الاتجاه الهابط", "bias": "صاعد", "level": trendline_res["projected_price_now"], "volume_confirmed": confirmed_vol}

    return {"classification": "حركة عرضية داخل النطاق", "bias": "محايد", "level": None, "volume_confirmed": confirmed_vol}


def analyze_timeframe(candles: List[Dict[str, float]], timeframe_name: str) -> Dict[str, Any]:
    if len(candles) < 30:
        raise ValueError(f"Not enough candles for {timeframe_name}")

    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    volumes = [c["quote_volume"] for c in candles]
    last_candle, prev_candle = candles[-1], candles[-2]
    current_price = last_candle["close"]

    # تأكيد Pivot فقط بعد إغلاق `window` شموع على اليمين + منع تكرار الشموع المتجاورة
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

    ema20 = ema(closes, 20)[-1]
    ema50_series = ema(closes, 50)
    ema50 = ema50_series[-1]
    ema200 = ema(closes, 200)[-1] if len(closes) >= 200 else None
    rsi14 = compute_rsi(closes, 14)

    true_ranges = []
    for i, candle in enumerate(candles):
        prev_c = closes[i - 1] if i > 0 else candle["close"]
        true_ranges.append(max(candle["high"] - candle["low"], abs(candle["high"] - prev_c), abs(candle["low"] - prev_c)))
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

    candle_range = max(last_candle["high"] - last_candle["low"], 1e-12)
    close_position = (last_candle["close"] - last_candle["low"]) / candle_range
    is_bullish_candle = last_candle["close"] > last_candle["open"] and close_position >= 0.55

    return {
        "timeframe": timeframe_name,
        "candles": candles,
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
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
        "trendlines": {"support": trendline_support, "resistance": trendline_resistance},
        "price_action": price_action,
        "dist_to_nearest_support_pct": round(((current_price - nearest_support["level"]) / current_price) * 100, 2) if nearest_support else None,
        "is_bullish_candle": is_bullish_candle,
    }


# =========================
# 3. نظام التقييم من 100 نقطة (الحد الأدنى 65) + إدارة المخاطر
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


def build_risk_plan_with_resistances(
    tf4h: Dict[str, Any], tf1h: Dict[str, Any], tf15m: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    entry = float(tf15m["close"])
    atr = float(tf15m["atr14"])
    if entry <= 0 or atr <= 0:
        return None

    # وقف الخسارة أسفل الدعم الفعلي أو وفق ATR
    stop = entry - max(1.5 * atr, entry * 0.004)
    sup_15 = tf15m.get("nearest_support")
    if sup_15 and sup_15["low"] < entry and (entry - sup_15["low"]) <= 3.0 * atr:
        stop = min(stop, sup_15["low"] - 0.25 * atr)

    if stop <= 0 or stop >= entry:
        return None
    risk = entry - stop

    # جمع المقاومات الفعلية من الفريمات الثلاثة
    all_res_levels = sorted({
        round(z["low"] - 0.05 * atr, 8)
        for tf in (tf15m, tf1h, tf4h)
        for z in tf.get("resistances", [])
        if z["low"] > entry + 0.5 * risk
    })

    # إذا كانت أول مقاومة قريبة جداً ولا تسمح بعائد/مخاطرة مناسب، نرفض الإشارة
    near_res_15 = tf15m.get("nearest_resistance")
    if near_res_15 and near_res_15["low"] > entry:
        first_res_rr = (near_res_15["low"] - entry) / risk
        if first_res_rr < 0.85 and not tf15m["price_action"]["classification"].startswith("اختراق مقاومة"):
            return None

    targets: List[float] = []
    # محاولة ربط T1, T2, T3 بالمقاومات الفعلية أولاً، وإذا لم تكفِ نكمل بمضاعفات المخاطرة
    for level in all_res_levels:
        if not targets:
            if (level - entry) / risk >= 1.0:
                targets.append(level)
        else:
            if level >= targets[-1] + 0.6 * risk:
                targets.append(level)
        if len(targets) == 3:
            break

    for mult in (1.5, 2.5, 3.5):
        if len(targets) >= 3:
            break
        candidate = round(entry + mult * risk, 8)
        if not targets or candidate > targets[-1] + 0.4 * risk:
            targets.append(candidate)

    targets = targets[:3]
    rr_ratios = [round((t - entry) / risk, 2) for t in targets]
    if len(rr_ratios) < 2 or rr_ratios[1] < MIN_RR_RATIO:
        return None

    raw_entry_low = min(entry, tf15m["ema20"]) if entry > tf15m["ema20"] else entry * 0.998
    # ضمان عدم تداخل منطقة الدخول مع وقف الخسارة أو تجاوزها للهدف الأول
    entry_low = round(max(raw_entry_low, stop + 0.35 * risk), 8)
    entry_high = round(entry * 1.001, 8)
    stop_rounded = round(stop, 8)
    if not (stop_rounded < entry_low <= entry_high < targets[0]):
        return None
    if len(targets) >= 2 and not (targets[0] < targets[1]):
        return None
    if len(targets) == 3 and not (targets[1] < targets[2]):
        return None
    return {
        "entry_low": entry_low,
        "entry_high": entry_high,
        "reference_entry": round(entry, 8),
        "stop_loss": stop_rounded,
        "targets": targets,
        "rr_ratios": rr_ratios,
        "atr14_15m": round(atr, 8),
    }


def score_setup_100(
    tf4h: Dict[str, Any], tf1h: Dict[str, Any], tf15m: Dict[str, Any], depth_info: Dict[str, float]
) -> Optional[Dict[str, Any]]:
    pa15 = tf15m["price_action"]
    pa1h = tf1h["price_action"]

    # حظر الإشارات غير المنطقية: كسر دعم مؤكد أو رفض مقاومة أو غياب محفز دخول واضح
    if pa15["classification"] in BEARISH_BLOCKS:
        return None
    has_trigger = (pa15["classification"] in BULLISH_TRIGGERS) or (pa1h["classification"] in BULLISH_TRIGGERS)
    if not has_trigger:
        return None
    if tf4h["trend"] == "هابط" and tf1h["trend"] == "هابط" and pa15["classification"] not in {"كسر دعم كاذب", "ارتداد من الدعم"}:
        return None

    breakdown: Dict[str, int] = {}

    # 1. الاتجاه العام (20)
    if tf4h["trend"] == "صاعد" and tf1h["trend"] == "صاعد":
        breakdown["trend_4h_1h"] = 20
    elif tf4h["trend"] == "صاعد" or tf1h["trend"] == "صاعد":
        breakdown["trend_4h_1h"] = 13
    elif tf4h["trend"] == "عرضي / انتقالي":
        breakdown["trend_4h_1h"] = 8
    else:
        breakdown["trend_4h_1h"] = 4

    # 2. قوة الدعم والمقاومة (20)
    sup_score = 4
    sup1h = tf1h.get("nearest_support")
    sup15 = tf15m.get("nearest_support")
    if sup1h and sup1h["confirmed_repeated"]:
        sup_score += 8
    elif sup1h:
        sup_score += 4
    if tf1h.get("dist_to_nearest_support_pct") is not None and tf1h["dist_to_nearest_support_pct"] <= 3.5:
        sup_score += 5
    if sup15 and sup15["confirmed_repeated"]:
        sup_score += 3
    breakdown["support_resistance"] = min(20, sup_score)

    # 3. جودة خطوط الاتجاه (15)
    tl_score = 3
    for tf in (tf4h, tf1h, tf15m):
        tsup = tf["trendlines"].get("support")
        tres = tf["trendlines"].get("resistance")
        if tsup and tsup["touches"] >= 3 and tsup["r_squared"] >= 0.6:
            tl_score += 4
        if tres and "اختراق" in tres["status"]:
            tl_score += 5
    breakdown["trendlines"] = min(15, tl_score)

    # 4. الزخم (15)
    mom_score = 0
    if 35 <= tf1h["rsi14"] <= 66:
        mom_score += 6
    if 40 <= tf15m["rsi14"] <= 70:
        mom_score += 5
    if tf15m["close"] > tf15m["ema20"]:
        mom_score += 4
    breakdown["momentum"] = min(15, mom_score)

    # 5. حجم التداول والسيولة (10)
    vol_score = 0
    if tf15m["volume_ratio_vs_avg20"] >= 1.35:
        vol_score += 6
    elif tf15m["volume_ratio_vs_avg20"] >= 1.1:
        vol_score += 3
    if tf1h["volume_ratio_vs_avg20"] >= 1.2 or depth_info["bid_ask_ratio"] >= 1.05:
        vol_score += 4
    breakdown["volume"] = min(10, vol_score)

    # 6. محفز الاختراق أو الارتداد (15)
    trig_score = 10
    if pa15["volume_confirmed"] or tf15m["is_bullish_candle"]:
        trig_score += 5
    breakdown["trigger_price_action"] = min(15, trig_score)

    # 7. توافق الفريمات (5)
    aligned_count = sum(1 for tf in (tf4h, tf1h, tf15m) if tf["trend"] == "صاعد" or tf["price_action"]["bias"] == "صاعد")
    breakdown["tf_alignment"] = 5 if aligned_count == 3 else (3 if aligned_count == 2 else 1)

    total_score = sum(breakdown.values())
    if total_score < MIN_SCORE_TO_ALERT:
        return None

    return {
        "score": total_score,
        "breakdown": breakdown,
        "setup_type": pa15["classification"] if pa15["classification"] in BULLISH_TRIGGERS else pa1h["classification"],
    }


# =========================
# 4. رسم الشارت الفعلي (Matplotlib)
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

    # رسم الشموع اليابانية
    for idx, c in enumerate(candles):
        color = "#22c55e" if c["close"] >= c["open"] else "#ef4444"
        ax.plot([idx, idx], [c["low"], c["high"]], color=color, linewidth=0.9, zorder=2)
        body_low = min(c["open"], c["close"])
        body_h = max(abs(c["close"] - c["open"]), (c["high"] - c["low"]) * 0.04)
        rect = patches.Rectangle((idx - 0.32, body_low), 0.64, body_h, facecolor=color, edgecolor=color, zorder=3)
        ax.add_patch(rect)

    # اختيار أقرب وأقوى 3 مناطق دعم ومقاومة بالنسبة للسعر الحالي
    cur_p = tf_data["close"]
    sup_candidates = sorted(
        [z for z in tf_data["supports"] if z["level"] <= cur_p * 1.03] or tf_data["supports"],
        key=lambda z: (abs(z["level"] - cur_p), -z["touches"]),
    )[:3]
    res_candidates = sorted(
        [z for z in tf_data["resistances"] if z["level"] >= cur_p * 0.97] or tf_data["resistances"],
        key=lambda z: (abs(z["level"] - cur_p), -z["touches"]),
    )[:3]

    # مناطق الدعم (أخضر) والمقاومة (أحمر) مع كتابة السعر وعدد الاختبارات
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

    # القمم والقيعان المحورية المؤكدة
    sh_x = [i - offset for i, _ in tf_data["swing_highs"] if i >= offset]
    sh_y = [p for i, p in tf_data["swing_highs"] if i >= offset]
    sl_x = [i - offset for i, _ in tf_data["swing_lows"] if i >= offset]
    sl_y = [p for i, p in tf_data["swing_lows"] if i >= offset]
    if sh_x:
        ax.scatter(sh_x, sh_y, color="#f59e0b", marker="v", s=24, zorder=4, label="Pivot High")
    if sl_x:
        ax.scatter(sl_x, sl_y, color="#38bdf8", marker="^", s=24, zorder=4, label="Pivot Low")

    # خطوط الاتجاه الخاصة بهذا الفريم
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

    # خطة التداول على فريم 15m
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
    tf15m: Dict[str, Any],
    risk_plan: Dict[str, Any],
) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in display_name)
    out_path = CHARTS_DIR / f"{market}_{safe_name}_{int(time.time())}.png"

    fig = plt.figure(figsize=(14, 9), facecolor="#020617")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.25, wspace=0.16)

    ax15 = fig.add_subplot(gs[0, :])
    ax1h = fig.add_subplot(gs[1, 0])
    ax4h = fig.add_subplot(gs[1, 1])

    setup_en = _CHART_SETUP_EN.get(score_info["setup_type"], "Bullish Setup")
    t15_en = _CHART_TREND_EN.get(tf15m["trend"], "RANGE")
    t1h_en = _CHART_TREND_EN.get(tf1h["trend"], "RANGE")
    t4h_en = _CHART_TREND_EN.get(tf4h["trend"], "RANGE")
    _plot_timeframe_panel(ax15, tf15m, f"{display_name} ({market}) | 15m Execution ({t15_en}) | Score {score_info['score']}/100 | {setup_en}", risk_plan)
    _plot_timeframe_panel(ax1h, tf1h, f"1h Structure | Trend: {t1h_en} | RSI: {tf1h['rsi14']}")
    _plot_timeframe_panel(ax4h, tf4h, f"4h Macro Trend | Trend: {t4h_en} | RSI: {tf4h['rsi14']}")
    for ax in (ax15, ax1h, ax4h):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper left", fontsize=7, facecolor="#020617", edgecolor="#334155", labelcolor="#e2e8f0", framealpha=0.85)

    fig.suptitle(
        f"Binance {market} - {display_name} | Independent Multi-TF S/R & Trendlines",
        color="#f1f5f9",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# =========================
# 5. Gemini (للتلخيص فقط) + Telegram (صورة + تفاصيل)
# =========================
def analyze_with_gemini(candidate_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not GEMINI_API_KEY:
        return None
    system_prompt = (
        "أنت مساعد تلخيص عربي لإشارة فنية محسوبة بقواعد ثابتة. لا تغيّر قرار الإشارة ولا تخترع أسعار دخول أو وقف أو أهداف. "
        "أعد JSON فقط بالشكل: {\"summary_ar\": \"ملخص موجز للسياق والمخاطر في سطرين\"}.\n"
    )
    compact_payload = {
        "symbol": candidate_payload["display_name"],
        "market": candidate_payload["market"],
        "score": candidate_payload["score_info"]["score"],
        "setup_type": candidate_payload["score_info"]["setup_type"],
        "risk_plan": candidate_payload["risk_plan"],
        "trends": {k: candidate_payload["timeframes"][k]["trend"] for k in ("4h", "1h", "15m")},
        "price_actions": {k: candidate_payload["timeframes"][k]["price_action"]["classification"] for k in ("4h", "1h", "15m")},
    }
    body = {
        "contents": [{"role": "user", "parts": [{"text": f"{system_prompt}\n{json.dumps(compact_payload, ensure_ascii=False)}"}]}],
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
            out_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(out_text)
        except Exception as exc:
            last_err = exc
    if last_err:
        raise last_err
    return None


def should_suppress_alert(state: Dict[str, Any], key: str, setup_type: str, price: float) -> bool:
    prev = state.get(key)
    if not prev:
        return False
    elapsed_min = (time.time() - prev.get("timestamp", 0)) / 60.0
    prev_setup = prev.get("setup_type")
    prev_price = prev.get("price", price)
    price_diff_pct = abs(price - prev_price) / prev_price * 100.0 if prev_price else 0.0
    return elapsed_min < COOLDOWN_MINUTES and prev_setup == setup_type and price_diff_pct < SIGNIFICANT_PRICE_CHANGE_PCT


def _format_tf_sr(tf: Dict[str, Any]) -> str:
    sup = tf.get("nearest_support")
    res = tf.get("nearest_resistance")
    s_txt = f"{sup['level']} ({sup['touches']}x)" if sup else "-"
    r_txt = f"{res['level']} ({res['touches']}x)" if res else "-"
    return f"دعم {s_txt} | مقاومة {r_txt}"


def _format_tf_tl(tf: Dict[str, Any]) -> str:
    parts = []
    for role in ("support", "resistance"):
        tl = tf["trendlines"].get(role)
        if tl:
            parts.append(f"{tl['direction']} ({tl['touches']} لمسات، {tl['status']})")
    return " / ".join(parts) if parts else "غير مكتمل"


def send_telegram_alert(
    display_name: str,
    market: str,
    liquidity: Dict[str, Any],
    score_info: Dict[str, Any],
    tf4h: Dict[str, Any],
    tf1h: Dict[str, Any],
    tf15m: Dict[str, Any],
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
    full_msg = "\n".join([
        f"<b>إشارة شراء: {html.escape(display_name)} ({html.escape(market)})</b>",
        f"<b>التقييم:</b> {score_info['score']}/100 | <b>الإعداد:</b> {html.escape(score_info['setup_type'])}",
        f"<b>الاتجاه:</b> 4h={tf4h['trend']} | 1h={tf1h['trend']} | 15m={tf15m['trend']}",
        f"<b>المستويات 4h:</b> {_format_tf_sr(tf4h)}",
        f"<b>المستويات 1h:</b> {_format_tf_sr(tf1h)}",
        f"<b>المستويات 15m:</b> {_format_tf_sr(tf15m)}",
        f"<b>سلوك السعر (15m):</b> {html.escape(tf15m['price_action']['classification'])}",
        f"<b>خطوط الاتجاه (15m):</b> {html.escape(_format_tf_tl(tf15m))}",
        f"<b>منطقة الدخول:</b> {risk_plan['entry_low']} - {risk_plan['entry_high']}",
        f"<b>وقف الخسارة:</b> {risk_plan['stop_loss']}",
        f"<b>الأهداف:</b>\n{targets_lines}",
        f"<b>السيولة:</b> ${liquidity['volume_24h_usd']:,.0f} | سبريد {liquidity['spread_pct']}%",
        f"<b>ملخص Gemini:</b> {html.escape(summary_ar)}",
    ])

    try:
        # إرسال الصورة أولاً مع كابشن مختصر، ثم النص الكامل إذا تجاوز حد الكابشن (1024 حرف)
        photo_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        caption = full_msg if len(full_msg) <= 1000 else f"<b>{html.escape(display_name)} ({market}) | التقييم: {score_info['score']}/100</b>"
        with chart_path.open("rb") as img_f:
            resp = requests.post(
                photo_url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                files={"photo": img_f},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()

        if len(full_msg) > 1000:
            msg_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            resp2 = requests.post(
                msg_url,
                json={"chat_id": TELEGRAM_CHAT_ID, "text": full_msg, "parse_mode": "HTML"},
                timeout=REQUEST_TIMEOUT,
            )
            resp2.raise_for_status()
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = f" (HTTP {exc.response.status_code}: {exc.response.text[:180]})"
        raise RuntimeError(f"Telegram delivery failed{detail}") from None
    return True


# =========================
# 6. التشغيل الدوري والـ Backtesting
# =========================
def run_scan_once() -> None:
    print(f"[{datetime.now(timezone.utc).isoformat()}] Scanning Spot + Alpha...")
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
            tf15m = analyze_timeframe(fetch_klines(market, symbol, "15m", 240), "15m")

            score_info = score_setup_100(tf4h, tf1h, tf15m, depth_info)
            if not score_info:
                continue

            risk_plan = build_risk_plan_with_resistances(tf4h, tf1h, tf15m)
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
                "timeframes": {"4h": tf4h, "1h": tf1h, "15m": tf15m},
            })
        except Exception as e:
            print(f"Skip {state_key}: {e}")

    scored_candidates.sort(key=lambda c: c["score_info"]["score"], reverse=True)
    top_candidates = scored_candidates[:MAX_CANDIDATES_FOR_GEMINI]
    print(f"Qualified candidates (score >= {MIN_SCORE_TO_ALERT}): {len(top_candidates)}")

    for cand in top_candidates:
        try:
            gemini_res = {}
            if GEMINI_API_KEY:
                try:
                    gemini_res = analyze_with_gemini(cand) or {}
                except Exception as e:
                    print(f"Gemini summary unavailable for {cand['display_name']}: {e}")

            summary_ar = gemini_res.get("summary_ar") or "إشارة قواعدية مبنية على إغلاق الشموع المكتملة."
            chart_path = render_chart_png(
                cand["display_name"],
                cand["market"],
                cand["score_info"],
                cand["timeframes"]["4h"],
                cand["timeframes"]["1h"],
                cand["timeframes"]["15m"],
                cand["risk_plan"],
            )
            sent = send_telegram_alert(
                cand["display_name"],
                cand["market"],
                cand["liquidity"],
                cand["score_info"],
                cand["timeframes"]["4h"],
                cand["timeframes"]["1h"],
                cand["timeframes"]["15m"],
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
                print(f"Alert + chart sent: {cand['display_name']} ({cand['score_info']['score']}/100)")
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
    candles_15m: List[Dict[str, float]],
    candles_1h: List[Dict[str, float]],
    candles_4h: List[Dict[str, float]],
    fee_pct: float = 0.001,
    slippage_pct: float = 0.0005,
) -> Dict[str, Any]:
    """
    اختبار تاريخي (Long-Only متوافق مع Spot/Alpha) خالٍ من Look-Ahead Bias:
    - يحاكي جني الأرباح التدريجي عند T1 وT2 وT3 (ثلث لكل هدف) مع تحريك الوقف لنقطة التعادل بعد T1.
    - يحتسب الرسوم (0.1% لكل طرف) والانزلاق (0.05% لكل طرف) ويقسم النتائج داخل/خارج العينة.
    """
    trades: List[float] = []
    i = 80
    depth_mock = {"spread_pct": 0.1, "bid_ask_ratio": 1.1}

    while i < len(candles_15m) - 2:
        t_now = candles_15m[i]["open_time"] + 15 * 60_000
        sub15 = candles_15m[max(0, i - 180) : i + 1]
        sub1h = [c for c in candles_1h if c["open_time"] + 60 * 60_000 <= t_now][-180:]
        sub4h = [c for c in candles_4h if c["open_time"] + 4 * 60 * 60_000 <= t_now][-180:]
        if len(sub1h) < 35 or len(sub4h) < 35:
            i += 1
            continue

        tf4h = analyze_timeframe(sub4h, "4h")
        tf1h = analyze_timeframe(sub1h, "1h")
        tf15m = analyze_timeframe(sub15, "15m")
        score_info = score_setup_100(tf4h, tf1h, tf15m, depth_mock)
        if not score_info:
            i += 1
            continue
        plan = build_risk_plan_with_resistances(tf4h, tf1h, tf15m)
        if not plan:
            i += 1
            continue

        entry_price = candles_15m[i + 1]["open"] * (1.0 + slippage_pct)
        active_stop = plan["stop_loss"]
        targets = plan["targets"]
        if entry_price <= active_stop or entry_price >= targets[0]:
            i += 1
            continue
        if (targets[1] - entry_price) / (entry_price - active_stop) < MIN_RR_RATIO:
            i += 1
            continue

        window_end = min(i + 41, len(candles_15m))
        exit_idx = window_end - 1
        rem_weight = 1.0
        leg_weight = 1.0 / len(targets)
        gross_ret = 0.0
        next_target_idx = 0

        for j in range(i + 1, window_end):
            bar = candles_15m[j]
            if bar["low"] <= active_stop:
                exit_p = active_stop * (1.0 - slippage_pct)
                gross_ret += rem_weight * ((exit_p - entry_price) / entry_price)
                rem_weight = 0.0
                exit_idx = j
                break
            while next_target_idx < len(targets) and bar["high"] >= targets[next_target_idx]:
                exit_p = targets[next_target_idx] * (1.0 - slippage_pct)
                w = rem_weight if next_target_idx == len(targets) - 1 else min(leg_weight, rem_weight)
                gross_ret += w * ((exit_p - entry_price) / entry_price)
                rem_weight -= w
                if next_target_idx == 0:
                    active_stop = max(active_stop, entry_price * (1.0 + 2.0 * fee_pct))
                next_target_idx += 1
            if rem_weight <= 1e-9:
                exit_idx = j
                break

        if rem_weight > 1e-9:
            timeout_p = candles_15m[exit_idx]["close"] * (1.0 - slippage_pct)
            gross_ret += rem_weight * ((timeout_p - entry_price) / entry_price)

        net_ret = gross_ret - (2.0 * fee_pct)
        trades.append(net_ret)
        i = exit_idx + 1

    split = max(1, int(len(trades) * 0.65)) if len(trades) >= 4 else len(trades)
    return {
        "overall": _summarize_trades(trades),
        "in_sample": _summarize_trades(trades[:split]),
        "out_of_sample": _summarize_trades(trades[split:]) if split < len(trades) else _summarize_trades([]),
        "fee_per_side_pct": fee_pct * 100.0,
        "slippage_per_side_pct": slippage_pct * 100.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", action="store_true", help="تشغيل مستمر كل 15 دقيقة")
    parser.add_argument("--backtest", type=str, default="", help="تشغيل اختبار تاريخي لعملة مثل BTCUSDT")
    args = parser.parse_args()

    if args.backtest:
        sym = args.backtest.upper()
        c15 = fetch_klines_paginated("Spot", sym, "15m", 1500)
        c1h = fetch_klines_paginated("Spot", sym, "1h", 500)
        c4h = fetch_klines_paginated("Spot", sym, "4h", 300)
        stats = run_backtest(c15, c1h, c4h)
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
