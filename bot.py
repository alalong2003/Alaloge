import os
from concurrent.futures import ThreadPoolExecutor
import csv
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
MIN_DAILY_VOLUME_USD = float(os.getenv("MIN_DAILY_VOLUME_USD", "500000"))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.25"))
MIN_ORDERBOOK_DEPTH_USD = float(os.getenv("MIN_ORDERBOOK_DEPTH_USD", "15000"))

# حد أدنى لقوة التوافق الفني (مقياس إرشادي وليس احتمال ربح)
MIN_SCORE_TO_ALERT = int(os.getenv("MIN_SCORE_TO_ALERT", "70"))
MIN_RR_RATIO = float(os.getenv("MIN_RR_RATIO", "1.5"))
MAX_STOP_PCT = float(os.getenv("MAX_STOP_PCT", "4.0"))
MAX_CANDIDATES_FOR_GEMINI = int(os.getenv("MAX_CANDIDATES_FOR_GEMINI", "12"))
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

# صيد القاع
BOTTOM_ENABLED = os.getenv("BOTTOM_ENABLED", "1") == "1"
MIN_BOTTOM_SCORE = int(os.getenv("MIN_BOTTOM_SCORE", "65"))
BTC_CRASH_PCT = float(os.getenv("BTC_CRASH_PCT", "2.5"))  # هبوط BTC خلال 4 ساعات يوقف صيد القاع
# وضع الذكاء الاصطناعي:
#   required : لا تُرسل أي إشارة إلا بموافقة صريحة (buy) من Gemini
#   advisory : يلغي فقط عند avoid، وعند تعطله تُرسل الإشارة مع تنبيه أنها غير مراجعة
#   off      : بدون Gemini
AI_MODE = os.getenv("AI_MODE", "advisory").strip().lower()
if AI_MODE not in ("required", "advisory", "off"):
    raise SystemExit(f"AI_MODE غير صحيح: {AI_MODE!r} (required / advisory / off)")
INTERVAL_MS = {"15m": 15 * 60_000, "1h": 60 * 60_000, "4h": 4 * 60 * 60_000, "1d": 24 * 60 * 60_000}
# إدارة رأس المال
ACCOUNT_SIZE = float(os.getenv("ACCOUNT_SIZE", "1000"))
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT", "1.0"))
MAX_OPEN_TRADES = int(os.getenv("MAX_OPEN_TRADES", "5"))
MAX_DAILY_LOSSES = int(os.getenv("MAX_DAILY_LOSSES", "3"))
JOURNAL_FILE = Path(os.getenv("JOURNAL_FILE", "signals.json"))
# استراتيجية "بداية الانفجار" (مخاطرتها أعلى)
BREAKOUT_ENABLED = os.getenv("BREAKOUT_ENABLED", "1") == "1"
BREAKOUT_MIN_VOLUME_USD = float(os.getenv("BREAKOUT_MIN_VOLUME_USD", "500000"))
BREAKOUT_VOLUME_MULT = float(os.getenv("BREAKOUT_VOLUME_MULT", "3.0"))
BREAKOUT_MAX_EXT_PCT = float(os.getenv("BREAKOUT_MAX_EXT_PCT", "4.0"))  # أقصى ابتعاد عن مستوى الاختراق
BREAKOUT_MAX_BASE_PCT = float(os.getenv("BREAKOUT_MAX_BASE_PCT", "15.0"))  # أقصى اتساع للنطاق الهادئ
BREAKOUT_SIZE_FACTOR = 0.5  # للانفجار وإعادة الاختبار حتى تثبت نتائجهما
RETEST_ENABLED = os.getenv("RETEST_ENABLED", "1") == "1"
# أزواج ستُزال من المنصة: حدّثها يدوياً من إعلانات باينس
SKIP_SYMBOLS = {x.strip().upper() for x in os.getenv("SKIP_SYMBOLS", "MOVRUSDT").split(",") if x.strip()}
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "8"))
MAX_CHASE_PCT = float(os.getenv("MAX_CHASE_PCT", "0.5"))  # أقصى تجاوز لأعلى منطقة الدخول وقت الإرسال
WEIGHT_SOFT_LIMIT = int(os.getenv("WEIGHT_SOFT_LIMIT", "4800"))
CHART_KEEP_HOURS = int(os.getenv("CHART_KEEP_HOURS", "24"))
JOURNAL_KEEP_DAYS = int(os.getenv("JOURNAL_KEEP_DAYS", "90"))
CONFIRM_BARS = 120  # نفس العدد في الفحص الحي والاختبار
STRATEGY_LABELS = {"trend": "اتجاه", "bottom": "صيد قاع", "breakout": "⚠️ بداية انفجار", "retest": "إعادة اختبار"}
BOTTOM_SETUP = "صيد قاع (ارتداد مؤكد)"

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
            # حد باينس 6000 وزن بالدقيقة: ننتظر الدقيقة التالية قبل الوصول إليه
            try:
                used = int(resp.headers.get("x-mbx-used-weight-1m", 0))
            except (TypeError, ValueError, AttributeError):
                used = 0
            if used >= WEIGHT_SOFT_LIMIT:
                time.sleep(61 - time.time() % 60)
            return resp.json()
        except requests.HTTPError as exc:
            last_error = exc
            status = exc.response.status_code if exc.response is not None else 0
            if status not in {408, 425, 429, 500, 502, 503, 504} or attempt == 2:
                raise
            retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
            try:
                delay = min(120.0, max(0.0, float(retry_after))) if retry_after else 0.8 * (2 ** attempt)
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
def fetch_spot_usdt_symbols(min_volume: float = MIN_DAILY_VOLUME_USD) -> List[Dict[str, Any]]:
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
        if last_price <= 0 or quote_vol < min_volume or symbol in SKIP_SYMBOLS:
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
    interval_ms = INTERVAL_MS.get(interval)
    if interval_ms is None:
        raise ValueError(f"Unsupported interval: {interval}")
    now_ms = int(time.time() * 1000)
    return [c for c in parsed if c["open_time"] + interval_ms <= now_ms]


def fetch_klines_paginated(market: str, symbol: str, interval: str, total_limit: int = 1000) -> List[Dict[str, float]]:
    if market != "Spot" or total_limit <= 1000:
        return fetch_klines(market, symbol, interval, min(total_limit, 1000))
    interval_ms = INTERVAL_MS[interval]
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


def detect_bottom(
    tf4h: Dict[str, Any], tf1h: Dict[str, Any], depth_info: Optional[Dict[str, float]]
) -> Optional[Dict[str, Any]]:
    """مسار مستقل لصيد القاع: تشبع بيعي أولاً، ثم تأكيد انعكاس (لا نمسك السكين الساقطة)."""
    candles = tf1h["candles"]
    if len(candles) < 60:
        return None
    closes = [c["close"] for c in candles]
    lows = [c["low"] for c in candles]
    rsi = compute_rsi_series(closes, 14)
    atr = tf1h["atr14"]
    last, prev = candles[-1], candles[-2]
    if atr <= 0:
        return None

    # قاع آخر 12 شمعة
    low_idx = min(range(len(candles) - 12, len(candles)), key=lambda i: lows[i])
    recent_low = lows[low_idx]

    # الشرط 1: كان هناك بيع مبالغ فيه
    peak_48 = max(c["high"] for c in candles[-48:])
    oversold = min(rsi[-12:]) <= 32
    stretched = (peak_48 - recent_low) >= 5.0 * atr
    if not (oversold and stretched):
        return None

    # الشرط 2: تأكيد. القاع ليس الشمعة الحالية، وإغلاق أخضر فوق EMA9 أو فوق قمة الشمعة السابقة
    if low_idx == len(candles) - 1:
        return None
    if not (last["close"] > last["open"] and (last["close"] > prev["high"] or last["close"] > tf1h["ema9"])):
        return None
    # لا ندخل متأخرين
    if last["close"] - recent_low > 3.0 * atr:
        return None
    # كسر دعم حقيقي على 1h يلغي الإشارة
    if tf1h["price_action"]["classification"] == "كسر دعم حقيقي":
        return None

    prior_lows = [(i, v) for i, v in tf1h["swing_lows"] if i <= low_idx - 6]
    divergence = sweep = False
    if prior_lows:
        i0, v0 = prior_lows[-1]
        divergence = recent_low < v0 and rsi[low_idx] > rsi[i0] + 3
        sweep = recent_low < v0 and last["close"] > v0

    vols = [c["quote_volume"] for c in candles]
    base_vol = sum(vols[low_idx - 20:low_idx]) / 20.0
    capitulation = base_vol > 0 and max(vols[max(0, low_idx - 1):low_idx + 2]) >= 2.0 * base_vol

    rng = max(last["high"] - last["low"], 1e-12)
    hammer_or_engulf = any(
        (min(c["open"], c["close"]) - c["low"]) / max(c["high"] - c["low"], 1e-12) >= 0.5
        for c in candles[low_idx:low_idx + 2]
    ) or (prev["close"] < prev["open"] and last["close"] > prev["open"])

    near_4h_support = any(
        abs(recent_low - z["level"]) <= tf4h["atr14"] for z in tf4h["supports"]
    )

    checks: List[Tuple[str, int, bool]] = [
        ("دايفرجنس إيجابي على RSI", 22, divergence),
        ("سحب سيولة تحت القاع السابق ثم استرداده", 18, sweep),
        ("حجم استسلام عند القاع", 14, capitulation),
        ("دعم 4h قريب من القاع", 14, near_4h_support),
        ("شمعة انعكاسية", 10, hammer_or_engulf),
        ("RSI يتعافى", 8, rsi[-1] > min(rsi[-12:]) + 8),
        ("زخم MACD يتحسن", 8, tf1h["macd_hist"] > tf1h["macd_hist_prev"]),
        ("إغلاق قوي قرب قمة الشمعة", 6, (last["close"] - last["low"]) / rng >= 0.65),
    ]
    if depth_info is not None:
        checks.append(("طلبات الشراء أقوى في دفتر الأوامر", 6, depth_info["bid_ask_ratio"] >= 1.15))

    matched = [(n, pts) for n, pts, ok in checks if ok]
    # النقاط: 40 أساس (تشبع + تأكيد) والباقي من العوامل
    ratio = sum(p for _, p in matched) / sum(p for _, p, _ in checks)
    score = int(round(40 + 60 * ratio))
    if score < MIN_BOTTOM_SCORE or not (divergence or sweep or capitulation):
        return None

    return {
        "score": score,
        "quality_label": "قوي" if score >= 85 else "جيد" if score >= 75 else "متوسط",
        "matched_factors_count": len(matched),
        "total_factors_count": len(checks),
        "top_factors": [n for n, _ in sorted(matched, key=lambda x: x[1], reverse=True)[:6]],
        "setup_type": BOTTOM_SETUP,
        "stop_ref": recent_low - 0.25 * atr,
    }


# =========================
# استراتيجيتان مستقلتان + تأكيد متعدد الأطر
# =========================
def confirm_trend(c15: List[Dict[str, float]], c1d: List[Dict[str, float]]) -> bool:
    """تتبع الاتجاه: اليومي ليس هابطاً، و15 دقيقة تؤكد الدخول الآن."""
    if len(c15) < 50 or len(c1d) < 50:
        return False
    d = [c["close"] for c in c1d]
    m = [c["close"] for c in c15]
    daily_ok = d[-1] > ema_series(d, 50)[-1] or ema_series(d, 20)[-1] > ema_series(d, 50)[-1]
    entry_ok = m[-1] > ema_series(m, 20)[-1] and compute_rsi(m) >= 50 and c15[-1]["close"] > c15[-1]["open"]
    return daily_ok and entry_ok


def confirm_bottom(c15: List[Dict[str, float]], c1d: List[Dict[str, float]], tf4h: Dict[str, Any]) -> bool:
    """صيد القاع: قاع أعلى على 15 دقيقة، توقف ضغط 4h، واليومي ليس في انهيار."""
    if len(c15) < 50 or len(c1d) < 15:
        return False
    m = [c["close"] for c in c15]
    higher_low = min(c["low"] for c in c15[-8:]) > min(c["low"] for c in c15[-32:-8])
    reclaim = m[-1] > ema_series(m, 20)[-1]
    h4_stabilizing = tf4h["rsi14"] >= tf4h["rsi_prev"] or tf4h["macd_hist"] >= tf4h["macd_hist_prev"]
    not_crashing = c1d[-1]["close"] >= c1d[-4]["close"] * 0.75  # لم يخسر أكثر من 25% في 3 أيام
    return higher_low and reclaim and h4_stabilizing and not_crashing


def detect_breakout(tf4h: Dict[str, Any], tf1h: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """أول إغلاق ساعة يخترق نطاقاً هادئاً (48 ساعة) بحجم مضاعف، بدون ملاحقة."""
    candles = tf1h["candles"]
    if len(candles) < 60:
        return None
    base, prev, last = candles[-49:-1], candles[-2], candles[-1]
    level = max(c["high"] for c in base)
    floor = min(c["low"] for c in base)
    avg_vol = sum(c["quote_volume"] for c in base) / len(base)
    if floor <= 0 or avg_vol <= 0 or level <= 0:
        return None
    base_pct = (level / floor - 1.0) * 100.0
    vol_x = last["quote_volume"] / avg_vol
    ext_pct = (last["close"] / level - 1.0) * 100.0
    close_pos = (last["close"] - last["low"]) / max(last["high"] - last["low"], 1e-12)
    fresh = prev["close"] <= max(c["high"] for c in base[:-1])
    if not (fresh and 0 < ext_pct <= BREAKOUT_MAX_EXT_PCT and base_pct <= BREAKOUT_MAX_BASE_PCT
            and vol_x >= BREAKOUT_VOLUME_MULT and close_pos >= 0.6 and tf1h["rsi14"] <= 85):
        return None
    score = 70
    factors = [f"اختراق قمة 48 ساعة بحجم {vol_x:.1f} ضعف"]
    for ok, pts, name in (
        (vol_x >= 5, 10, "حجم استثنائي"),
        (base_pct <= 8, 10, "نطاق ضيق قبل الاختراق"),
        (close_pos >= 0.8, 5, "إغلاق قرب القمة"),
        (tf4h["close"] > tf4h["ema50"], 5, "السعر فوق EMA50 على 4h"),
    ):
        if ok:
            score += pts
            factors.append(name)
    return {
        "score": score,
        "quality_label": "قوي" if score >= 85 else "جيد" if score >= 75 else "متوسط",
        "matched_factors_count": len(factors),
        "total_factors_count": 5,
        "top_factors": factors,
        "setup_type": "بداية انفجار (مخاطرة عالية)",
        "level": level,
        # ATR يتضخم بشمعة الاختراق، لذلك الوقف تحت المستوى مباشرة
        "stop_ref": level - 0.5 * tf1h["atr14"],
    }


def detect_retest(tf4h: Dict[str, Any], tf1h: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """اختراق بحجم قبل 3-30 ساعة، ثم رجوع هادئ إلى المستوى، ثم شمعة ارتداد."""
    candles = tf1h["candles"]
    atr = tf1h["atr14"]
    n = len(candles)
    if n < 80 or atr <= 0:
        return None
    prev, last = candles[-2], candles[-1]
    for i in range(n - 4, n - 31, -1):
        base = candles[i - 48:i]
        level = max(c["high"] for c in base)
        floor = min(c["low"] for c in base)
        avg_vol = sum(c["quote_volume"] for c in base) / len(base)
        brk = candles[i]
        if floor <= 0 or avg_vol <= 0:
            continue
        if not (candles[i - 1]["close"] <= level < brk["close"]
                and (level / floor - 1.0) * 100.0 <= BREAKOUT_MAX_BASE_PCT
                and brk["quote_volume"] >= BREAKOUT_VOLUME_MULT * avg_vol):
            continue
        pull = candles[i + 1:-1]
        low = min(c["low"] for c in pull + [last])
        touched = low <= level + 0.5 * atr
        held = all(c["close"] >= level - 0.5 * atr for c in pull)
        quiet = sum(c["quote_volume"] for c in pull) / len(pull) <= 0.6 * brk["quote_volume"]
        bounce = last["close"] > last["open"] and last["close"] > prev["high"] and last["close"] > level
        near = last["close"] - level <= 1.5 * atr
        if not (touched and held and quiet and bounce and near):
            return None
        score, factors = 75, ["ارتداد من مستوى الاختراق", "تراجع بحجم هادئ"]
        for ok, pts, name in (
            (tf4h["close"] > tf4h["ema50"], 10, "السعر فوق EMA50 على 4h"),
            (tf1h["macd_hist"] > tf1h["macd_hist_prev"], 5, "زخم MACD يتحسن"),
            (last["quote_volume"] > prev["quote_volume"], 5, "حجم الشراء يعود"),
        ):
            if ok:
                score += pts
                factors.append(name)
        return {
            "score": score,
            "quality_label": "قوي" if score >= 85 else "جيد",
            "matched_factors_count": len(factors),
            "total_factors_count": 5,
            "top_factors": factors,
            "setup_type": "إعادة اختبار الاختراق",
            "stop_ref": low - 0.25 * atr,
        }
    return None


def market_filter(strategy: str, btc_1h: List[Dict[str, float]], coin_1h: List[Dict[str, float]]) -> bool:
    """القاع: ممنوع أثناء انهيار BTC. الاتجاه: BTC فوق متوسطه والعملة أقوى منه خلال 24 ساعة."""
    if strategy in ("bottom", "breakout", "retest"):
        return btc_change_ok(btc_1h)
    if len(btc_1h) < 200 or len(coin_1h) < 25:
        return False
    b = [c["close"] for c in btc_1h]
    return b[-1] > ema_series(b, 200)[-1] and coin_1h[-1]["close"] / coin_1h[-25]["close"] >= b[-1] / b[-25]


# =========================
# حجم الصفقة + سجل التوصيات الحقيقي
# =========================
def position_size(risk_pct: float) -> float:
    """حجم يجعل خسارة الوقف = RISK_PER_TRADE_PCT من رأس المال (مع الرسوم والانزلاق)."""
    return round(min(ACCOUNT_SIZE, ACCOUNT_SIZE * RISK_PER_TRADE_PCT / (risk_pct + 0.3)), 2)


def load_journal() -> List[Dict[str, Any]]:
    if not JOURNAL_FILE.exists():
        return []
    # ملف تالف = خطأ صريح، حتى لا يُستبدل السجل أو تتعطل حدود الحماية بصمت
    return json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))


def save_journal(journal: List[Dict[str, Any]]) -> None:
    JOURNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = JOURNAL_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(journal, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(JOURNAL_FILE)


def journal_add(journal: List[Dict[str, Any]], cand: Dict[str, Any], sent: bool, note: str) -> None:
    if any(t["key"] == cand["state_key"] and t["status"] == "open" for t in journal):
        return
    plan = cand["risk_plan"]
    journal.append({
        "key": cand["state_key"], "market": cand["market"], "symbol": cand["symbol"],
        "strategy": cand["score_info"]["strategy"], "sent": sent, "ai": note.split("\n")[0],
        "time_ms": int(time.time() * 1000), "entry": cand["price"] * 1.0005,
        "stop": plan["stop_loss"], "targets": plan["targets"], "status": "open",
    })


def resolve_trade(trade: Dict[str, Any], bars: List[Dict[str, float]], now_ms: int) -> None:
    """نفس قواعد الاختبار التاريخي: الوقف أولاً، بيع أجزاء متساوية، تعادل بعد الهدف الأول، خروج بعد 30 ساعة."""
    fee, slip = 0.001, 0.0005
    entry, stop, targets = trade["entry"], trade["stop"], trade["targets"]
    deadline = trade["time_ms"] + 30 * INTERVAL_MS["1h"]
    bars = [b for b in bars if b["open_time"] >= trade["time_ms"]]
    # فجوة في البيانات (البوت متوقف طويلاً): لا نخمّن النتيجة
    if bars and bars[0]["open_time"] - trade["time_ms"] > 2 * INTERVAL_MS["15m"]:
        trade["status"] = "unknown"
        return
    remaining, gross, nxt = 1.0, 0.0, 0
    done = False
    for bar in bars:
        if bar["open_time"] >= deadline:
            break
        if bar["low"] <= stop:
            gross += remaining * (min(stop, bar["open"]) * (1 - slip) / entry - 1)
            remaining, done = 0.0, True
            break
        while nxt < len(targets) and remaining > 1e-9 and bar["high"] >= targets[nxt]:
            w = remaining if nxt == len(targets) - 1 else min(1.0 / len(targets), remaining)
            gross += w * (max(targets[nxt], bar["open"]) * (1 - slip) / entry - 1)
            remaining -= w
            if nxt == 0:
                stop = max(stop, entry * (1 + 2 * fee))
            nxt += 1
        if remaining <= 1e-9:
            done = True
            break
    if not done:
        inside = [b for b in bars if b["open_time"] < deadline]
        if now_ms < deadline or not inside:
            if now_ms > deadline + 10 * INTERVAL_MS["1d"]:
                trade["status"] = "unknown"
            return
        gross += remaining * (inside[-1]["close"] * (1 - slip) / entry - 1)
    trade.update(status="closed", net_return=gross - 2 * fee, closed_ms=now_ms)


def update_journal(journal: List[Dict[str, Any]]) -> None:
    for t in journal:
        if t["status"] != "open":
            continue
        try:
            resolve_trade(t, fetch_klines(t["market"], t["symbol"], "15m", 1000), int(time.time() * 1000))
        except Exception as exc:
            print(f"Tracking failed {t['key']}: {exc}")


def risk_brake(journal: List[Dict[str, Any]]) -> Optional[str]:
    now = int(time.time() * 1000)
    sent = [t for t in journal if t["sent"]]
    if sum(t["status"] == "open" for t in sent) >= MAX_OPEN_TRADES:
        return "بلغت الحد الأقصى للصفقات المفتوحة"
    losses = sum(t["status"] == "closed" and t["net_return"] <= 0 and now - t["closed_ms"] < INTERVAL_MS["1d"] for t in sent)
    if losses >= MAX_DAILY_LOSSES:
        return f"{losses} خسائر خلال 24 ساعة: إيقاف مؤقت"
    return None


def live_report() -> None:
    journal = load_journal()
    update_journal(journal)
    save_journal(journal)
    groups: Dict[str, List[float]] = {}
    for t in journal:
        if t["status"] != "closed":
            continue
        kind = "مرسلة" if t["sent"] else "مرفوضة من AI"
        groups.setdefault(f"{t['strategy']} | {kind}", []).append(t["net_return"])
    if not groups:
        print("لا توجد صفقات مغلقة بعد.")
    for name, rets in groups.items():
        wins = sum(r > 0 for r in rets)
        print(f"{name}: صفقات {len(rets)} | نجاح {100 * wins / len(rets):.1f}% | متوسط صافي {100 * sum(rets) / len(rets):+.2f}%")


def evaluate_strategy(
    strategy: str, tf4h: Dict[str, Any], tf1h: Dict[str, Any], depth_info: Optional[Dict[str, float]],
    load_confirm: Callable[[], Tuple[List[Dict[str, float]], List[Dict[str, float]]]],
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """استراتيجية واحدة فقط. تُستخدم كما هي في الفحص الحي والاختبار التاريخي.
    load_confirm تُستدعى فقط بعد تحقق الإعداد الأساسي (لتوفير الطلبات)."""
    if strategy == "trend":
        info = score_setup(tf4h, tf1h, depth_info)
        plan = build_risk_plan_with_resistances(tf4h, tf1h) if info else None
    elif strategy == "bottom":
        info = detect_bottom(tf4h, tf1h, depth_info) if BOTTOM_ENABLED else None
        plan = build_risk_plan_with_resistances(tf4h, tf1h, info["stop_ref"]) if info else None
    elif strategy == "breakout":
        info = detect_breakout(tf4h, tf1h) if BREAKOUT_ENABLED else None
        plan = build_risk_plan_with_resistances(tf4h, tf1h, info["stop_ref"]) if info else None
    elif strategy == "retest":
        info = detect_retest(tf4h, tf1h) if RETEST_ENABLED else None
        plan = build_risk_plan_with_resistances(tf4h, tf1h, info["stop_ref"]) if info else None
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    if not info or not plan:
        return None
    c15, c1d = load_confirm()
    if strategy == "breakout":
        ok = bool(c15) and c15[-1]["close"] > info["level"]  # السعر ما زال فوق الاختراق
    elif strategy == "retest":
        m = [c["close"] for c in c15]
        ok = len(m) >= 50 and m[-1] > ema_series(m, 20)[-1]
    else:
        ok = confirm_trend(c15, c1d) if strategy == "trend" else confirm_bottom(c15, c1d, tf4h)
    if not ok:
        return None
    info["strategy"] = strategy
    if strategy in ("trend", "bottom"):
        info["top_factors"] = ["تأكيد 15m و1d"] + info["top_factors"][:5]
    return info, plan


def btc_change_ok(btc_1h: List[Dict[str, float]]) -> bool:
    if len(btc_1h) < 5:
        return False
    return (btc_1h[-1]["close"] / btc_1h[-5]["close"] - 1.0) * 100.0 > -BTC_CRASH_PCT


def build_risk_plan_with_resistances(
    tf4h: Dict[str, Any], tf1h: Dict[str, Any], stop_override: Optional[float] = None
) -> Optional[Dict[str, Any]]:
    """Build an illustrative long plan; reject invalid or excessively wide risk."""
    entry = float(tf1h["close"])
    atr = float(tf1h["atr14"])
    if not math.isfinite(entry) or not math.isfinite(atr) or entry <= 0 or atr <= 0:
        return None

    stop = entry - max(1.5 * atr, entry * 0.008)
    support = tf1h.get("nearest_support")
    if support and support.get("low", entry) < entry and (entry - support["low"]) <= 3.0 * atr:
        stop = min(stop, float(support["low"]) - 0.25 * atr)
    if stop_override is not None:
        # وقف صيد القاع: تحت القاع نفسه
        stop = min(float(stop_override), entry * (1.0 - 0.008))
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
    "إعادة اختبار الاختراق": "Breakout Retest",
    "بداية انفجار (مخاطرة عالية)": "Early Breakout",
    "صيد قاع (ارتداد مؤكد)": "Bottom Reversal",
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
        "أنت محلل فني متشكك، مهمتك البحث عن أسباب فشل إشارة الشراء قبل قبولها. "
        "حلل الشموع الرقمية والمؤشرات وصورة الشارت (4h و1h): بنية السوق، الزخم، الأحجام، "
        "المقاومات القريبة، واحتمال أن يكون الارتداد مؤقتاً (سكين ساقطة). "
        "اختر verdict: buy إذا كانت الأدلة متماسكة، wait إذا ينقصها تأكيد، avoid إذا يوجد خطر واضح. "
        "لا تخترع أسعاراً ولا تعد confidence احتمال ربح مضموناً. أعد JSON فقط: "
        "{\"verdict\": \"buy|wait|avoid\", \"confidence\": 0-100, \"summary_ar\": \"السبب في سطرين مع أهم خطر\"}\n"
    )

    def _last_candles(tf: Dict[str, Any], n: int) -> List[List[float]]:
        return [[c["open"], c["high"], c["low"], c["close"], round(c["quote_volume"])] for c in tf["candles"][-n:]]

    frames = candidate_payload["timeframes"]
    compact_payload = {
        "symbol": candidate_payload["display_name"],
        "market": candidate_payload["market"],
        "setup_type": candidate_payload["score_info"]["setup_type"],
        "technical_score": candidate_payload["score_info"]["score"],
        "top_factors": candidate_payload["score_info"].get("top_factors", []),
        "risk_plan": candidate_payload["risk_plan"],
        "liquidity": candidate_payload["liquidity"],
        "btc_24h_pct": candidate_payload.get("btc_24h_pct"),
        "indicators": {
            k: {x: frames[k][x] for x in ("trend", "rsi14", "macd_hist", "macd_hist_prev", "ema20", "ema50", "atr14", "volume_ratio_vs_avg20")}
            for k in ("4h", "1h")
        },
        "candles_ohlcv": {"4h": _last_candles(frames["4h"], 30), "1h": _last_candles(frames["1h"], 48)},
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
            if parsed.get("verdict") not in ("buy", "wait", "avoid"):
                raise ValueError("Gemini returned no valid verdict")
            try:
                parsed["confidence"] = max(0, min(100, int(parsed.get("confidence", 0))))
            except (TypeError, ValueError, OverflowError):
                parsed["confidence"] = 0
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
        f"<b>إشارة شراء ({STRATEGY_LABELS.get(score_info.get('strategy'), 'اتجاه')}): {html.escape(display_name)} ({html.escape(market)})</b>",
        f"<b>قوة التوافق الفني:</b> {score_info['score']}/100 ({score_info['quality_label']}) — ليست نسبة نجاح أو ضمان ربح",
        f"<b>العوامل الفنية المتحققة:</b> {score_info['matched_factors_count']}/{score_info['total_factors_count']}",
        f"<b>أبرز العوامل:</b>\n{top_strats}",
        f"<b>الإعداد:</b> {html.escape(score_info['setup_type'])}",
        f"<b>الاتجاه:</b> 4h={tf4h['trend']} | 1h={tf1h['trend']}",
        f"<b>المستويات 4h:</b> {_format_tf_sr(tf4h)}",
        f"<b>المستويات 1h:</b> {_format_tf_sr(tf1h)}",
        f"<b>منطقة الدخول:</b> {risk_plan['entry_low']} - {risk_plan['entry_high']}",
        f"<b>وقف الخسارة:</b> {risk_plan['stop_loss']}",
        f"<b>حجم الصفقة المقترح:</b> ${position_size(risk_plan['risk_pct']) * (BREAKOUT_SIZE_FACTOR if score_info.get('strategy') in ('breakout', 'retest') else 1):,.0f}",
        f"<b>الأهداف:</b>\n{targets_lines}",
        f"<b>السيولة:</b> ${liquidity['volume_24h_usd']:,.0f} | سبريد {liquidity['spread_pct']}%",
        f"<b>السعر وقت الإرسال:</b> {liquidity.get('price_now', '-')} (لا تشترِ فوق منطقة الدخول)",
        f"<b>تحليل الذكاء الاصطناعي:</b> {html.escape(summary_ar)}",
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
def review_signal(cand: Dict[str, Any], chart_path: Path, index: int) -> Tuple[bool, str, bool]:
    """يعيد (هل تُرسل، النص، هل يُسجل الرفض). في وضع required كل ما ليس buy صريحاً يُمنع."""
    required = AI_MODE == "required"
    unreviewed = "⚠️ إشارة فنية لم يراجعها الذكاء الاصطناعي."
    if AI_MODE == "off":
        return True, unreviewed, False
    result: Optional[Dict[str, Any]] = None
    reason = "لا يوجد مفتاح Gemini أو تجاوز حد المراجعة"
    if GEMINI_API_KEY and index < max(0, MAX_CANDIDATES_FOR_GEMINI):
        try:
            result = analyze_with_gemini(cand, chart_path=chart_path)
        except Exception as exc:
            reason = f"تعطل Gemini: {type(exc).__name__}"
            print(f"Gemini unavailable for {cand['display_name']}: {exc}")
    verdict = result.get("verdict") if isinstance(result, dict) else None
    if verdict not in ("buy", "wait", "avoid"):
        return (False, reason, False) if required else (True, f"{unreviewed} ({reason})", False)
    label = {"buy": "✅ شراء", "wait": "⏳ انتظار", "avoid": "⛔ تجنب"}[verdict]
    text = f"{label} (ثقة {result.get('confidence', 0)}/100)\n{result.get('summary_ar', '')}"
    passed = verdict == "buy" if required else verdict != "avoid"
    return passed, text, verdict == "avoid"


def cleanup(now: Optional[float] = None) -> None:
    """حذف الشارتات والحالة القديمة، وأرشفة التوصيات المغلقة القديمة. لا يلمس الصفقات المفتوحة."""
    now = now or time.time()
    try:
        if CHARTS_DIR.is_dir():
            for f in CHARTS_DIR.glob("*.png"):
                # صور البوت فقط: تبدأ باسم السوق
                if f.name.startswith(("Spot_", "Alpha_")) and now - f.stat().st_mtime > CHART_KEEP_HOURS * 3600:
                    f.unlink(missing_ok=True)

        state = load_state()
        limit = max(COOLDOWN_MINUTES * 60, 86400)
        fresh = {k: v for k, v in state.items()
                 if isinstance(v, dict) and now - float(v.get("timestamp", 0)) < limit}
        if len(fresh) != len(state):
            save_state(fresh)

        journal = load_journal()
        cutoff_ms = (now - JOURNAL_KEEP_DAYS * 86400) * 1000
        old = [t for t in journal if t["status"] != "open" and t["time_ms"] < cutoff_ms]
        if old:
            archive = JOURNAL_FILE.with_name("signals_archive.csv")
            fields = ["time_ms", "key", "market", "symbol", "strategy", "sent", "ai", "status", "entry", "stop", "net_return", "closed_ms"]
            is_new = not archive.exists()
            with archive.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                if is_new:
                    writer.writeheader()
                writer.writerows(old)
            save_journal([t for t in journal if t not in old])
    except Exception as exc:  # فشل التنظيف لا يوقف الفحص
        print(f"Cleanup failed: {exc}")


def live_price(market: str, symbol: str) -> Optional[float]:
    """أفضل سعر بيع الآن (ما ستشتري به)."""
    try:
        if market == "Alpha":
            res = get_json(f"{ALPHA_BASE_URL}/bapi/defi/v1/public/alpha-trade/fullDepth", params={"symbol": symbol, "limit": 5})
            book = res.get("data") or {}
        else:
            book = get_json(f"{BINANCE_BASE_URL}/api/v3/depth", params={"symbol": symbol, "limit": 5})
        return min(float(a[0]) for a in book["asks"])
    except Exception as exc:
        print(f"Price unavailable {symbol}: {exc}")
        return None


def prefetch(item: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Tuple[Any, Any, Any]]]:
    market, symbol = item["market"], item["symbol"]
    try:
        depth_info = check_spread_and_depth(market, symbol)
        if not depth_info:
            return item, None
        tf4h = analyze_timeframe(fetch_klines(market, symbol, "4h", 240), "4h")
        tf1h = analyze_timeframe(fetch_klines(market, symbol, "1h", 240), "1h")
        return item, (depth_info, tf4h, tf1h)
    except Exception as e:
        print(f"Skip {market}:{symbol}: {e}")
        return item, None


def run_scan_once() -> None:
    print(f"[{datetime.now(timezone.utc).isoformat()}] Scanning Spot + Alpha (15m/1h/4h/1d) | AI_MODE={AI_MODE}")
    cleanup()
    state = load_state()

    all_spot = fetch_spot_usdt_symbols(min(MIN_DAILY_VOLUME_USD, BREAKOUT_MIN_VOLUME_USD))
    spot_symbols = [x for x in all_spot if x["volume_24h_usd"] >= MIN_DAILY_VOLUME_USD]
    alpha_symbols = fetch_alpha_usdt_symbols()
    print(f"Liquid Spot: {len(spot_symbols)} | Liquid Alpha: {len(alpha_symbols)}")

    combined = [{**x, "strategies": ("trend", "bottom", "breakout", "retest")} for x in spot_symbols + alpha_symbols]
    if BREAKOUT_ENABLED:
        # عملات متحركة خارج القائمة الرئيسية: لاستراتيجية الانفجار فقط
        seen = {x["symbol"] for x in combined}
        movers = [x for x in all_spot if x["symbol"] not in seen
                  and x["volume_24h_usd"] >= BREAKOUT_MIN_VOLUME_USD and 3 <= x.get("change_24h_pct", 0) <= 40]
        movers.sort(key=lambda x: x["change_24h_pct"], reverse=True)
        combined += [{**x, "strategies": ("breakout", "retest")} for x in movers[:40]]
    scored_candidates = []
    journal = load_journal()
    update_journal(journal)
    save_journal(journal)
    brake = risk_brake(journal)
    if brake:
        print(brake)
        return
    try:
        btc_1h = fetch_klines("Spot", f"BTC{QUOTE_ASSET}", "1h", 240)
    except Exception as exc:
        print(f"BTC data unavailable, no signals this scan: {exc}")
        return

    # جلب متوازٍ لتقليل مدة الفحص
    with ThreadPoolExecutor(max_workers=max(1, SCAN_WORKERS)) as pool:
        fetched = list(pool.map(prefetch, combined))

    for item, data in fetched:
        if data is None:
            continue
        market = item["market"]
        symbol = item["symbol"]
        depth_info, tf4h, tf1h = data

        cache: List[Any] = []

        def load_confirm() -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
            if not cache:
                cache.append((
                    fetch_klines(market, symbol, "15m", CONFIRM_BARS + 1)[-CONFIRM_BARS:],
                    fetch_klines(market, symbol, "1d", CONFIRM_BARS + 1)[-CONFIRM_BARS:],
                ))
            return cache[0]

        for strategy in item["strategies"]:
            if not market_filter(strategy, btc_1h, tf1h.get("candles", [])):
                continue
            state_key = f"{market}:{symbol}:{strategy}"
            try:
                signal = evaluate_strategy(strategy, tf4h, tf1h, depth_info, load_confirm)
                if not signal:
                    continue
                score_info, risk_plan = signal
                # لا نلاحق: السعر الحالي ابتعد عن منطقة الدخول أو كسر الوقف
                if strategy in ("breakout", "retest") and not (
                        risk_plan["stop_loss"] < item["price"] <= risk_plan["entry_high"] * 1.01):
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
            if risk_brake(journal):
                break
            cand["btc_24h_pct"] = round((btc_1h[-1]["close"] / btc_1h[-25]["close"] - 1) * 100, 2) if len(btc_1h) >= 25 else None
            passed, summary_ar, remember = review_signal(cand, chart_path, alert_index)
            if not passed:
                print(f"Blocked by AI: {cand['display_name']} - {summary_ar}")
                if summary_ar.startswith(("⏳", "⛔")):  # تتبّع وهمي لقياس فائدة Gemini
                    journal_add(journal, cand, False, summary_ar)
                    save_journal(journal)
                if remember:  # رفض صريح فقط؛ الأعطال تعاد محاولتها في الفحص القادم
                    state[cand["state_key"]] = {
                        "timestamp": time.time(),
                        "setup_type": cand["score_info"]["setup_type"],
                        "price": cand["price"],
                    }
                continue
            # السعر لحظة الإرسال، وليس سعر بداية الفحص
            now_price = live_price(cand["market"], cand["symbol"])
            plan = cand["risk_plan"]
            if now_price is None or not (
                    plan["stop_loss"] < now_price <= plan["entry_high"] * (1 + MAX_CHASE_PCT / 100)):
                print(f"Late signal dropped: {cand['display_name']} now={now_price} entry_high={plan['entry_high']}")
                continue
            cand["price"] = now_price
            cand["liquidity"]["price_now"] = now_price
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
                journal_add(journal, cand, True, summary_ar)
                save_journal(journal)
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


def _summarize_trades(trades: List[Dict[str, Any]], capital: float = 1000.0) -> Dict[str, Any]:
    """كل صفقة بكامل رأس المال المتاح (تراكمي). أقصى تراجع يشمل الهبوط أثناء الصفقة."""
    equity, peak, max_dd, wins, gain, loss = 1.0, 1.0, 0.0, 0, 0.0, 0.0
    for t in trades:
        r = t["net_return"]
        max_dd = max(max_dd, 1.0 - equity * (1.0 + min(t["worst_return"], r)) / peak)
        equity *= 1.0 + r
        peak = max(peak, equity)
        max_dd = max(max_dd, 1.0 - equity / peak)
        if r > 0:
            wins, gain = wins + 1, gain + r
        else:
            loss -= r
    n = len(trades)
    return {
        "trades": n,
        "wins": wins,
        "win_rate_pct": round(100.0 * wins / n, 2) if n else 0.0,
        "net_return_pct": round((equity - 1.0) * 100.0, 2),
        "net_profit": round(capital * (equity - 1.0), 2),
        "avg_trade_pct": round(100.0 * sum(t["net_return"] for t in trades) / n, 3) if n else 0.0,
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "profit_factor": round(gain / loss, 2) if loss > 0 else None,
    }


def run_backtest(
    data: Dict[str, List[Dict[str, float]]],
    strategy: str,
    btc_1h: Optional[List[Dict[str, float]]] = None,
    fee_pct: float = 0.001,
    slippage_pct: float = 0.0005,
    capital: float = 1000.0,
) -> Dict[str, Any]:
    """data: {"15m","1h","4h","1d"}. لا يُستخدم إلا الشموع المغلقة وقت القرار."""
    if fee_pct < 0 or slippage_pct < 0:
        raise ValueError("fee_pct and slippage_pct must be non-negative")
    from bisect import bisect_right
    c1h, c4h = data["1h"], data["4h"]
    closes_at = {k: [c["open_time"] + INTERVAL_MS[k] for c in v] for k, v in data.items()}
    btc_close = [c["open_time"] + INTERVAL_MS["1h"] for c in btc_1h or []]

    def closed(k: str, t: int, n: int) -> List[Dict[str, float]]:
        end = bisect_right(closes_at[k], t)
        return data[k][max(0, end - n):end]

    start = None
    for idx in range(239, len(c1h) - 2):
        t = closes_at["1h"][idx]
        if (len(closed("4h", t, 240)) == 240 and len(closed("1d", t, 50)) == 50
                and len(closed("15m", t, CONFIRM_BARS)) == CONFIRM_BARS):
            start = idx
            break
    if start is None:
        return {"note": "بيانات غير كافية", "overall": _summarize_trades([], capital),
                "in_sample": _summarize_trades([], capital), "out_of_sample": _summarize_trades([], capital), "trade_list": []}

    split = start + int((len(c1h) - start) * 0.65)
    trades: List[Dict[str, Any]] = []
    i = start
    while i < len(c1h) - 2:
        t = closes_at["1h"][i]
        if btc_1h is not None:
            end = bisect_right(btc_close, t)
            if not market_filter(strategy, btc_1h[max(0, end - 240):end], c1h[i - 239:i + 1]):
                i += 1
                continue
        signal = evaluate_strategy(
            strategy,
            analyze_timeframe(closed("4h", t, 240), "4h"),
            analyze_timeframe(c1h[i - 239:i + 1], "1h"),
            None,
            lambda: (closed("15m", t, CONFIRM_BARS), closed("1d", t, CONFIRM_BARS)),
        )
        if not signal:
            i += 1
            continue
        _, plan = signal
        entry_idx = i + 1
        entry = c1h[entry_idx]["open"] * (1.0 + slippage_pct)
        stop, targets = plan["stop_loss"], plan["targets"]
        if not (plan["entry_low"] <= entry <= plan["entry_high"]) or not (stop < entry < targets[0]) \
                or (targets[1] - entry) / (entry - stop) < MIN_RR_RATIO:
            i += 1
            continue

        is_train = entry_idx < split
        end = min(entry_idx + 30, split if is_train else len(c1h))
        if end <= entry_idx:
            i += 1
            continue

        remaining, gross, nxt, worst = 1.0, 0.0, 0, -2.0 * fee_pct
        exit_idx, reason = end - 1, "timeout"
        leg = 1.0 / len(targets)
        for j in range(entry_idx, end):
            bar = c1h[j]
            stop_fill = min(stop, bar["open"]) * (1.0 - slippage_pct)
            low = stop_fill if bar["low"] <= stop else bar["low"]
            worst = min(worst, gross + remaining * (low / entry - 1.0) - 2.0 * fee_pct)
            if bar["low"] <= stop:  # تحفظ: الوقف قبل الهدف داخل نفس الشمعة
                gross += remaining * (stop_fill / entry - 1.0)
                remaining, exit_idx, reason = 0.0, j, "stop"
                break
            while nxt < len(targets) and remaining > 1e-9 and bar["high"] >= targets[nxt]:
                fill = max(targets[nxt], bar["open"]) * (1.0 - slippage_pct)
                weight = remaining if nxt == len(targets) - 1 else min(leg, remaining)
                gross += weight * (fill / entry - 1.0)
                remaining -= weight
                if nxt == 0:
                    stop = max(stop, entry * (1.0 + 2.0 * fee_pct))
                nxt += 1
                if remaining > 1e-9 and bar["low"] <= stop:
                    gross += remaining * (min(stop, bar["open"]) * (1.0 - slippage_pct) / entry - 1.0)
                    remaining = 0.0
            if remaining <= 1e-9:
                exit_idx, reason = j, "target" if nxt == len(targets) else "stop_after_tp"
                break
        if remaining > 1e-9:
            gross += remaining * (c1h[exit_idx]["close"] * (1.0 - slippage_pct) / entry - 1.0)

        net = gross - 2.0 * fee_pct
        trades.append({
            "entry_time": datetime.fromtimestamp(c1h[entry_idx]["open_time"] / 1000, tz=timezone.utc).isoformat(),
            "exit_time": datetime.fromtimestamp(closes_at["1h"][exit_idx] / 1000, tz=timezone.utc).isoformat(),
            "entry": round(entry, 8), "exit_reason": reason,
            "net_return": net, "worst_return": min(worst, net),
            "sample": "in" if is_train else "out",
        })
        i = exit_idx + 1

    return {
        "overall": _summarize_trades(trades, capital),
        "in_sample": _summarize_trades([x for x in trades if x["sample"] == "in"], capital),
        "out_of_sample": _summarize_trades([x for x in trades if x["sample"] == "out"], capital),
        "trade_list": trades,
    }


def backtest_report(symbols: List[str], strategies: List[str], hours: int, capital: float, out_dir: Path) -> None:
    """اختبار منفصل لكل (عملة × استراتيجية) مع ملفات CSV."""
    def load(sym: str, interval: str, n: int) -> List[Dict[str, float]]:
        return fetch_klines_paginated("Spot", sym, interval, n)

    out_dir.mkdir(parents=True, exist_ok=True)
    btc = load(f"BTC{QUOTE_ASSET}", "1h", hours)
    summary, all_trades = [], []
    for sym in symbols:
        try:
            data = {"1h": load(sym, "1h", hours), "4h": load(sym, "4h", hours // 4 + 250),
                    "15m": load(sym, "15m", hours * 4 + CONFIRM_BARS), "1d": load(sym, "1d", hours // 24 + CONFIRM_BARS)}
        except Exception as exc:
            print(f"{sym}: تعذر جلب البيانات: {exc}")
            continue
        for strategy in strategies:
            res = run_backtest(data, strategy, btc_1h=btc, capital=capital)
            if res.get("note"):
                print(f"{sym} {strategy}: {res['note']}")
                continue
            for sample in ("overall", "in_sample", "out_of_sample"):
                summary.append({"symbol": sym, "strategy": strategy, "sample": sample, **res[sample]})
            all_trades += [{"symbol": sym, "strategy": strategy, **x} for x in res["trade_list"]]

    for name, rows in (("summary.csv", summary), ("trades.csv", all_trades)):
        if rows:
            with (out_dir / name).open("w", newline="", encoding="utf-8-sig") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            (out_dir / name).unlink(missing_ok=True)

    print(f"\n{'symbol':<12}{'strategy':<10}{'sample':<15}{'trades':>7}{'win%':>8}{'net%':>9}{'profit':>10}{'maxDD%':>8}")
    for r in summary:
        print(f"{r['symbol']:<12}{r['strategy']:<10}{r['sample']:<15}{r['trades']:>7}{r['win_rate_pct']:>8}"
              f"{r['net_return_pct']:>9}{r['net_profit']:>10}{r['max_drawdown_pct']:>8}")
    print(f"\nمحاكاة تاريخية برأس مال {capital} لكل عملة/استراتيجية، بعد رسوم 0.1% وانزلاق 0.05% لكل جهة. "
          f"لا تشمل Gemini ولا دفتر الأوامر. الملفات في: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", action="store_true", help="فحص مستمر كل 15 دقيقة")
    parser.add_argument("--backtest", type=str, default="", help="عملة أو عدة عملات: BTCUSDT,ETHUSDT")
    parser.add_argument("--strategy", choices=["all", "trend", "bottom", "breakout", "retest"], default="all")
    parser.add_argument("--hours", type=int, default=4000, help="عدد شموع الساعة في الاختبار")
    parser.add_argument("--capital", type=float, default=1000.0)
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--report", action="store_true", help="أداء التوصيات الحقيقي")
    args = parser.parse_args()

    if args.report:
        live_report()
    elif args.backtest:
        backtest_report(
            [x.strip().upper() for x in args.backtest.split(",") if x.strip()],
            ["trend", "bottom", "breakout", "retest"] if args.strategy == "all" else [args.strategy],
            args.hours, args.capital, Path(args.report_dir),
        )
    elif args.loop:
        while True:
            try:
                started = time.time()
                run_scan_once()
                print(f"مدة الفحص: {(time.time() - started) / 60:.1f} دقيقة")
            except Exception as exc:
                print(f"Loop error: {exc}")
            # الفحص القادم بعد إغلاق ربع الساعة مباشرة (00 و15 و30 و45)
            time.sleep(900 - time.time() % 900 + 5)
    else:
        run_scan_once()
