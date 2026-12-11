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

    setup_type = "استمرار صاعد" if tf4h["trend"] == "صاعد" and tf1h["close"] > tf1h["ema50"] else "ارتداد من قاع/دعم محتمل"
    return {
        "all_three_passed": True,
        "setup_type": setup_type,
        "strategy_1_support_trendline": {
            "passed": s1_passed,
            "near_support": near_hr_support,
            "ascending_trendline": ascending_trendline,
            "dist_1h_support_pct": tf1h["dist_to_nearest_support_pct"],
        },
        "strategy_2_momentum_candle": {
            "passed": s2_passed,
            "rsi_1h": tf1h["rsi14"],
            "rsi_15m": tf15m["rsi14"],
            "reclaimed_15m_ema20": ema_reclaim_15m,
            "bullish_candle_or_engulfing": candle_confirm,
        },
        "strategy_3_volume_orderbook": {
            "passed": s3_passed,
            "vol_ratio_15m": tf15m["volume_ratio_vs_avg20"],
            "vol_ratio_1h": tf1h["volume_ratio_vs_avg20"],
            "bid_ask_ratio": depth_info["bid_ask_ratio"],
        },
    }


def analyze_with_gemini(candidate_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY missing")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    system_prompt = (
        "أنت محلل فني محترف للعملات الرقمية. لا تنفذ صفقات. "
        "لديك عملة حققت 3 استراتيجيات معاً (الدعم وخطوط الاتجاه، تأكيد الزخم والشموع، حجم التداول ودفتر الأوامر). "
        "راجع الأطر الثلاثة (4h, 1h, 15m). أعد JSON فقط:\n"
        '{"should_alert": true/false, "setup_type": "...", "confidence": 1-10, '
        '"entry_zone": "...", "stop_loss": "...", "targets": ["...", "..."], "summary_ar": "..."}'
    )
    body = {
        "contents": [{"role": "user", "parts": [{"text": f"{system_prompt}\n{json.dumps(candidate_payload, ensure_ascii=False)}"}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    resp = requests.post(url, json=body, timeout=30)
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


def send_telegram_alert(display_name: str, market: str, price: float, liquidity: Dict[str, Any], confluence: Dict[str, Any], analysis: Dict[str, Any]) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"Telegram not configured: {display_name}")
        return
    s1 = confluence["strategy_1_support_trendline"]
    s2 = confluence["strategy_2_momentum_candle"]
    s3 = confluence["strategy_3_volume_orderbook"]
    targets_str = " | ".join(str(t) for t in analysis.get("targets", []))
    lines = [
        f"<b>فرصة شراء (توافق 3/3): {display_name}</b>",
        f"<b>السوق:</b> Binance {market} | <b>الإعداد:</b> {analysis.get('setup_type')} | <b>التقييم:</b> {analysis.get('confidence')}/10",
        f"1) الدعم/الترند: بعد {s1['dist_1h_support_pct']}%",
        f"2) الزخم/الشموع: RSI 1h={s2['rsi_1h']} | 15m={s2['rsi_15m']}",
        f"3) الحجم/الدفتر: حجم 15m x{s3['vol_ratio_15m']} | شراء/بيع {s3['bid_ask_ratio']}",
        f"<b>السعر:</b> {price}",
        f"<b>الدخول:</b> {analysis.get('entry_zone')}",
        f"<b>الوقف:</b> {analysis.get('stop_loss')}",
        f"<b>الأهداف:</b> {targets_str}",
        f"<b>السيولة:</b> ${liquidity['volume_24h_usd']:,.0f} | سبريد {liquidity['spread_pct']}%",
        f"<b>تحليل Gemini:</b> {analysis.get('summary_ar')}",
    ]
    msg = "\n".join(lines)
    tg_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    resp = requests.post(tg_url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()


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
            if not depth_info:
                continue
            tf4h = find_independent_sr_and_trendline(fetch_klines(market, symbol, "4h", 120))
            tf1h = find_independent_sr_and_trendline(fetch_klines(market, symbol, "1h", 120))
            tf15m = find_independent_sr_and_trendline(fetch_klines(market, symbol, "15m", 120))
            confluence = evaluate_three_strategies(tf4h, tf1h, tf15m, depth_info)
            if not confluence:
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
                "liquidity": {"volume_24h_usd": round(item["volume_24h_usd"], 2), **depth_info},
                "timeframes": {"4h": tf4h, "1h": tf1h, "15m": tf15m},
            })
            if len(gemini_candidates) >= MAX_CANDIDATES_FOR_GEMINI:
                break
        except Exception as e:
            print(f"Skip {state_key}: {e}")

    print(f"Candidates for Gemini: {len(gemini_candidates)}")
    for cand in gemini_candidates:
        try:
            analysis = analyze_with_gemini(cand)
            if not analysis:
                continue
            if analysis.get("should_alert") and int(analysis.get("confidence", 0)) >= 7:
                setup_type = analysis.get("setup_type", cand["confluence_3_of_3"]["setup_type"])
                if not should_suppress_alert(state, cand["state_key"], setup_type, cand["price"]):
                    send_telegram_alert(
                        cand["display_name"],
                        cand["market"],
                        cand["price"],
                        cand["liquidity"],
                        cand["confluence_3_of_3"],
                        analysis,
                    )
                    state[cand["state_key"]] = {"timestamp": time.time(), "setup_type": setup_type, "price": cand["price"]}
                    print(f"Alert sent: {cand['display_name']}")
            time.sleep(4)
        except Exception as e:
            print(f"Gemini error for {cand['display_name']}: {e}")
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