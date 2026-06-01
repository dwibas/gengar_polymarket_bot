"""Market discovery for Polymarket 5-minute BTC Up/Down markets.

Compatible with CLOB V2. The Gamma API is unchanged between V1 and V2.
V2 notes: includes neg_risk and tick_size fields needed for order options.
"""

import time
import json
import urllib.request
from dataclasses import dataclass
from typing import Optional


GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"
PERIOD_SECONDS = {5: 300, 15: 900}


@dataclass
class MarketWindow:
    slug: str
    condition_id: str
    token_id_up: str
    token_id_down: str
    window_start: int
    window_end: int
    opening_price: Optional[float] = None
    up_price: float = 0.50
    down_price: float = 0.50
    neg_risk: bool = False
    tick_size: str = "0.01"

    @property
    def seconds_remaining(self) -> float:
        return max(0, self.window_end - time.time())


def current_window_ts(period_minutes: int = 5) -> int:
    period = PERIOD_SECONDS[period_minutes]
    now = int(time.time())
    return now - (now % period)


def next_window_ts(period_minutes: int = 5) -> int:
    period = PERIOD_SECONDS[period_minutes]
    return current_window_ts(period_minutes) + period


def market_slug(period_minutes: int = 5, window_ts: int = None) -> str:
    ts = window_ts or current_window_ts(period_minutes)
    return f"btc-updown-{period_minutes}m-{ts}"


def fetch_market_by_slug(slug: str) -> Optional[dict]:
    try:
        url = f"{GAMMA_API}/events?slug={slug}"
        req = urllib.request.Request(url, headers={"User-Agent": "PolyBot/2.0"})
        resp = urllib.request.urlopen(req, timeout=10)
        data = json.loads(resp.read().decode())
        if data and len(data) > 0:
            return data[0]
        return None
    except Exception as e:
        print(f"[market] Failed to fetch {slug}: {e}")
        return None


def fetch_tick_size(token_id: str) -> str:
    try:
        url = f"{CLOB_API}/tick-size/{token_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "PolyBot/2.0"})
        resp = urllib.request.urlopen(req, timeout=5)
        data = json.loads(resp.read().decode())
        return str(data.get("minimum_tick_size", "0.01"))
    except Exception:
        return "0.01"


def extract_token_ids(event_data: dict) -> tuple[str, str]:
    markets = event_data.get("markets", [])
    if len(markets) < 1:
        raise ValueError("No markets found in event data")
    market = markets[0]
    clob_tokens = market.get("clobTokenIds", [])
    if isinstance(clob_tokens, str):
        clob_tokens = json.loads(clob_tokens)
    if len(clob_tokens) < 2:
        raise ValueError(f"Expected 2 token IDs, got {len(clob_tokens)}")
    outcomes = market.get("outcomes", "")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    token_up = None
    token_down = None
    for i, outcome in enumerate(outcomes):
        if outcome.lower() == "up":
            token_up = clob_tokens[i]
        elif outcome.lower() == "down":
            token_down = clob_tokens[i]
    if token_up is None:
        token_up = clob_tokens[0]
    if token_down is None:
        token_down = clob_tokens[1]
    return token_up, token_down


def get_current_market(period_minutes: int = 5) -> Optional[MarketWindow]:
    wts = current_window_ts(period_minutes)
    slug = market_slug(period_minutes, wts)
    period = PERIOD_SECONDS[period_minutes]
    event = fetch_market_by_slug(slug)
    if not event:
        return None
    try:
        token_up, token_down = extract_token_ids(event)
    except ValueError as e:
        print(f"[market] {e}")
        return None
    market_data = event.get("markets", [{}])[0]
    condition_id = market_data.get("conditionId", "")
    neg_risk = event.get("negRisk", False) or market_data.get("negRisk", False)
    outcome_prices = market_data.get("outcomePrices", "")
    if isinstance(outcome_prices, str) and outcome_prices:
        outcome_prices = json.loads(outcome_prices)
    outcomes = market_data.get("outcomes", "")
    if isinstance(outcomes, str) and outcomes:
        outcomes = json.loads(outcomes)
    up_price = 0.50
    down_price = 0.50
    if isinstance(outcomes, list) and isinstance(outcome_prices, list):
        for i, outcome in enumerate(outcomes):
            if i < len(outcome_prices):
                if outcome.lower() == "up":
                    up_price = float(outcome_prices[i])
                elif outcome.lower() == "down":
                    down_price = float(outcome_prices[i])
    tick_size = fetch_tick_size(token_up)
    return MarketWindow(
        slug=slug, condition_id=condition_id,
        token_id_up=token_up, token_id_down=token_down,
        window_start=wts, window_end=wts + period,
        up_price=up_price, down_price=down_price,
        neg_risk=neg_risk, tick_size=tick_size,
    )


if __name__ == "__main__":
    print(f"Current window ts: {current_window_ts()}")
    print(f"Market slug: {market_slug()}")
    print(f"Next window in: {next_window_ts() - time.time():.0f}s")
    market = get_current_market()
    if market:
        print(f"\nActive market: {market.slug}")
        print(f"Token UP:   {market.token_id_up[:20]}...")
        print(f"Token DOWN: {market.token_id_down[:20]}...")
        print(f"Neg Risk:   {market.neg_risk}")
        print(f"Tick Size:  {market.tick_size}")
        print(f"Closes in:  {market.seconds_remaining:.0f}s")
    else:
        print("\nNo active market found (may be between windows)")
