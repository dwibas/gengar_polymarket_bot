"""Strategy engine — Optimized for live trading with CLOB V2.

Key improvements: adaptive volatility (EMA), momentum adjustment,
time decay near resolution, bankroll-proportional Kelly cap,
and configurable aggression presets.
"""

import time
import math
from dataclasses import dataclass, field
from typing import Optional
from collections import deque


@dataclass
class TradeSignal:
    side: str
    confidence: float
    btc_delta_pct: float
    market_price: float
    edge: float
    true_prob: float
    seconds_remaining: float
    kelly_size: float


@dataclass
class StrategyConfig:
    min_edge: float = 0.04
    min_prob: float = 0.78
    entry_window_start: int = 240
    entry_window_end: int = 8
    max_price: float = 0.92
    min_price: float = 0.45
    min_btc_delta: float = 0.05
    kelly_fraction: float = 0.20
    min_bet: float = 5.0
    max_bet: float = 30.0
    max_bet_pct: float = 0.10
    vol_default: float = 0.12
    vol_floor: float = 0.04
    vol_cap: float = 0.35
    vol_ema_alpha: float = 0.3
    momentum_boost: float = 0.02
    anti_momentum_penalty: float = 0.03
    time_decay_start: float = 120
    time_decay_factor: float = 0.5


@dataclass
class HourlyStats:
    hour_start: float = 0.0
    trades: int = 0
    wins: int = 0
    losses: int = 0
    pnl: float = 0.0
    windows_seen: int = 0
    windows_skipped: int = 0
    edges: list = field(default_factory=list)
    deltas: list = field(default_factory=list)
    trade_profits: list = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return (self.wins / self.trades * 100) if self.trades > 0 else 0.0

    @property
    def avg_edge(self) -> float:
        return sum(self.edges) / len(self.edges) if self.edges else 0.0

    @property
    def avg_delta(self) -> float:
        return sum(abs(d) for d in self.deltas) / len(self.deltas) if self.deltas else 0.0

    @property
    def best_trade(self) -> float:
        return max(self.trade_profits) if self.trade_profits else 0.0

    @property
    def worst_trade(self) -> float:
        return min(self.trade_profits) if self.trade_profits else 0.0

    def record_trade(self, edge: float, delta: float):
        self.trades += 1
        self.edges.append(edge)
        self.deltas.append(delta)

    def record_result(self, profit: float, won: bool):
        (self.wins if won else self.losses)
        if won:
            self.wins += 1
        else:
            self.losses += 1
        self.pnl += profit
        self.trade_profits.append(profit)

    def record_window(self, traded: bool):
        self.windows_seen += 1
        if not traded:
            self.windows_skipped += 1

    def reset(self):
        self.hour_start = time.time()
        self.trades = self.wins = self.losses = 0
        self.pnl = 0.0
        self.windows_seen = self.windows_skipped = 0
        self.edges.clear()
        self.deltas.clear()
        self.trade_profits.clear()

    def to_dict(self) -> dict:
        return {"trades": self.trades, "wins": self.wins, "losses": self.losses,
                "win_rate": self.win_rate, "pnl": self.pnl,
                "windows_seen": self.windows_seen, "windows_skipped": self.windows_skipped,
                "avg_edge": self.avg_edge, "avg_delta": self.avg_delta,
                "best_trade": self.best_trade, "worst_trade": self.worst_trade}


@dataclass
class TradingStats:
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    total_pnl: float = 0.0
    bankroll: float = 100.0
    hourly: HourlyStats = field(default_factory=HourlyStats)

    @property
    def win_rate(self) -> float:
        return (self.wins / self.total_trades * 100) if self.total_trades > 0 else 0.0

    def record_win(self, profit: float):
        self.total_trades += 1
        self.wins += 1
        self.total_pnl += profit
        self.bankroll += profit
        self.hourly.record_result(profit, won=True)

    def record_loss(self, loss: float):
        self.total_trades += 1
        self.losses += 1
        self.total_pnl -= abs(loss)
        self.bankroll -= abs(loss)
        self.hourly.record_result(-abs(loss), won=False)

    def to_dict(self) -> dict:
        return {"total_trades": self.total_trades, "wins": self.wins,
                "losses": self.losses, "win_rate": self.win_rate,
                "pnl": self.total_pnl, "bankroll": self.bankroll}


class VolatilityTracker:
    """Tracks realized volatility with EMA + momentum direction."""

    def __init__(self, alpha=0.3, floor=0.04, cap=0.35, default=0.12, max_history=50):
        self.alpha, self.floor, self.cap, self.default = alpha, floor, cap, default
        self._ema_vol: Optional[float] = None
        self._history: deque = deque(maxlen=max_history)
        self._recent_directions: deque = deque(maxlen=10)

    def update(self, window_delta_pct: float):
        abs_delta = abs(window_delta_pct)
        self._history.append(window_delta_pct)
        self._recent_directions.append(1 if window_delta_pct > 0 else -1)
        if self._ema_vol is None:
            self._ema_vol = abs_delta
        else:
            self._ema_vol = self.alpha * abs_delta + (1 - self.alpha) * self._ema_vol

    @property
    def current_vol(self) -> float:
        if self._ema_vol is None:
            return self.default
        return max(self.floor, min(self.cap, self._ema_vol))

    @property
    def momentum_direction(self) -> float:
        if len(self._recent_directions) < 2:
            return 0.0
        return sum(self._recent_directions) / len(self._recent_directions)

    @property
    def has_data(self) -> bool:
        return len(self._history) >= 3


def kelly_bet_size(true_prob, market_price, bankroll, fraction=0.20, min_bet=5.0, max_bet=30.0, max_bet_pct=0.10):
    if market_price <= 0 or market_price >= 1:
        return 0.0
    b = (1.0 - market_price) / market_price
    kelly_f = (b * true_prob - (1.0 - true_prob)) / b
    if kelly_f <= 0:
        return 0.0
    bet = bankroll * kelly_f * fraction
    bet = min(bet, max_bet, bankroll * max_bet_pct)
    return max(bet, min_bet) if bet >= min_bet else 0.0


def estimate_true_probability(btc_delta_pct, seconds_remaining, vol=0.12):
    time_factor = max(seconds_remaining, 1) / 300
    effective_vol = vol * math.sqrt(time_factor)
    if effective_vol == 0:
        return 1.0 if btc_delta_pct > 0 else 0.0
    z_score = abs(btc_delta_pct) / effective_vol
    prob = 0.5 * (1 + math.erf(z_score / math.sqrt(2)))
    return min(max(prob, 0.01), 0.99)


def apply_time_decay(edge, seconds_remaining, config):
    if seconds_remaining >= config.time_decay_start:
        return edge
    decay_progress = 1.0 - (seconds_remaining / config.time_decay_start)
    return edge * max(1.0 - decay_progress * config.time_decay_factor, 0.3)


def apply_momentum_adjustment(edge, btc_delta_pct, vol_tracker, config):
    if vol_tracker is None or not vol_tracker.has_data:
        return edge
    momentum = vol_tracker.momentum_direction
    direction = 1.0 if btc_delta_pct > 0 else -1.0
    if momentum * direction > 0.3:
        return edge + config.momentum_boost
    if momentum * direction < -0.5:
        return edge - config.anti_momentum_penalty
    return edge


def get_skip_reason(btc_price, opening_price, up_market_price, down_market_price, seconds_remaining, config=None, realized_vol=None):
    if config is None:
        config = StrategyConfig()
    if opening_price <= 0:
        return ""
    btc_delta_pct = ((btc_price - opening_price) / opening_price) * 100
    if abs(btc_delta_pct) < config.min_btc_delta:
        return "delta_too_small"
    market_price = up_market_price if btc_delta_pct > 0 else down_market_price
    if market_price > config.max_price or market_price < config.min_price:
        return "price_out_of_range"
    vol = realized_vol if realized_vol is not None else config.vol_default
    true_prob = estimate_true_probability(btc_delta_pct, seconds_remaining, vol=vol)
    if true_prob < config.min_prob:
        return "prob_below_min"
    if true_prob - market_price < config.min_edge:
        return "edge_below_min"
    return ""


def evaluate(btc_price, opening_price, up_market_price, down_market_price, seconds_remaining, bankroll=100.0, config=None, realized_vol=None, vol_tracker=None):
    if config is None:
        config = StrategyConfig()
    if seconds_remaining > config.entry_window_start or seconds_remaining < config.entry_window_end:
        return None
    if opening_price <= 0:
        return None
    btc_delta_pct = ((btc_price - opening_price) / opening_price) * 100
    if abs(btc_delta_pct) < config.min_btc_delta:
        return None
    side = "UP" if btc_delta_pct > 0 else "DOWN"
    market_price = up_market_price if btc_delta_pct > 0 else down_market_price
    if market_price > config.max_price or market_price < config.min_price:
        return None
    if realized_vol is not None:
        vol = realized_vol
    elif vol_tracker is not None and vol_tracker.has_data:
        vol = vol_tracker.current_vol
    else:
        vol = config.vol_default
    vol = max(config.vol_floor, min(config.vol_cap, vol))
    true_prob = estimate_true_probability(btc_delta_pct, seconds_remaining, vol=vol)
    if true_prob < config.min_prob:
        return None
    raw_edge = true_prob - market_price
    if raw_edge < config.min_edge:
        return None
    adjusted_edge = apply_time_decay(raw_edge, seconds_remaining, config)
    adjusted_edge = apply_momentum_adjustment(adjusted_edge, btc_delta_pct, vol_tracker, config)
    if adjusted_edge < config.min_edge * 0.5:
        return None
    bet_size = kelly_bet_size(true_prob, market_price, bankroll, config.kelly_fraction, config.min_bet, config.max_bet, config.max_bet_pct)
    if bet_size <= 0:
        return None
    return TradeSignal(side=side, confidence=min(adjusted_edge / 0.10, 1.0), btc_delta_pct=btc_delta_pct, market_price=market_price, edge=adjusted_edge, true_prob=true_prob, seconds_remaining=seconds_remaining, kelly_size=bet_size)


def get_conservative_config():
    return StrategyConfig(min_edge=0.06, min_prob=0.82, min_btc_delta=0.08, kelly_fraction=0.15, max_bet=20.0, max_bet_pct=0.06, entry_window_end=15)

def get_balanced_config():
    return StrategyConfig()

def get_aggressive_config():
    return StrategyConfig(min_edge=0.03, min_prob=0.72, min_btc_delta=0.04, kelly_fraction=0.30, max_bet=50.0, max_bet_pct=0.15, max_price=0.95, min_price=0.35, entry_window_start=270, entry_window_end=5)
