# risk_management/risk_manager.py
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from core.base import BaseRiskManager, Signal, Position, Trade, MarketData, Event, EventType
import logging

class AdvancedRiskManager(BaseRiskManager):
    def __init__(self, config, event_bus):
        super().__init__(config, event_bus)
        self.config = config.risk_management
        self.daily_pnl = 0.0
        self.weekly_pnl = 0.0
        self.trade_history = []
        self.risk_metrics = {}
        self.last_reset = datetime.now()

    def initialize(self) -> bool:
        self.event_bus.subscribe(EventType.POSITION_CLOSED, self._on_position_closed)
        self.logger.info("Risk Manager initialized")
        return True

    def start(self):
        self._running = True
        self.logger.info("Risk Manager started")

    def stop(self):
        self._running = False
        self.logger.info("Risk Manager stopped")

    def _on_position_closed(self, event: Event):
        trade = event.data
        if isinstance(trade, Trade):
            self.trade_history.append(trade)
            self._update_pnl_tracking(trade)
            self._calculate_risk_metrics()

    def _update_pnl_tracking(self, trade: Trade):
        self.daily_pnl += trade.pnl
        self.weekly_pnl += trade.pnl

        now = datetime.now()
        if now.date() != self.last_reset.date():
            self.daily_pnl = trade.pnl
            self.last_reset = now

        if (now - self.last_reset).days >= 7:
            self.weekly_pnl = 0.0
            self.last_reset = now

    def calculate_position_size(self, signal: Signal, account_balance: float) -> float:
        if self.config.position_sizing_method == "fixed":
            return self._calculate_fixed_size(account_balance)
        elif self.config.position_sizing_method == "kelly":
            return self._calculate_kelly_size(signal, account_balance)
        elif self.config.position_sizing_method == "volatility":
            return self._calculate_volatility_size(signal, account_balance)
        else:
            return self._calculate_fixed_size(account_balance)

    def _calculate_fixed_size(self, account_balance: float) -> float:
        return account_balance * self.config.max_risk_per_trade

    def _calculate_kelly_size(self, signal: Signal, account_balance: float) -> float:
        if len(self.trade_history) < self.config.kelly_lookback:
            return self._calculate_fixed_size(account_balance)

        recent_trades = self.trade_history[-self.config.kelly_lookback:]

        wins = [t.pnl for t in recent_trades if t.pnl > 0]
        losses = [abs(t.pnl) for t in recent_trades if t.pnl < 0]

        if not wins or not losses:
            return self._calculate_fixed_size(account_balance)

        win_rate = len(wins) / len(recent_trades)
        avg_win = np.mean(wins)
        avg_loss = np.mean(losses)

        if avg_loss == 0:
            return self._calculate_fixed_size(account_balance)

        win_loss_ratio = avg_win / avg_loss
        kelly_percentage = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio

        kelly_percentage = max(0, min(kelly_percentage, self.config.max_risk_per_trade * 2))

        return account_balance * kelly_percentage

    def _calculate_volatility_size(self, signal: Signal, account_balance: float) -> float:
        atr = signal.indicators.get('atr', 0)
        if atr == 0:
            return self._calculate_fixed_size(account_balance)

        risk_amount = account_balance * self.config.max_risk_per_trade
        stop_distance = atr * self.config.stop_loss_atr_multiplier

        if stop_distance == 0:
            return self._calculate_fixed_size(account_balance)

        position_size = risk_amount / stop_distance
        max_size = account_balance * self.config.max_risk_per_trade

        return min(position_size, max_size)

    def calculate_stop_loss(self, signal: Signal) -> Optional[float]:
        atr = signal.indicators.get('atr', 0)

        if atr > 0:
            if signal.direction == "BUY":
                return signal.price - (atr * self.config.stop_loss_atr_multiplier)
            else:
                return signal.price + (atr * self.config.stop_loss_atr_multiplier)

        fallback_percentage = 0.02
        if signal.direction == "BUY":
            return signal.price * (1 - fallback_percentage)
        else:
            return signal.price * (1 + fallback_percentage)

    def calculate_take_profit(self, signal: Signal, stop_loss: float) -> Optional[float]:
        if signal.direction == "BUY":
            risk = signal.price - stop_loss
            return signal.price + (risk * self.config.take_profit_multiplier)
        else:
            risk = stop_loss - signal.price
            return signal.price - (risk * self.config.take_profit_multiplier)

    def update_trailing_stop(self, position: Position, current_price: float, atr: float) -> Optional[float]:
        if not self.config.trailing_stop_enabled or atr == 0:
            return position.stop_loss

        trailing_distance = atr * self.config.trailing_stop_atr_multiplier

        if position.direction == "BUY":
            new_stop = current_price - trailing_distance
            if position.stop_loss is None or new_stop > position.stop_loss:
                return new_stop
        else:
            new_stop = current_price + trailing_distance
            if position.stop_loss is None or new_stop < position.stop_loss:
                return new_stop

        return position.stop_loss

    def validate_trade(self, signal: Signal, current_positions: List[Position]) -> bool:
        if not self._check_risk_limits():
            self.logger.warning("Risk limits exceeded, trade rejected")
            return False

        if len(current_positions) >= self.config.max_concurrent_positions:
            self.logger.warning("Maximum concurrent positions reached")
            return False

        if signal.confidence < 0.6:
            self.logger.warning(f"Signal confidence too low: {signal.confidence}")
            return False

        if signal.risk_reward_ratio < 1.5:
            self.logger.warning(f"Risk/reward ratio too low: {signal.risk_reward_ratio}")
            return False

        correlation_risk = self._check_correlation_risk(signal, current_positions)
        if correlation_risk:
            self.logger.warning("Correlation risk detected")
            return False

        return True

    def check_risk_limits(self, positions: List[Position], trades: List[Trade]) -> Dict[str, bool]:
        limits = {
            "daily_loss": False,
            "weekly_loss": False,
            "max_positions": False,
            "correlation": False
        }

        if abs(self.daily_pnl) > self.config.max_daily_loss:
            limits["daily_loss"] = True

        if abs(self.weekly_pnl) > self.config.max_weekly_loss:
            limits["weekly_loss"] = True

        if len(positions) > self.config.max_concurrent_positions:
            limits["max_positions"] = True

        return limits

    def _check_risk_limits(self) -> bool:
        if abs(self.daily_pnl) > self.config.max_daily_loss:
            return False

        if abs(self.weekly_pnl) > self.config.max_weekly_loss:
            return False

        return True

    def _check_correlation_risk(self, signal: Signal, current_positions: List[Position]) -> bool:
        if len(current_positions) < 2:
            return False

        same_direction_count = sum(1 for pos in current_positions if pos.direction == signal.direction)

        if same_direction_count >= len(current_positions) * 0.8:
            return True

        return False

    def _calculate_risk_metrics(self):
        if len(self.trade_history) < 10:
            return

        pnls = [trade.pnl for trade in self.trade_history[-100:]]  # Last 100 trades

        self.risk_metrics = {
            "total_trades": len(pnls),
            "win_rate": len([p for p in pnls if p > 0]) / len(pnls),
            "average_pnl": np.mean(pnls),
            "total_pnl": sum(pnls),
            "max_drawdown": self._calculate_max_drawdown(pnls),
            "sharpe_ratio": self._calculate_sharpe_ratio(pnls),
            "profit_factor": self._calculate_profit_factor(pnls),
            "max_consecutive_losses": self._calculate_max_consecutive_losses(pnls)
        }

    def _calculate_max_drawdown(self, pnls: List[float]) -> float:
        cumulative = np.cumsum(pnls)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = running_max - cumulative
        return float(np.max(drawdowns))

    def _calculate_sharpe_ratio(self, pnls: List[float], risk_free_rate: float = 0.02) -> float:
        if len(pnls) == 0:
            return 0.0

        returns = np.array(pnls)
        excess_returns = returns - (risk_free_rate / 252)  # Daily risk-free rate

        if np.std(excess_returns) == 0:
            return 0.0

        return float(np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252))

    def _calculate_profit_factor(self, pnls: List[float]) -> float:
        profits = sum([p for p in pnls if p > 0])
        losses = abs(sum([p for p in pnls if p < 0]))

        if losses == 0:
            return float('inf') if profits > 0 else 0.0

        return profits / losses

    def _calculate_max_consecutive_losses(self, pnls: List[float]) -> int:
        max_consecutive = 0
        current_consecutive = 0

        for pnl in pnls:
            if pnl < 0:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0

        return max_consecutive

    def get_risk_report(self) -> Dict[str, any]:
        return {
            "daily_pnl": self.daily_pnl,
            "weekly_pnl": self.weekly_pnl,
            "risk_metrics": self.risk_metrics,
            "active_limits": self.check_risk_limits([], []),
            "last_update": datetime.now()
        }

    def emergency_stop(self) -> bool:
        critical_limits = self.check_risk_limits([], [])

        if any(critical_limits.values()):
            self.logger.critical("EMERGENCY STOP TRIGGERED")
            self.event_bus.publish(Event(
                type=EventType.RISK_LIMIT_HIT,
                data={"limits": critical_limits, "action": "emergency_stop"},
                timestamp=datetime.now()
            ))
            return True

        return False