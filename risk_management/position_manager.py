# risk_management/position_manager.py
from typing import Dict, List, Optional
from datetime import datetime
from core.base import Position, Trade, MarketData, Event, EventType, BaseComponent
import logging

class PositionManager(BaseComponent):
    def __init__(self, config, event_bus):
        super().__init__(config, event_bus)
        self.positions: Dict[str, Position] = {}
        self.closed_positions: List[Trade] = []
        self.risk_manager = None

    def initialize(self) -> bool:
        self.event_bus.subscribe(EventType.MARKET_DATA, self._on_market_data)
        self.logger.info("Position Manager initialized")
        return True

    def start(self):
        self._running = True
        self.logger.info("Position Manager started")

    def stop(self):
        self._running = False
        self.logger.info("Position Manager stopped")

    def set_risk_manager(self, risk_manager):
        self.risk_manager = risk_manager

    def open_position(self, symbol: str, direction: str, entry_price: float,
                     size: float, stop_loss: float = None, take_profit: float = None) -> str:
        position_id = f"{symbol}_{direction}_{datetime.now().timestamp()}"

        position = Position(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            size=size,
            entry_time=datetime.now(),
            stop_loss=stop_loss,
            take_profit=take_profit,
            is_open=True
        )

        self.positions[position_id] = position

        self.event_bus.publish(Event(
            type=EventType.POSITION_OPENED,
            data=position,
            timestamp=datetime.now()
        ))

        self.logger.info(f"Position opened: {position_id} - {direction} {size} {symbol} @ {entry_price}")
        return position_id

    def close_position(self, position_id: str, exit_price: float, exit_reason: str = "manual") -> Optional[Trade]:
        if position_id not in self.positions:
            self.logger.error(f"Position {position_id} not found")
            return None

        position = self.positions[position_id]

        if not position.is_open:
            self.logger.warning(f"Position {position_id} is already closed")
            return None

        pnl = self._calculate_pnl(position, exit_price)
        commission = self._calculate_commission(position.size, exit_price)

        trade = Trade(
            symbol=position.symbol,
            direction=position.direction,
            entry_price=position.entry_price,
            exit_price=exit_price,
            size=position.size,
            entry_time=position.entry_time,
            exit_time=datetime.now(),
            pnl=pnl - commission,
            commission=commission,
            strategy_name="main_strategy",
            exit_reason=exit_reason
        )

        position.is_open = False
        self.closed_positions.append(trade)
        del self.positions[position_id]

        self.event_bus.publish(Event(
            type=EventType.POSITION_CLOSED,
            data=trade,
            timestamp=datetime.now()
        ))

        self.logger.info(f"Position closed: {position_id} - PnL: {trade.pnl:.2f}, Reason: {exit_reason}")
        return trade

    def update_position(self, position_id: str, current_price: float, market_data: MarketData = None):
        if position_id not in self.positions:
            return

        position = self.positions[position_id]
        position.current_price = current_price
        position.unrealized_pnl = self._calculate_pnl(position, current_price)

        if self.risk_manager and market_data:
            atr = getattr(market_data, 'atr', 0)
            if hasattr(market_data, 'indicators') and market_data.indicators:
                atr = market_data.indicators.get('atr', 0)

            if atr > 0:
                new_stop = self.risk_manager.update_trailing_stop(position, current_price, atr)
                if new_stop != position.stop_loss:
                    position.stop_loss = new_stop
                    self.logger.info(f"Trailing stop updated for {position_id}: {new_stop}")

    def check_exit_conditions(self, position_id: str, current_price: float) -> Optional[str]:
        if position_id not in self.positions:
            return None

        position = self.positions[position_id]

        if position.stop_loss:
            if position.direction == "BUY" and current_price <= position.stop_loss:
                return "stop_loss"
            elif position.direction == "SELL" and current_price >= position.stop_loss:
                return "stop_loss"

        if position.take_profit:
            if position.direction == "BUY" and current_price >= position.take_profit:
                return "take_profit"
            elif position.direction == "SELL" and current_price <= position.take_profit:
                return "take_profit"

        return None

    def _on_market_data(self, event: Event):
        market_data = event.data
        if not isinstance(market_data, MarketData):
            return

        positions_to_close = []

        for position_id, position in self.positions.items():
            if position.symbol == market_data.symbol:
                self.update_position(position_id, market_data.close, market_data)

                exit_reason = self.check_exit_conditions(position_id, market_data.close)
                if exit_reason:
                    positions_to_close.append((position_id, market_data.close, exit_reason))

        for position_id, exit_price, exit_reason in positions_to_close:
            self.close_position(position_id, exit_price, exit_reason)

    def _calculate_pnl(self, position: Position, exit_price: float) -> float:
        if position.direction == "BUY":
            return (exit_price - position.entry_price) * position.size
        else:
            return (position.entry_price - exit_price) * position.size

    def _calculate_commission(self, size: float, price: float) -> float:
        commission_rate = 0.0005  # 0.05% per trade
        return size * price * commission_rate

    def get_open_positions(self) -> List[Position]:
        return list(self.positions.values())

    def get_position_by_symbol(self, symbol: str) -> List[Position]:
        return [pos for pos in self.positions.values() if pos.symbol == symbol]

    def get_total_exposure(self) -> Dict[str, float]:
        exposure = {}
        for position in self.positions.values():
            symbol = position.symbol
            if symbol not in exposure:
                exposure[symbol] = 0.0

            position_value = position.size * (position.current_price or position.entry_price)
            if position.direction == "BUY":
                exposure[symbol] += position_value
            else:
                exposure[symbol] -= position_value

        return exposure

    def get_unrealized_pnl(self) -> float:
        return sum(pos.unrealized_pnl for pos in self.positions.values())

    def close_all_positions(self, reason: str = "emergency"):
        positions_to_close = list(self.positions.keys())

        for position_id in positions_to_close:
            position = self.positions[position_id]
            exit_price = position.current_price or position.entry_price
            self.close_position(position_id, exit_price, reason)

        self.logger.warning(f"All positions closed due to: {reason}")

    def get_position_summary(self) -> Dict[str, any]:
        open_positions = len(self.positions)
        total_unrealized = self.get_unrealized_pnl()
        total_exposure = sum(abs(exp) for exp in self.get_total_exposure().values())

        return {
            "open_positions": open_positions,
            "total_unrealized_pnl": total_unrealized,
            "total_exposure": total_exposure,
            "positions_by_symbol": {symbol: len(positions)
                                  for symbol, positions in
                                  self._group_positions_by_symbol().items()},
            "last_update": datetime.now()
        }

    def _group_positions_by_symbol(self) -> Dict[str, List[Position]]:
        grouped = {}
        for position in self.positions.values():
            if position.symbol not in grouped:
                grouped[position.symbol] = []
            grouped[position.symbol].append(position)
        return grouped