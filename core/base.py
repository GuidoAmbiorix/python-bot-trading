# core/base.py
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
import logging
import threading
import queue

@dataclass
class Market:
    symbol: str
    position: Tuple[int, int]
    timeframe: str = "5M"
    is_active: bool = True

@dataclass
class Signal:
    symbol: str
    direction: str  # "BUY", "SELL", "CLOSE"
    strength: float  # 0.0 to 1.0
    price: float
    timestamp: datetime
    indicators: Dict[str, Any]
    confidence: float
    risk_reward_ratio: float
    strategy_name: str

@dataclass
class Position:
    symbol: str
    direction: str
    entry_price: float
    size: float
    entry_time: datetime
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    current_price: Optional[float] = None
    unrealized_pnl: float = 0.0
    is_open: bool = True

@dataclass
class Trade:
    symbol: str
    direction: str
    entry_price: float
    exit_price: float
    size: float
    entry_time: datetime
    exit_time: datetime
    pnl: float
    commission: float
    strategy_name: str
    exit_reason: str

@dataclass
class MarketData:
    symbol: str
    timeframe: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

class EventType:
    MARKET_DATA = "market_data"
    SIGNAL_GENERATED = "signal_generated"
    POSITION_OPENED = "position_opened"
    POSITION_CLOSED = "position_closed"
    RISK_LIMIT_HIT = "risk_limit_hit"
    ERROR_OCCURRED = "error_occurred"

@dataclass
class Event:
    type: str
    data: Any
    timestamp: datetime

class EventBus:
    def __init__(self):
        self._subscribers = {}
        self._lock = threading.Lock()

    def subscribe(self, event_type: str, callback):
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            self._subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: str, callback):
        with self._lock:
            if event_type in self._subscribers:
                try:
                    self._subscribers[event_type].remove(callback)
                except ValueError:
                    pass

    def publish(self, event: Event):
        with self._lock:
            if event.type in self._subscribers:
                for callback in self._subscribers[event.type]:
                    try:
                        callback(event)
                    except Exception as e:
                        logging.error(f"Error in event callback: {e}")

class BaseComponent(ABC):
    def __init__(self, config, event_bus: EventBus):
        self.config = config
        self.event_bus = event_bus
        self.logger = logging.getLogger(self.__class__.__name__)
        self._running = False
        self._thread = None

    @abstractmethod
    def initialize(self) -> bool:
        pass

    @abstractmethod
    def start(self):
        pass

    @abstractmethod
    def stop(self):
        pass

    def is_running(self) -> bool:
        return self._running

class BaseStrategy(ABC):
    def __init__(self, name: str, config, event_bus: EventBus):
        self.name = name
        self.config = config
        self.event_bus = event_bus
        self.logger = logging.getLogger(f"Strategy.{name}")

    @abstractmethod
    def analyze(self, market_data: List[MarketData], indicators: Dict[str, Any]) -> Optional[Signal]:
        pass

    @abstractmethod
    def should_close_position(self, position: Position, current_data: MarketData, indicators: Dict[str, Any]) -> bool:
        pass

class BaseDataProvider(BaseComponent):
    @abstractmethod
    def get_latest_price(self, symbol: str) -> Optional[float]:
        pass

    @abstractmethod
    def get_historical_data(self, symbol: str, timeframe: str, periods: int) -> List[MarketData]:
        pass

class BaseExecutor(BaseComponent):
    @abstractmethod
    def execute_order(self, signal: Signal, position_size: float) -> bool:
        pass

    @abstractmethod
    def close_position(self, position: Position) -> bool:
        pass

class BaseRiskManager(BaseComponent):
    @abstractmethod
    def calculate_position_size(self, signal: Signal, account_balance: float) -> float:
        pass

    @abstractmethod
    def validate_trade(self, signal: Signal, current_positions: List[Position]) -> bool:
        pass

    @abstractmethod
    def check_risk_limits(self, positions: List[Position], trades: List[Trade]) -> Dict[str, bool]:
        pass

class DataQueue:
    def __init__(self, maxsize: int = 1000):
        self._queue = queue.Queue(maxsize=maxsize)
        self._lock = threading.Lock()

    def put(self, item: Any, timeout: Optional[float] = None):
        try:
            self._queue.put(item, timeout=timeout)
        except queue.Full:
            self._queue.get_nowait()
            self._queue.put(item, timeout=timeout)

    def get(self, timeout: Optional[float] = None) -> Any:
        return self._queue.get(timeout=timeout)

    def empty(self) -> bool:
        return self._queue.empty()

    def size(self) -> int:
        return self._queue.qsize()

class StateManager:
    def __init__(self):
        self._state = {}
        self._lock = threading.RLock()

    def set(self, key: str, value: Any):
        with self._lock:
            self._state[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._state.get(key, default)

    def update(self, updates: Dict[str, Any]):
        with self._lock:
            self._state.update(updates)

    def get_all(self) -> Dict[str, Any]:
        with self._lock:
            return self._state.copy()

    def clear(self):
        with self._lock:
            self._state.clear()