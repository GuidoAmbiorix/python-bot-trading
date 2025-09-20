# analysis/fibonacci.py
import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.signal import argrelextrema
from core.base import MarketData
import logging

class FibonacciAnalysis:
    def __init__(self, config):
        self.config = config.fibonacci
        self.logger = logging.getLogger(self.__class__.__name__)

    def find_swing_points(self, prices: List[float], order: int = 5) -> Dict[str, List[int]]:
        if len(prices) < order * 2 + 1:
            return {"highs": [], "lows": []}

        prices_array = np.array(prices)

        highs = argrelextrema(prices_array, np.greater, order=order)[0]
        lows = argrelextrema(prices_array, np.less, order=order)[0]

        min_threshold = self.config.min_swing_threshold
        filtered_highs = []
        filtered_lows = []

        for high in highs:
            if high > 0 and high < len(prices) - 1:
                left_low = min(prices[max(0, high - order):high])
                right_low = min(prices[high + 1:min(len(prices), high + order + 1)])
                min_adjacent_low = min(left_low, right_low)

                if (prices[high] - min_adjacent_low) / min_adjacent_low >= min_threshold:
                    filtered_highs.append(high)

        for low in lows:
            if low > 0 and low < len(prices) - 1:
                left_high = max(prices[max(0, low - order):low])
                right_high = max(prices[low + 1:min(len(prices), low + order + 1)])
                max_adjacent_high = max(left_high, right_high)

                if (max_adjacent_high - prices[low]) / prices[low] >= min_threshold:
                    filtered_lows.append(low)

        return {"highs": filtered_highs, "lows": filtered_lows}

    def calculate_fibonacci_retracements(self, high_price: float, low_price: float) -> Dict[str, float]:
        price_range = high_price - low_price
        retracements = {}

        for level in self.config.fib_levels:
            retracements[f"fib_{level:.3f}"] = high_price - (price_range * level)

        return retracements

    def calculate_fibonacci_extensions(self, swing_low: float, swing_high: float, current_low: float) -> Dict[str, float]:
        swing_range = swing_high - swing_low
        extensions = {}

        for level in self.config.fib_extensions:
            extensions[f"fib_ext_{level:.3f}"] = current_low + (swing_range * level)

        return extensions

    def find_most_relevant_swing(self, prices: List[float], swing_points: Dict[str, List[int]],
                                current_index: int) -> Optional[Tuple[int, int, str]]:
        if current_index < 1:
            return None

        recent_highs = [h for h in swing_points["highs"] if h < current_index]
        recent_lows = [l for l in swing_points["lows"] if l < current_index]

        if not recent_highs or not recent_lows:
            return None

        latest_high_idx = max(recent_highs)
        latest_low_idx = max(recent_lows)

        current_price = prices[current_index]

        if latest_high_idx > latest_low_idx:
            trend = "downtrend"
            return latest_high_idx, latest_low_idx, trend
        else:
            trend = "uptrend"
            return latest_low_idx, latest_high_idx, trend

    def get_fibonacci_levels(self, market_data: List[MarketData]) -> Dict[str, float]:
        if len(market_data) < self.config.lookback_periods:
            return {}

        prices = [data.close for data in market_data]
        lookback_data = prices[-self.config.lookback_periods:]

        swing_points = self.find_swing_points(lookback_data)

        if not swing_points["highs"] or not swing_points["lows"]:
            return {}

        current_index = len(lookback_data) - 1
        swing_info = self.find_most_relevant_swing(lookback_data, swing_points, current_index)

        if not swing_info:
            return {}

        point1_idx, point2_idx, trend = swing_info

        high_price = max(lookback_data[point1_idx], lookback_data[point2_idx])
        low_price = min(lookback_data[point1_idx], lookback_data[point2_idx])

        fib_levels = self.calculate_fibonacci_retracements(high_price, low_price)

        if trend == "uptrend":
            swing_low = low_price
            swing_high = high_price
            current_low = min(lookback_data[point2_idx:])
            extensions = self.calculate_fibonacci_extensions(swing_low, swing_high, current_low)
            fib_levels.update(extensions)

        return fib_levels

    def calculate_fibonacci_time_zones(self, market_data: List[MarketData]) -> List[int]:
        fibonacci_numbers = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]

        if len(market_data) < 20:
            return []

        prices = [data.close for data in market_data]
        swing_points = self.find_swing_points(prices)

        if not swing_points["highs"] and not swing_points["lows"]:
            return []

        all_swings = sorted(swing_points["highs"] + swing_points["lows"])

        if len(all_swings) < 2:
            return []

        last_significant_swing = all_swings[-1]
        time_zones = []

        for fib_num in fibonacci_numbers:
            future_index = last_significant_swing + fib_num
            if future_index < len(market_data):
                time_zones.append(future_index)

        return time_zones

    def analyze_fibonacci_confluence(self, current_price: float, fib_levels: Dict[str, float],
                                   tolerance: float = 0.001) -> Dict[str, List[str]]:
        confluence_zones = {"support": [], "resistance": []}

        levels_list = [(name, price) for name, price in fib_levels.items() if not np.isnan(price)]
        levels_list.sort(key=lambda x: x[1])

        for i, (name1, price1) in enumerate(levels_list):
            confluence_group = [name1]

            for j in range(i + 1, len(levels_list)):
                name2, price2 = levels_list[j]
                if abs(price1 - price2) / price1 <= tolerance:
                    confluence_group.append(name2)

            if len(confluence_group) > 1:
                avg_price = np.mean([price for name, price in levels_list
                                   if name in confluence_group])

                if avg_price < current_price:
                    confluence_zones["support"].append({
                        "price": avg_price,
                        "levels": confluence_group,
                        "strength": len(confluence_group)
                    })
                else:
                    confluence_zones["resistance"].append({
                        "price": avg_price,
                        "levels": confluence_group,
                        "strength": len(confluence_group)
                    })

        return confluence_zones

    def get_fibonacci_signals(self, market_data: List[MarketData], current_price: float) -> Dict[str, any]:
        if not self.config.enable_fibonacci:
            return {}

        try:
            fib_levels = self.get_fibonacci_levels(market_data)

            if not fib_levels:
                return {"fibonacci_levels": {}, "fibonacci_signals": {}}

            confluence = self.analyze_fibonacci_confluence(current_price, fib_levels)

            signals = {
                "near_support": False,
                "near_resistance": False,
                "support_strength": 0,
                "resistance_strength": 0,
                "closest_support": None,
                "closest_resistance": None
            }

            tolerance = 0.005  # 0.5% tolerance

            supports = [level for level in fib_levels.values() if level < current_price]
            resistances = [level for level in fib_levels.values() if level > current_price]

            if supports:
                closest_support = max(supports)
                signals["closest_support"] = closest_support
                if abs(current_price - closest_support) / current_price <= tolerance:
                    signals["near_support"] = True

            if resistances:
                closest_resistance = min(resistances)
                signals["closest_resistance"] = closest_resistance
                if abs(current_price - closest_resistance) / current_price <= tolerance:
                    signals["near_resistance"] = True

            for support_zone in confluence["support"]:
                if abs(current_price - support_zone["price"]) / current_price <= tolerance:
                    signals["support_strength"] = max(signals["support_strength"], support_zone["strength"])

            for resistance_zone in confluence["resistance"]:
                if abs(current_price - resistance_zone["price"]) / current_price <= tolerance:
                    signals["resistance_strength"] = max(signals["resistance_strength"], resistance_zone["strength"])

            return {
                "fibonacci_levels": fib_levels,
                "fibonacci_signals": signals,
                "confluence_zones": confluence,
                "time_zones": self.calculate_fibonacci_time_zones(market_data)
            }

        except Exception as e:
            self.logger.error(f"Error in Fibonacci analysis: {e}")
            return {"fibonacci_levels": {}, "fibonacci_signals": {}}