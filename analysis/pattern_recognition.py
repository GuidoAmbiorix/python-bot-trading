# analysis/pattern_recognition.py
import numpy as np
from typing import List, Dict, Tuple, Optional
from core.base import MarketData
import logging

class PatternRecognition:
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def is_doji(self, candle: MarketData, body_threshold: float = 0.1) -> bool:
        body_size = abs(candle.close - candle.open)
        total_range = candle.high - candle.low

        if total_range == 0:
            return False

        return (body_size / total_range) <= body_threshold

    def is_hammer(self, candle: MarketData, body_ratio: float = 0.3, shadow_ratio: float = 2.0) -> bool:
        body_size = abs(candle.close - candle.open)
        lower_shadow = min(candle.open, candle.close) - candle.low
        upper_shadow = candle.high - max(candle.open, candle.close)
        total_range = candle.high - candle.low

        if total_range == 0 or body_size == 0:
            return False

        body_ratio_actual = body_size / total_range
        lower_shadow_ratio = lower_shadow / body_size if body_size > 0 else 0

        return (body_ratio_actual <= body_ratio and
                lower_shadow_ratio >= shadow_ratio and
                upper_shadow <= body_size)

    def is_shooting_star(self, candle: MarketData, body_ratio: float = 0.3, shadow_ratio: float = 2.0) -> bool:
        body_size = abs(candle.close - candle.open)
        lower_shadow = min(candle.open, candle.close) - candle.low
        upper_shadow = candle.high - max(candle.open, candle.close)
        total_range = candle.high - candle.low

        if total_range == 0 or body_size == 0:
            return False

        body_ratio_actual = body_size / total_range
        upper_shadow_ratio = upper_shadow / body_size if body_size > 0 else 0

        return (body_ratio_actual <= body_ratio and
                upper_shadow_ratio >= shadow_ratio and
                lower_shadow <= body_size)

    def is_engulfing_bullish(self, prev_candle: MarketData, current_candle: MarketData) -> bool:
        prev_bearish = prev_candle.close < prev_candle.open
        current_bullish = current_candle.close > current_candle.open

        if not (prev_bearish and current_bullish):
            return False

        return (current_candle.open < prev_candle.close and
                current_candle.close > prev_candle.open)

    def is_engulfing_bearish(self, prev_candle: MarketData, current_candle: MarketData) -> bool:
        prev_bullish = prev_candle.close > prev_candle.open
        current_bearish = current_candle.close < current_candle.open

        if not (prev_bullish and current_bearish):
            return False

        return (current_candle.open > prev_candle.close and
                current_candle.close < prev_candle.open)

    def detect_support_resistance(self, market_data: List[MarketData],
                                 window: int = 10,
                                 min_touches: int = 2) -> Dict[str, List[float]]:
        if len(market_data) < window * 2:
            return {"support": [], "resistance": []}

        highs = [data.high for data in market_data]
        lows = [data.low for data in market_data]

        support_levels = []
        resistance_levels = []

        for i in range(window, len(market_data) - window):
            local_min = min(lows[i - window:i + window + 1])
            local_max = max(highs[i - window:i + window + 1])

            if lows[i] == local_min:
                touches = sum(1 for low in lows[i - window:] if abs(low - lows[i]) / lows[i] < 0.01)
                if touches >= min_touches:
                    support_levels.append(lows[i])

            if highs[i] == local_max:
                touches = sum(1 for high in highs[:i + window] if abs(high - highs[i]) / highs[i] < 0.01)
                if touches >= min_touches:
                    resistance_levels.append(highs[i])

        return {
            "support": list(set(support_levels)),
            "resistance": list(set(resistance_levels))
        }

    def detect_trend_line(self, market_data: List[MarketData], line_type: str = "support") -> Optional[Tuple[float, float]]:
        if len(market_data) < 20:
            return None

        if line_type == "support":
            points = [(i, data.low) for i, data in enumerate(market_data)]
        else:
            points = [(i, data.high) for i, data in enumerate(market_data)]

        points.sort(key=lambda x: x[1])

        if line_type == "resistance":
            points.reverse()

        best_line = None
        max_touches = 0

        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                x1, y1 = points[i]
                x2, y2 = points[j]

                if x2 == x1:
                    continue

                slope = (y2 - y1) / (x2 - x1)
                intercept = y1 - slope * x1

                touches = 0
                for k, (x, y) in enumerate(points):
                    expected_y = slope * x + intercept
                    if abs(y - expected_y) / y < 0.02:
                        touches += 1

                if touches > max_touches and touches >= 3:
                    max_touches = touches
                    best_line = (slope, intercept)

        return best_line

    def detect_triangle_pattern(self, market_data: List[MarketData]) -> Optional[Dict[str, any]]:
        if len(market_data) < 30:
            return None

        support_line = self.detect_trend_line(market_data, "support")
        resistance_line = self.detect_trend_line(market_data, "resistance")

        if not support_line or not resistance_line:
            return None

        support_slope, support_intercept = support_line
        resistance_slope, resistance_intercept = resistance_line

        pattern_type = None
        if abs(support_slope) < 0.001 and abs(resistance_slope) < 0.001:
            pattern_type = "rectangle"
        elif support_slope > 0 and resistance_slope < 0:
            pattern_type = "symmetrical_triangle"
        elif support_slope > 0 and abs(resistance_slope) < 0.001:
            pattern_type = "ascending_triangle"
        elif abs(support_slope) < 0.001 and resistance_slope < 0:
            pattern_type = "descending_triangle"

        if pattern_type:
            convergence_x = (resistance_intercept - support_intercept) / (support_slope - resistance_slope)
            convergence_y = support_slope * convergence_x + support_intercept

            return {
                "type": pattern_type,
                "support_line": support_line,
                "resistance_line": resistance_line,
                "convergence_point": (convergence_x, convergence_y),
                "breakout_level_up": resistance_slope * len(market_data) + resistance_intercept,
                "breakout_level_down": support_slope * len(market_data) + support_intercept
            }

        return None

    def detect_head_and_shoulders(self, market_data: List[MarketData]) -> Optional[Dict[str, any]]:
        if len(market_data) < 50:
            return None

        highs = [data.high for data in market_data]

        peaks = []
        for i in range(10, len(highs) - 10):
            if highs[i] == max(highs[i-10:i+11]):
                peaks.append((i, highs[i]))

        if len(peaks) < 3:
            return None

        for i in range(len(peaks) - 2):
            left_shoulder = peaks[i]
            head = peaks[i + 1]
            right_shoulder = peaks[i + 2]

            left_height = left_shoulder[1]
            head_height = head[1]
            right_height = right_shoulder[1]

            if (head_height > left_height and head_height > right_height and
                abs(left_height - right_height) / left_height < 0.05):

                neckline_left = min(market_data[left_shoulder[0]:head[0]], key=lambda x: x.low)
                neckline_right = min(market_data[head[0]:right_shoulder[0]], key=lambda x: x.low)

                neckline_level = (neckline_left.low + neckline_right.low) / 2

                return {
                    "type": "head_and_shoulders",
                    "left_shoulder": left_shoulder,
                    "head": head,
                    "right_shoulder": right_shoulder,
                    "neckline": neckline_level,
                    "target": neckline_level - (head_height - neckline_level)
                }

        return None

    def detect_double_top_bottom(self, market_data: List[MarketData], pattern_type: str = "top") -> Optional[Dict[str, any]]:
        if len(market_data) < 30:
            return None

        if pattern_type == "top":
            values = [data.high for data in market_data]
            comparator = max
        else:
            values = [data.low for data in market_data]
            comparator = min

        peaks = []
        window = 5

        for i in range(window, len(values) - window):
            if values[i] == comparator(values[i-window:i+window+1]):
                peaks.append((i, values[i]))

        if len(peaks) < 2:
            return None

        for i in range(len(peaks) - 1):
            first_peak = peaks[i]
            second_peak = peaks[i + 1]

            height_diff = abs(first_peak[1] - second_peak[1])
            avg_height = (first_peak[1] + second_peak[1]) / 2

            if height_diff / avg_height < 0.02:
                valley_start = first_peak[0]
                valley_end = second_peak[0]

                if pattern_type == "top":
                    valley_value = min(values[valley_start:valley_end])
                    target = valley_value - (avg_height - valley_value)
                else:
                    valley_value = max(values[valley_start:valley_end])
                    target = valley_value + (valley_value - avg_height)

                return {
                    "type": f"double_{pattern_type}",
                    "first_peak": first_peak,
                    "second_peak": second_peak,
                    "valley_level": valley_value,
                    "target": target
                }

        return None

    def analyze_patterns(self, market_data: List[MarketData]) -> Dict[str, any]:
        if len(market_data) < 5:
            return {}

        patterns = {}

        try:
            latest_candle = market_data[-1]
            patterns["latest_doji"] = self.is_doji(latest_candle)
            patterns["latest_hammer"] = self.is_hammer(latest_candle)
            patterns["latest_shooting_star"] = self.is_shooting_star(latest_candle)

            if len(market_data) >= 2:
                prev_candle = market_data[-2]
                patterns["bullish_engulfing"] = self.is_engulfing_bullish(prev_candle, latest_candle)
                patterns["bearish_engulfing"] = self.is_engulfing_bearish(prev_candle, latest_candle)

            sr_levels = self.detect_support_resistance(market_data)
            patterns["support_resistance"] = sr_levels

            triangle = self.detect_triangle_pattern(market_data)
            if triangle:
                patterns["triangle"] = triangle

            head_shoulders = self.detect_head_and_shoulders(market_data)
            if head_shoulders:
                patterns["head_and_shoulders"] = head_shoulders

            double_top = self.detect_double_top_bottom(market_data, "top")
            if double_top:
                patterns["double_top"] = double_top

            double_bottom = self.detect_double_top_bottom(market_data, "bottom")
            if double_bottom:
                patterns["double_bottom"] = double_bottom

        except Exception as e:
            self.logger.error(f"Error in pattern analysis: {e}")

        return patterns