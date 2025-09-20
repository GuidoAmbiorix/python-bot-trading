# analysis/technical_indicators.py
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.signal import argrelextrema
from core.base import MarketData
import logging

class TechnicalIndicators:
    def __init__(self, config):
        self.config = config.technical_indicators
        self.logger = logging.getLogger(self.__class__.__name__)

    def calculate_sma(self, prices: List[float], period: int) -> List[float]:
        if len(prices) < period:
            return [np.nan] * len(prices)

        sma = []
        for i in range(len(prices)):
            if i < period - 1:
                sma.append(np.nan)
            else:
                sma.append(np.mean(prices[i - period + 1:i + 1]))
        return sma

    def calculate_ema(self, prices: List[float], period: int) -> List[float]:
        if len(prices) < period:
            return [np.nan] * len(prices)

        multiplier = 2 / (period + 1)
        ema = [np.nan] * (period - 1)
        ema.append(np.mean(prices[:period]))

        for i in range(period, len(prices)):
            ema.append((prices[i] * multiplier) + (ema[i - 1] * (1 - multiplier)))

        return ema

    def calculate_rsi(self, prices: List[float], period: int = None) -> List[float]:
        period = period or self.config.rsi_period
        if len(prices) < period + 1:
            return [np.nan] * len(prices)

        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gains = []
        avg_losses = []
        rsi = [np.nan] * (period)

        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])

        if avg_loss == 0:
            rsi.append(100)
        else:
            rs = avg_gain / avg_loss
            rsi.append(100 - (100 / (1 + rs)))

        for i in range(period + 1, len(prices)):
            avg_gain = ((avg_gain * (period - 1)) + gains[i - 1]) / period
            avg_loss = ((avg_loss * (period - 1)) + losses[i - 1]) / period

            if avg_loss == 0:
                rsi.append(100)
            else:
                rs = avg_gain / avg_loss
                rsi.append(100 - (100 / (1 + rs)))

        return rsi

    def calculate_macd(self, prices: List[float], fast: int = None, slow: int = None, signal: int = None) -> Dict[str, List[float]]:
        fast = fast or self.config.macd_fast
        slow = slow or self.config.macd_slow
        signal = signal or self.config.macd_signal

        ema_fast = self.calculate_ema(prices, fast)
        ema_slow = self.calculate_ema(prices, slow)

        macd_line = [f - s if not (np.isnan(f) or np.isnan(s)) else np.nan
                     for f, s in zip(ema_fast, ema_slow)]

        signal_line = self.calculate_ema([x for x in macd_line if not np.isnan(x)], signal)
        signal_line = [np.nan] * (len(macd_line) - len(signal_line)) + signal_line

        histogram = [m - s if not (np.isnan(m) or np.isnan(s)) else np.nan
                     for m, s in zip(macd_line, signal_line)]

        return {
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram
        }

    def calculate_bollinger_bands(self, prices: List[float], period: int = None, std_dev: float = None) -> Dict[str, List[float]]:
        period = period or self.config.bb_period
        std_dev = std_dev or self.config.bb_std_dev

        sma = self.calculate_sma(prices, period)

        upper = []
        lower = []

        for i in range(len(prices)):
            if i < period - 1:
                upper.append(np.nan)
                lower.append(np.nan)
            else:
                std = np.std(prices[i - period + 1:i + 1])
                upper.append(sma[i] + (std * std_dev))
                lower.append(sma[i] - (std * std_dev))

        return {
            "upper": upper,
            "middle": sma,
            "lower": lower
        }

    def calculate_atr(self, highs: List[float], lows: List[float], closes: List[float], period: int = None) -> List[float]:
        period = period or self.config.atr_period

        if len(highs) < 2:
            return [np.nan] * len(highs)

        true_ranges = []
        for i in range(1, len(highs)):
            tr1 = highs[i] - lows[i]
            tr2 = abs(highs[i] - closes[i - 1])
            tr3 = abs(lows[i] - closes[i - 1])
            true_ranges.append(max(tr1, tr2, tr3))

        atr = [np.nan]
        if len(true_ranges) >= period:
            atr.extend(self.calculate_sma(true_ranges, period))
        else:
            atr.extend([np.nan] * len(true_ranges))

        return atr

    def calculate_stochastic(self, highs: List[float], lows: List[float], closes: List[float],
                           k_period: int = 14, d_period: int = 3) -> Dict[str, List[float]]:
        if len(highs) < k_period:
            return {"k": [np.nan] * len(highs), "d": [np.nan] * len(highs)}

        k_values = []

        for i in range(len(closes)):
            if i < k_period - 1:
                k_values.append(np.nan)
            else:
                period_high = max(highs[i - k_period + 1:i + 1])
                period_low = min(lows[i - k_period + 1:i + 1])

                if period_high == period_low:
                    k_values.append(50)
                else:
                    k = ((closes[i] - period_low) / (period_high - period_low)) * 100
                    k_values.append(k)

        d_values = self.calculate_sma([k for k in k_values if not np.isnan(k)], d_period)
        d_values = [np.nan] * (len(k_values) - len(d_values)) + d_values

        return {"k": k_values, "d": d_values}

    def calculate_williams_r(self, highs: List[float], lows: List[float], closes: List[float], period: int = 14) -> List[float]:
        if len(highs) < period:
            return [np.nan] * len(highs)

        williams_r = []

        for i in range(len(closes)):
            if i < period - 1:
                williams_r.append(np.nan)
            else:
                period_high = max(highs[i - period + 1:i + 1])
                period_low = min(lows[i - period + 1:i + 1])

                if period_high == period_low:
                    williams_r.append(-50)
                else:
                    wr = ((period_high - closes[i]) / (period_high - period_low)) * -100
                    williams_r.append(wr)

        return williams_r

    def calculate_volume_indicators(self, prices: List[float], volumes: List[float]) -> Dict[str, List[float]]:
        if len(prices) != len(volumes) or len(prices) < 2:
            return {"obv": [np.nan] * len(prices), "vwap": [np.nan] * len(prices)}

        obv = [0]
        for i in range(1, len(prices)):
            if prices[i] > prices[i - 1]:
                obv.append(obv[-1] + volumes[i])
            elif prices[i] < prices[i - 1]:
                obv.append(obv[-1] - volumes[i])
            else:
                obv.append(obv[-1])

        vwap = []
        cumulative_volume = 0
        cumulative_price_volume = 0

        for i in range(len(prices)):
            cumulative_volume += volumes[i]
            cumulative_price_volume += prices[i] * volumes[i]

            if cumulative_volume > 0:
                vwap.append(cumulative_price_volume / cumulative_volume)
            else:
                vwap.append(np.nan)

        return {"obv": obv, "vwap": vwap}

    def calculate_all_indicators(self, market_data: List[MarketData]) -> Dict[str, List[float]]:
        if not market_data:
            return {}

        closes = [data.close for data in market_data]
        highs = [data.high for data in market_data]
        lows = [data.low for data in market_data]
        volumes = [data.volume for data in market_data]

        indicators = {}

        try:
            indicators["sma_fast"] = self.calculate_sma(closes, self.config.sma_fast)
            indicators["sma_slow"] = self.calculate_sma(closes, self.config.sma_slow)
            indicators["sma_filter"] = self.calculate_sma(closes, self.config.sma_filter)
            indicators["ema_fast"] = self.calculate_ema(closes, self.config.sma_fast)
            indicators["ema_slow"] = self.calculate_ema(closes, self.config.sma_slow)

            indicators["rsi"] = self.calculate_rsi(closes)

            macd_data = self.calculate_macd(closes)
            indicators.update(macd_data)

            bb_data = self.calculate_bollinger_bands(closes)
            indicators.update({f"bb_{k}": v for k, v in bb_data.items()})

            indicators["atr"] = self.calculate_atr(highs, lows, closes)

            stoch_data = self.calculate_stochastic(highs, lows, closes)
            indicators.update({f"stoch_{k}": v for k, v in stoch_data.items()})

            indicators["williams_r"] = self.calculate_williams_r(highs, lows, closes)

            volume_data = self.calculate_volume_indicators(closes, volumes)
            indicators.update(volume_data)

        except Exception as e:
            self.logger.error(f"Error calculating indicators: {e}")

        return indicators

    def get_latest_values(self, indicators: Dict[str, List[float]]) -> Dict[str, float]:
        latest = {}
        for name, values in indicators.items():
            if values and not np.isnan(values[-1]):
                latest[name] = values[-1]
            else:
                latest[name] = np.nan
        return latest