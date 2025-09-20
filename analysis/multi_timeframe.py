# analysis/multi_timeframe.py
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from core.base import MarketData, BaseComponent, Event, EventType
from analysis.technical_indicators import TechnicalIndicators
from analysis.fibonacci import FibonacciAnalysis
from analysis.pattern_recognition import PatternRecognition
import logging
import threading

class MultiTimeframeAnalyzer(BaseComponent):
    def __init__(self, config, event_bus, data_provider):
        super().__init__(config, event_bus)
        self.data_provider = data_provider
        self.timeframes = config.trading.timeframes
        self.primary_timeframe = config.trading.primary_timeframe
        self.confirmation_timeframes = config.trading.confirmation_timeframes

        self.technical_indicators = TechnicalIndicators(config)
        self.fibonacci_analysis = FibonacciAnalysis(config)
        self.pattern_recognition = PatternRecognition()

        self.timeframe_data = {tf: {} for tf in self.timeframes}
        self.timeframe_indicators = {tf: {} for tf in self.timeframes}
        self.last_analysis = {}

        self._lock = threading.RLock()

    def initialize(self) -> bool:
        self.event_bus.subscribe(EventType.MARKET_DATA, self._on_market_data)
        self.logger.info("Multi-Timeframe Analyzer initialized")
        return True

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self._thread.start()
        self.logger.info("Multi-Timeframe Analyzer started")

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        self.logger.info("Multi-Timeframe Analyzer stopped")

    def _on_market_data(self, event: Event):
        market_data = event.data
        if isinstance(market_data, MarketData):
            self._update_timeframe_data(market_data)

    def _update_timeframe_data(self, market_data: MarketData):
        with self._lock:
            symbol = market_data.symbol
            timeframe = market_data.timeframe

            if timeframe not in self.timeframe_data:
                return

            if symbol not in self.timeframe_data[timeframe]:
                self.timeframe_data[timeframe][symbol] = []

            self.timeframe_data[timeframe][symbol].append(market_data)

            # Keep only last 200 candles per timeframe
            if len(self.timeframe_data[timeframe][symbol]) > 200:
                self.timeframe_data[timeframe][symbol] = self.timeframe_data[timeframe][symbol][-200:]

    def _analysis_loop(self):
        while self._running:
            try:
                self._perform_analysis()
                threading.Event().wait(5)  # Analyze every 5 seconds
            except Exception as e:
                self.logger.error(f"Error in analysis loop: {e}")
                threading.Event().wait(10)

    def _perform_analysis(self):
        with self._lock:
            for symbol in self._get_active_symbols():
                analysis = self.analyze_symbol(symbol)
                if analysis:
                    self.last_analysis[symbol] = analysis

    def _get_active_symbols(self) -> List[str]:
        symbols = set()
        for timeframe_data in self.timeframe_data.values():
            symbols.update(timeframe_data.keys())
        return list(symbols)

    def analyze_symbol(self, symbol: str) -> Optional[Dict[str, any]]:
        try:
            analysis = {
                "symbol": symbol,
                "timestamp": datetime.now(),
                "timeframes": {},
                "overall_trend": None,
                "confluence_signals": {},
                "risk_assessment": {}
            }

            # Analyze each timeframe
            for timeframe in self.timeframes:
                tf_analysis = self._analyze_timeframe(symbol, timeframe)
                if tf_analysis:
                    analysis["timeframes"][timeframe] = tf_analysis

            if not analysis["timeframes"]:
                return None

            # Determine overall trend
            analysis["overall_trend"] = self._determine_overall_trend(analysis["timeframes"])

            # Find confluence signals
            analysis["confluence_signals"] = self._find_confluence_signals(analysis["timeframes"])

            # Assess risk
            analysis["risk_assessment"] = self._assess_risk(analysis)

            return analysis

        except Exception as e:
            self.logger.error(f"Error analyzing symbol {symbol}: {e}")
            return None

    def _analyze_timeframe(self, symbol: str, timeframe: str) -> Optional[Dict[str, any]]:
        if timeframe not in self.timeframe_data or symbol not in self.timeframe_data[timeframe]:
            return None

        market_data = self.timeframe_data[timeframe][symbol]
        if len(market_data) < 50:  # Need minimum data
            return None

        try:
            # Calculate technical indicators
            indicators = self.technical_indicators.calculate_all_indicators(market_data)
            latest_indicators = self.technical_indicators.get_latest_values(indicators)

            # Fibonacci analysis
            fibonacci_data = self.fibonacci_analysis.get_fibonacci_signals(market_data, market_data[-1].close)

            # Pattern recognition
            patterns = self.pattern_recognition.analyze_patterns(market_data)

            # Trend analysis
            trend = self._analyze_trend(latest_indicators)

            # Momentum analysis
            momentum = self._analyze_momentum(latest_indicators)

            # Support/Resistance
            sr_levels = self._analyze_support_resistance(market_data, latest_indicators)

            analysis = {
                "timeframe": timeframe,
                "latest_indicators": latest_indicators,
                "trend": trend,
                "momentum": momentum,
                "fibonacci": fibonacci_data,
                "patterns": patterns,
                "support_resistance": sr_levels,
                "signal_strength": self._calculate_signal_strength(latest_indicators, patterns),
                "last_price": market_data[-1].close
            }

            return analysis

        except Exception as e:
            self.logger.error(f"Error analyzing {symbol} on {timeframe}: {e}")
            return None

    def _analyze_trend(self, indicators: Dict[str, float]) -> Dict[str, any]:
        trend = {
            "direction": "neutral",
            "strength": 0.0,
            "sma_alignment": False,
            "ema_alignment": False
        }

        sma_fast = indicators.get("sma_fast", float('nan'))
        sma_slow = indicators.get("sma_slow", float('nan'))
        sma_filter = indicators.get("sma_filter", float('nan'))

        ema_fast = indicators.get("ema_fast", float('nan'))
        ema_slow = indicators.get("ema_slow", float('nan'))

        # SMA trend
        if not any(np.isnan([sma_fast, sma_slow, sma_filter])):
            if sma_fast > sma_slow > sma_filter:
                trend["direction"] = "bullish"
                trend["sma_alignment"] = True
            elif sma_fast < sma_slow < sma_filter:
                trend["direction"] = "bearish"
                trend["sma_alignment"] = True

        # EMA confirmation
        if not any(np.isnan([ema_fast, ema_slow])):
            if ema_fast > ema_slow:
                trend["ema_alignment"] = trend["direction"] == "bullish"
            elif ema_fast < ema_slow:
                trend["ema_alignment"] = trend["direction"] == "bearish"

        # Calculate strength
        strength_factors = []
        if trend["sma_alignment"]:
            strength_factors.append(0.4)
        if trend["ema_alignment"]:
            strength_factors.append(0.3)

        # Add MACD confirmation
        macd = indicators.get("macd", float('nan'))
        macd_signal = indicators.get("signal", float('nan'))
        if not any(np.isnan([macd, macd_signal])):
            if (trend["direction"] == "bullish" and macd > macd_signal) or \
               (trend["direction"] == "bearish" and macd < macd_signal):
                strength_factors.append(0.3)

        trend["strength"] = sum(strength_factors)

        return trend

    def _analyze_momentum(self, indicators: Dict[str, float]) -> Dict[str, any]:
        momentum = {
            "rsi_signal": "neutral",
            "stochastic_signal": "neutral",
            "macd_signal": "neutral",
            "overall": "neutral",
            "divergence": False
        }

        # RSI analysis
        rsi = indicators.get("rsi", float('nan'))
        if not np.isnan(rsi):
            if rsi > 70:
                momentum["rsi_signal"] = "overbought"
            elif rsi < 30:
                momentum["rsi_signal"] = "oversold"
            elif 50 < rsi < 70:
                momentum["rsi_signal"] = "bullish"
            elif 30 < rsi < 50:
                momentum["rsi_signal"] = "bearish"

        # Stochastic analysis
        stoch_k = indicators.get("stoch_k", float('nan'))
        stoch_d = indicators.get("stoch_d", float('nan'))
        if not any(np.isnan([stoch_k, stoch_d])):
            if stoch_k > 80 and stoch_d > 80:
                momentum["stochastic_signal"] = "overbought"
            elif stoch_k < 20 and stoch_d < 20:
                momentum["stochastic_signal"] = "oversold"
            elif stoch_k > stoch_d and stoch_k < 80:
                momentum["stochastic_signal"] = "bullish"
            elif stoch_k < stoch_d and stoch_k > 20:
                momentum["stochastic_signal"] = "bearish"

        # MACD analysis
        macd = indicators.get("macd", float('nan'))
        macd_signal = indicators.get("signal", float('nan'))
        macd_histogram = indicators.get("histogram", float('nan'))
        if not any(np.isnan([macd, macd_signal, macd_histogram])):
            if macd > macd_signal and macd_histogram > 0:
                momentum["macd_signal"] = "bullish"
            elif macd < macd_signal and macd_histogram < 0:
                momentum["macd_signal"] = "bearish"

        # Overall momentum
        bullish_signals = sum(1 for signal in [momentum["rsi_signal"], momentum["stochastic_signal"], momentum["macd_signal"]]
                            if signal in ["bullish", "oversold"])
        bearish_signals = sum(1 for signal in [momentum["rsi_signal"], momentum["stochastic_signal"], momentum["macd_signal"]]
                            if signal in ["bearish", "overbought"])

        if bullish_signals > bearish_signals:
            momentum["overall"] = "bullish"
        elif bearish_signals > bullish_signals:
            momentum["overall"] = "bearish"

        return momentum

    def _analyze_support_resistance(self, market_data: List[MarketData], indicators: Dict[str, float]) -> Dict[str, any]:
        sr_levels = {
            "support_levels": [],
            "resistance_levels": [],
            "bollinger_support": None,
            "bollinger_resistance": None,
            "pivot_points": {}
        }

        # Bollinger Bands levels
        bb_upper = indicators.get("bb_upper", float('nan'))
        bb_lower = indicators.get("bb_lower", float('nan'))
        current_price = market_data[-1].close

        if not np.isnan(bb_upper):
            sr_levels["bollinger_resistance"] = bb_upper
        if not np.isnan(bb_lower):
            sr_levels["bollinger_support"] = bb_lower

        # Simple pivot points (yesterday's high, low, close)
        if len(market_data) >= 2:
            prev_candle = market_data[-2]
            pivot = (prev_candle.high + prev_candle.low + prev_candle.close) / 3
            r1 = 2 * pivot - prev_candle.low
            s1 = 2 * pivot - prev_candle.high
            r2 = pivot + (prev_candle.high - prev_candle.low)
            s2 = pivot - (prev_candle.high - prev_candle.low)

            sr_levels["pivot_points"] = {
                "pivot": pivot,
                "r1": r1, "r2": r2,
                "s1": s1, "s2": s2
            }

        return sr_levels

    def _calculate_signal_strength(self, indicators: Dict[str, float], patterns: Dict[str, any]) -> float:
        strength = 0.0

        # Technical indicator signals
        rsi = indicators.get("rsi", 50)
        if 30 <= rsi <= 70:  # Not in extreme territory
            strength += 0.2

        # MACD alignment
        macd = indicators.get("macd", 0)
        macd_signal = indicators.get("signal", 0)
        if abs(macd - macd_signal) > 0.001:  # Clear separation
            strength += 0.2

        # Pattern signals
        if patterns.get("bullish_engulfing") or patterns.get("bearish_engulfing"):
            strength += 0.3

        if patterns.get("latest_hammer") or patterns.get("latest_shooting_star"):
            strength += 0.2

        if patterns.get("triangle") or patterns.get("head_and_shoulders"):
            strength += 0.1

        return min(strength, 1.0)

    def _determine_overall_trend(self, timeframe_analysis: Dict[str, Dict]) -> str:
        if not timeframe_analysis:
            return "neutral"

        # Weight longer timeframes more heavily
        timeframe_weights = {
            "1M": 0.1, "5M": 0.2, "15M": 0.3, "1H": 0.4, "4H": 0.5, "1D": 0.6
        }

        bullish_score = 0.0
        bearish_score = 0.0
        total_weight = 0.0

        for tf, analysis in timeframe_analysis.items():
            weight = timeframe_weights.get(tf, 0.3)
            trend_direction = analysis.get("trend", {}).get("direction", "neutral")
            trend_strength = analysis.get("trend", {}).get("strength", 0.0)

            if trend_direction == "bullish":
                bullish_score += weight * trend_strength
            elif trend_direction == "bearish":
                bearish_score += weight * trend_strength

            total_weight += weight

        if total_weight == 0:
            return "neutral"

        bullish_score /= total_weight
        bearish_score /= total_weight

        if bullish_score > bearish_score and bullish_score > 0.6:
            return "bullish"
        elif bearish_score > bullish_score and bearish_score > 0.6:
            return "bearish"
        else:
            return "neutral"

    def _find_confluence_signals(self, timeframe_analysis: Dict[str, Dict]) -> Dict[str, any]:
        confluence = {
            "bullish_confluence": 0,
            "bearish_confluence": 0,
            "fibonacci_confluence": False,
            "pattern_confluence": False,
            "momentum_alignment": 0
        }

        bullish_count = 0
        bearish_count = 0
        total_timeframes = len(timeframe_analysis)

        for tf, analysis in timeframe_analysis.items():
            # Trend confluence
            trend_direction = analysis.get("trend", {}).get("direction", "neutral")
            if trend_direction == "bullish":
                bullish_count += 1
            elif trend_direction == "bearish":
                bearish_count += 1

            # Momentum confluence
            momentum = analysis.get("momentum", {}).get("overall", "neutral")
            if momentum == "bullish":
                confluence["momentum_alignment"] += 1
            elif momentum == "bearish":
                confluence["momentum_alignment"] -= 1

            # Fibonacci confluence
            fib_signals = analysis.get("fibonacci", {}).get("fibonacci_signals", {})
            if fib_signals.get("near_support") or fib_signals.get("near_resistance"):
                confluence["fibonacci_confluence"] = True

            # Pattern confluence
            patterns = analysis.get("patterns", {})
            if any(patterns.get(key, False) for key in ["bullish_engulfing", "bearish_engulfing", "latest_hammer", "latest_shooting_star"]):
                confluence["pattern_confluence"] = True

        confluence["bullish_confluence"] = bullish_count / total_timeframes if total_timeframes > 0 else 0
        confluence["bearish_confluence"] = bearish_count / total_timeframes if total_timeframes > 0 else 0

        return confluence

    def _assess_risk(self, analysis: Dict[str, any]) -> Dict[str, any]:
        risk = {
            "volatility": "medium",
            "trend_clarity": "unclear",
            "support_distance": None,
            "resistance_distance": None,
            "overall_risk": "medium"
        }

        primary_analysis = analysis["timeframes"].get(self.primary_timeframe)
        if not primary_analysis:
            risk["overall_risk"] = "high"
            return risk

        # Volatility assessment based on ATR
        latest_indicators = primary_analysis.get("latest_indicators", {})
        atr = latest_indicators.get("atr", 0)
        current_price = primary_analysis.get("last_price", 0)

        if atr > 0 and current_price > 0:
            volatility_ratio = atr / current_price
            if volatility_ratio > 0.02:
                risk["volatility"] = "high"
            elif volatility_ratio < 0.005:
                risk["volatility"] = "low"

        # Trend clarity
        overall_trend = analysis.get("overall_trend", "neutral")
        confluence = analysis.get("confluence_signals", {})
        bullish_conf = confluence.get("bullish_confluence", 0)
        bearish_conf = confluence.get("bearish_confluence", 0)

        if max(bullish_conf, bearish_conf) > 0.7:
            risk["trend_clarity"] = "clear"
        elif max(bullish_conf, bearish_conf) < 0.3:
            risk["trend_clarity"] = "unclear"

        # Overall risk assessment
        risk_factors = []
        if risk["volatility"] == "high":
            risk_factors.append("high")
        if risk["trend_clarity"] == "unclear":
            risk_factors.append("high")
        if not confluence.get("fibonacci_confluence") and not confluence.get("pattern_confluence"):
            risk_factors.append("medium")

        if "high" in risk_factors:
            risk["overall_risk"] = "high"
        elif len(risk_factors) > 1:
            risk["overall_risk"] = "medium"
        else:
            risk["overall_risk"] = "low"

        return risk

    def get_analysis(self, symbol: str) -> Optional[Dict[str, any]]:
        with self._lock:
            return self.last_analysis.get(symbol)

    def get_all_analysis(self) -> Dict[str, Dict[str, any]]:
        with self._lock:
            return self.last_analysis.copy()

import numpy as np