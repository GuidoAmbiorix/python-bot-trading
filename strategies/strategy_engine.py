# strategies/strategy_engine.py
import numpy as np
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from core.base import BaseStrategy, MarketData, Signal
from analysis.fibonacci import FibonacciAnalysis
from analysis.pattern_recognition import PatternRecognition
import logging

class AdvancedTradingStrategy(BaseStrategy):
    def __init__(self, name: str, config, event_bus):
        super().__init__(name, config, event_bus)
        self.fibonacci_analysis = FibonacciAnalysis(config)
        self.pattern_recognition = PatternRecognition()
        self.signal_history = []
        self.min_signal_strength = 0.6

    def analyze(self, market_data: List[MarketData], indicators: Dict[str, Any]) -> Optional[Signal]:
        """Main analysis method that combines multiple strategies"""
        if len(market_data) < 50:
            return None

        try:
            latest_data = market_data[-1]
            current_price = latest_data.close

            # Get analysis from different modules
            multi_timeframe_analysis = indicators.get('multi_timeframe_analysis', {})
            fibonacci_data = self.fibonacci_analysis.get_fibonacci_signals(market_data, current_price)
            patterns = self.pattern_recognition.analyze_patterns(market_data)
            latest_indicators = indicators.get('latest_indicators', {})

            # Calculate individual signal components
            trend_signal = self._analyze_trend_signals(multi_timeframe_analysis, latest_indicators)
            momentum_signal = self._analyze_momentum_signals(latest_indicators, patterns)
            fibonacci_signal = self._analyze_fibonacci_signals(fibonacci_data, current_price)
            pattern_signal = self._analyze_pattern_signals(patterns)
            volume_signal = self._analyze_volume_signals(market_data, latest_indicators)
            risk_reward_signal = self._analyze_risk_reward(current_price, latest_indicators)

            # ML prediction if available
            ml_signal = indicators.get('ml_prediction', {})

            # Combine all signals
            combined_signal = self._combine_signals({
                'trend': trend_signal,
                'momentum': momentum_signal,
                'fibonacci': fibonacci_signal,
                'patterns': pattern_signal,
                'volume': volume_signal,
                'risk_reward': risk_reward_signal,
                'ml': ml_signal
            })

            if combined_signal and combined_signal['strength'] >= self.min_signal_strength:
                signal = Signal(
                    symbol=latest_data.symbol,
                    direction=combined_signal['direction'],
                    strength=combined_signal['strength'],
                    price=current_price,
                    timestamp=datetime.now(),
                    indicators=latest_indicators,
                    confidence=combined_signal['confidence'],
                    risk_reward_ratio=combined_signal['risk_reward_ratio'],
                    strategy_name=self.name
                )

                self.signal_history.append(signal)
                return signal

            return None

        except Exception as e:
            self.logger.error(f"Error in strategy analysis: {e}")
            return None

    def _analyze_trend_signals(self, mtf_analysis: Dict, indicators: Dict) -> Dict[str, Any]:
        """Analyze trend-based signals"""
        signal = {'direction': None, 'strength': 0.0, 'confidence': 0.0}

        try:
            # Multi-timeframe trend analysis
            overall_trend = mtf_analysis.get('overall_trend', 'neutral')
            confluence = mtf_analysis.get('confluence_signals', {})

            bullish_confluence = confluence.get('bullish_confluence', 0)
            bearish_confluence = confluence.get('bearish_confluence', 0)

            # Moving average signals
            sma_fast = indicators.get('sma_fast', 0)
            sma_slow = indicators.get('sma_slow', 0)
            sma_filter = indicators.get('sma_filter', 0)

            trend_strength = 0.0

            # Strong bullish trend
            if (overall_trend == 'bullish' and bullish_confluence > 0.7 and
                sma_fast > sma_slow > sma_filter):
                signal['direction'] = 'BUY'
                trend_strength = 0.8 + (bullish_confluence - 0.7) * 0.2

            # Strong bearish trend
            elif (overall_trend == 'bearish' and bearish_confluence > 0.7 and
                  sma_fast < sma_slow < sma_filter):
                signal['direction'] = 'SELL'
                trend_strength = 0.8 + (bearish_confluence - 0.7) * 0.2

            # Medium strength signals
            elif overall_trend == 'bullish' and bullish_confluence > 0.5:
                signal['direction'] = 'BUY'
                trend_strength = 0.5 + (bullish_confluence - 0.5) * 0.3

            elif overall_trend == 'bearish' and bearish_confluence > 0.5:
                signal['direction'] = 'SELL'
                trend_strength = 0.5 + (bearish_confluence - 0.5) * 0.3

            signal['strength'] = trend_strength
            signal['confidence'] = bullish_confluence if signal['direction'] == 'BUY' else bearish_confluence

        except Exception as e:
            self.logger.error(f"Error in trend analysis: {e}")

        return signal

    def _analyze_momentum_signals(self, indicators: Dict, patterns: Dict) -> Dict[str, Any]:
        """Analyze momentum-based signals"""
        signal = {'direction': None, 'strength': 0.0, 'confidence': 0.0}

        try:
            rsi = indicators.get('rsi', 50)
            macd = indicators.get('macd', 0)
            macd_signal = indicators.get('signal', 0)
            stoch_k = indicators.get('stoch_k', 50)
            stoch_d = indicators.get('stoch_d', 50)

            momentum_score = 0

            # RSI momentum
            if 30 < rsi < 40:  # Oversold recovery
                momentum_score += 1
            elif 60 < rsi < 70:  # Strong but not overbought
                momentum_score += 1
            elif rsi > 70:  # Overbought
                momentum_score -= 1
            elif rsi < 30:  # Oversold
                momentum_score -= 1

            # MACD momentum
            if macd > macd_signal and macd > 0:
                momentum_score += 1
            elif macd < macd_signal and macd < 0:
                momentum_score -= 1

            # Stochastic momentum
            if stoch_k > stoch_d and stoch_k < 80:
                momentum_score += 0.5
            elif stoch_k < stoch_d and stoch_k > 20:
                momentum_score -= 0.5

            # Candlestick patterns
            if patterns.get('bullish_engulfing') or patterns.get('latest_hammer'):
                momentum_score += 1
            elif patterns.get('bearish_engulfing') or patterns.get('latest_shooting_star'):
                momentum_score -= 1

            # Determine signal
            if momentum_score >= 2:
                signal['direction'] = 'BUY'
                signal['strength'] = min(momentum_score / 3, 1.0)
            elif momentum_score <= -2:
                signal['direction'] = 'SELL'
                signal['strength'] = min(abs(momentum_score) / 3, 1.0)

            signal['confidence'] = signal['strength']

        except Exception as e:
            self.logger.error(f"Error in momentum analysis: {e}")

        return signal

    def _analyze_fibonacci_signals(self, fibonacci_data: Dict, current_price: float) -> Dict[str, Any]:
        """Analyze Fibonacci-based signals"""
        signal = {'direction': None, 'strength': 0.0, 'confidence': 0.0}

        try:
            fib_signals = fibonacci_data.get('fibonacci_signals', {})

            near_support = fib_signals.get('near_support', False)
            near_resistance = fib_signals.get('near_resistance', False)
            support_strength = fib_signals.get('support_strength', 0)
            resistance_strength = fib_signals.get('resistance_strength', 0)

            # Support bounce signal
            if near_support and support_strength >= 2:
                signal['direction'] = 'BUY'
                signal['strength'] = 0.6 + (support_strength - 2) * 0.1
                signal['confidence'] = signal['strength']

            # Resistance rejection signal
            elif near_resistance and resistance_strength >= 2:
                signal['direction'] = 'SELL'
                signal['strength'] = 0.6 + (resistance_strength - 2) * 0.1
                signal['confidence'] = signal['strength']

        except Exception as e:
            self.logger.error(f"Error in Fibonacci analysis: {e}")

        return signal

    def _analyze_pattern_signals(self, patterns: Dict) -> Dict[str, Any]:
        """Analyze chart pattern signals"""
        signal = {'direction': None, 'strength': 0.0, 'confidence': 0.0}

        try:
            pattern_score = 0

            # Reversal patterns
            if patterns.get('head_and_shoulders'):
                pattern_score -= 2
            elif patterns.get('double_top'):
                pattern_score -= 1.5
            elif patterns.get('double_bottom'):
                pattern_score += 1.5

            # Continuation patterns
            triangle = patterns.get('triangle')
            if triangle:
                pattern_type = triangle.get('type')
                if pattern_type == 'ascending_triangle':
                    pattern_score += 1
                elif pattern_type == 'descending_triangle':
                    pattern_score -= 1

            # Support/Resistance breaks
            sr_levels = patterns.get('support_resistance', {})
            if sr_levels:
                # This would require more sophisticated analysis
                pass

            # Determine signal
            if pattern_score >= 1.5:
                signal['direction'] = 'BUY'
                signal['strength'] = min(pattern_score / 2, 1.0)
            elif pattern_score <= -1.5:
                signal['direction'] = 'SELL'
                signal['strength'] = min(abs(pattern_score) / 2, 1.0)

            signal['confidence'] = signal['strength']

        except Exception as e:
            self.logger.error(f"Error in pattern analysis: {e}")

        return signal

    def _analyze_volume_signals(self, market_data: List[MarketData], indicators: Dict) -> Dict[str, Any]:
        """Analyze volume-based signals"""
        signal = {'direction': None, 'strength': 0.0, 'confidence': 0.0}

        try:
            if len(market_data) < 20:
                return signal

            current_volume = market_data[-1].volume
            avg_volume = np.mean([md.volume for md in market_data[-20:]])

            volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1

            # Volume confirmation
            if volume_ratio > 1.5:  # High volume
                # Check price direction
                recent_return = (market_data[-1].close - market_data[-2].close) / market_data[-2].close

                if recent_return > 0.001:  # Positive price movement with high volume
                    signal['direction'] = 'BUY'
                    signal['strength'] = min((volume_ratio - 1.5) / 2, 0.5)
                elif recent_return < -0.001:  # Negative price movement with high volume
                    signal['direction'] = 'SELL'
                    signal['strength'] = min((volume_ratio - 1.5) / 2, 0.5)

            signal['confidence'] = signal['strength']

        except Exception as e:
            self.logger.error(f"Error in volume analysis: {e}")

        return signal

    def _analyze_risk_reward(self, current_price: float, indicators: Dict) -> Dict[str, Any]:
        """Analyze risk-reward potential"""
        analysis = {'risk_reward_ratio': 0.0, 'stop_distance': 0.0, 'target_distance': 0.0}

        try:
            atr = indicators.get('atr', 0)
            bb_upper = indicators.get('bb_upper', 0)
            bb_lower = indicators.get('bb_lower', 0)

            if atr > 0:
                # Use ATR for stop loss distance
                stop_distance = atr * 2
                target_distance = atr * 3  # 1.5:1 risk-reward

                analysis['stop_distance'] = stop_distance
                analysis['target_distance'] = target_distance
                analysis['risk_reward_ratio'] = target_distance / stop_distance

            elif bb_upper > 0 and bb_lower > 0:
                # Use Bollinger Bands for support/resistance
                band_width = bb_upper - bb_lower
                stop_distance = band_width * 0.3
                target_distance = band_width * 0.5

                analysis['stop_distance'] = stop_distance
                analysis['target_distance'] = target_distance
                analysis['risk_reward_ratio'] = target_distance / stop_distance

        except Exception as e:
            self.logger.error(f"Error in risk-reward analysis: {e}")

        return analysis

    def _combine_signals(self, signals: Dict[str, Dict]) -> Optional[Dict[str, Any]]:
        """Combine multiple signal sources into final signal"""
        try:
            # Weight different signal sources
            weights = {
                'trend': 0.25,
                'momentum': 0.20,
                'fibonacci': 0.15,
                'patterns': 0.15,
                'volume': 0.10,
                'ml': 0.15
            }

            buy_score = 0.0
            sell_score = 0.0
            total_weight = 0.0

            for signal_type, signal_data in signals.items():
                if signal_type not in weights:
                    continue

                weight = weights[signal_type]
                direction = signal_data.get('direction')
                strength = signal_data.get('strength', 0)

                if direction == 'BUY':
                    buy_score += weight * strength
                elif direction == 'SELL':
                    sell_score += weight * strength

                total_weight += weight

            # Normalize scores
            if total_weight > 0:
                buy_score /= total_weight
                sell_score /= total_weight

            # Determine final signal
            if buy_score > sell_score and buy_score > 0.5:
                direction = 'BUY'
                strength = buy_score
            elif sell_score > buy_score and sell_score > 0.5:
                direction = 'SELL'
                strength = sell_score
            else:
                return None

            # Calculate confidence based on signal agreement
            confidence = self._calculate_confidence(signals, direction)

            # Get risk-reward ratio
            risk_reward = signals.get('risk_reward', {}).get('risk_reward_ratio', 1.5)

            return {
                'direction': direction,
                'strength': strength,
                'confidence': confidence,
                'risk_reward_ratio': risk_reward,
                'contributing_signals': {k: v for k, v in signals.items() if v.get('direction') == direction}
            }

        except Exception as e:
            self.logger.error(f"Error combining signals: {e}")
            return None

    def _calculate_confidence(self, signals: Dict[str, Dict], final_direction: str) -> float:
        """Calculate confidence based on signal agreement"""
        agreeing_signals = 0
        total_signals = 0

        for signal_data in signals.values():
            if signal_data.get('direction'):
                total_signals += 1
                if signal_data['direction'] == final_direction:
                    agreeing_signals += 1

        return agreeing_signals / total_signals if total_signals > 0 else 0.0

    def should_close_position(self, position, current_data: MarketData, indicators: Dict[str, Any]) -> bool:
        """Determine if position should be closed"""
        try:
            # Check for opposite signals
            opposite_signal = self.analyze([current_data], indicators)

            if opposite_signal:
                # Close if we get a strong opposite signal
                if (position.direction == "BUY" and opposite_signal.direction == "SELL" and
                    opposite_signal.strength > 0.7):
                    return True
                elif (position.direction == "SELL" and opposite_signal.direction == "BUY" and
                      opposite_signal.strength > 0.7):
                    return True

            # Time-based exit (if position is very old)
            position_age = (current_data.timestamp - position.entry_time).total_seconds() / 3600  # hours
            if position_age > 24:  # Close positions older than 24 hours
                return True

            return False

        except Exception as e:
            self.logger.error(f"Error in position close analysis: {e}")
            return False

class StrategyOptimizer:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def optimize_parameters(self, historical_data: List[MarketData],
                          parameter_ranges: Dict[str, List]) -> Dict[str, Any]:
        """Optimize strategy parameters using historical data"""
        try:
            best_params = {}
            best_performance = -float('inf')

            # Grid search optimization (simplified)
            param_combinations = self._generate_parameter_combinations(parameter_ranges)

            for params in param_combinations[:50]:  # Limit combinations for performance
                performance = self._backtest_parameters(historical_data, params)

                if performance > best_performance:
                    best_performance = performance
                    best_params = params

            return {
                'best_parameters': best_params,
                'best_performance': best_performance,
                'optimization_date': datetime.now()
            }

        except Exception as e:
            self.logger.error(f"Error in parameter optimization: {e}")
            return {}

    def _generate_parameter_combinations(self, parameter_ranges: Dict[str, List]) -> List[Dict]:
        """Generate all combinations of parameters"""
        import itertools

        param_names = list(parameter_ranges.keys())
        param_values = list(parameter_ranges.values())

        combinations = []
        for combination in itertools.product(*param_values):
            combinations.append(dict(zip(param_names, combination)))

        return combinations

    def _backtest_parameters(self, historical_data: List[MarketData], params: Dict) -> float:
        """Backtest strategy with specific parameters"""
        # Simplified backtesting - in reality, this would be much more comprehensive
        try:
            total_return = 0.0
            positions = 0

            # This is a placeholder - real backtesting would be much more complex
            for i in range(len(historical_data) - 1):
                # Simulate strategy performance with these parameters
                price_change = (historical_data[i + 1].close - historical_data[i].close) / historical_data[i].close
                total_return += price_change * 0.1  # Assume 10% of moves are captured

                positions += 1

            return total_return / positions if positions > 0 else 0.0

        except Exception as e:
            self.logger.error(f"Error in backtesting: {e}")
            return -float('inf')

    def get_optimization_suggestions(self, recent_performance: Dict) -> Dict[str, Any]:
        """Suggest parameter adjustments based on recent performance"""
        suggestions = {
            'adjustments': [],
            'reasoning': [],
            'priority': 'medium'
        }

        try:
            win_rate = recent_performance.get('win_rate', 0)
            profit_factor = recent_performance.get('profit_factor', 0)
            max_drawdown = recent_performance.get('max_drawdown', {}).get('percentage', 0)

            # Low win rate suggestions
            if win_rate < 40:
                suggestions['adjustments'].append('Increase signal strength threshold')
                suggestions['reasoning'].append('Low win rate indicates too many weak signals')
                suggestions['priority'] = 'high'

            # Low profit factor suggestions
            if profit_factor < 1.2:
                suggestions['adjustments'].append('Improve risk-reward ratios')
                suggestions['reasoning'].append('Low profit factor suggests poor trade selection')

            # High drawdown suggestions
            if max_drawdown > 15:
                suggestions['adjustments'].append('Reduce position sizes')
                suggestions['adjustments'].append('Tighten stop losses')
                suggestions['reasoning'].append('High drawdown indicates excessive risk')
                suggestions['priority'] = 'high'

        except Exception as e:
            self.logger.error(f"Error generating optimization suggestions: {e}")

        return suggestions