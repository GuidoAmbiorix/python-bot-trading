# portfolio/portfolio_manager.py
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from core.base import BaseComponent, Trade, Position, Event, EventType
import logging
import json

class PortfolioManager(BaseComponent):
    def __init__(self, config, event_bus):
        super().__init__(config, event_bus)
        self.initial_balance = 10000.0  # Default starting balance
        self.current_balance = self.initial_balance
        self.equity_curve = []
        self.trade_history = []
        self.daily_returns = []
        self.metrics = {}
        self.drawdown_periods = []

    def initialize(self) -> bool:
        self.event_bus.subscribe(EventType.POSITION_CLOSED, self._on_trade_completed)
        self.logger.info("Portfolio Manager initialized")
        return True

    def start(self):
        self._running = True
        self.logger.info("Portfolio Manager started")

    def stop(self):
        self._running = False
        self._save_portfolio_data()
        self.logger.info("Portfolio Manager stopped")

    def _on_trade_completed(self, event: Event):
        trade = event.data
        if isinstance(trade, Trade):
            self.trade_history.append(trade)
            self.current_balance += trade.pnl
            self._update_equity_curve()
            self._calculate_metrics()

    def _update_equity_curve(self):
        self.equity_curve.append({
            "timestamp": datetime.now(),
            "balance": self.current_balance,
            "equity": self.get_total_equity()
        })

        # Keep only last 1000 points
        if len(self.equity_curve) > 1000:
            self.equity_curve = self.equity_curve[-1000:]

    def get_total_equity(self, positions: List[Position] = None) -> float:
        equity = self.current_balance
        if positions:
            equity += sum(pos.unrealized_pnl for pos in positions)
        return equity

    def calculate_position_value(self, position: Position) -> float:
        current_price = position.current_price or position.entry_price
        return position.size * current_price

    def get_portfolio_summary(self, positions: List[Position] = None) -> Dict[str, any]:
        positions = positions or []
        total_equity = self.get_total_equity(positions)
        unrealized_pnl = sum(pos.unrealized_pnl for pos in positions)

        return {
            "current_balance": self.current_balance,
            "total_equity": total_equity,
            "unrealized_pnl": unrealized_pnl,
            "total_return": ((total_equity - self.initial_balance) / self.initial_balance) * 100,
            "total_trades": len(self.trade_history),
            "open_positions": len(positions),
            "last_update": datetime.now()
        }

    def _calculate_metrics(self):
        if len(self.trade_history) < 2:
            return

        trades_df = self._trades_to_dataframe()
        if trades_df.empty:
            return

        self.metrics = {
            "total_trades": len(self.trade_history),
            "winning_trades": len(trades_df[trades_df['pnl'] > 0]),
            "losing_trades": len(trades_df[trades_df['pnl'] < 0]),
            "win_rate": self._calculate_win_rate(trades_df),
            "profit_factor": self._calculate_profit_factor(trades_df),
            "average_win": self._calculate_average_win(trades_df),
            "average_loss": self._calculate_average_loss(trades_df),
            "largest_win": trades_df['pnl'].max(),
            "largest_loss": trades_df['pnl'].min(),
            "max_drawdown": self._calculate_max_drawdown(),
            "sharpe_ratio": self._calculate_sharpe_ratio(),
            "sortino_ratio": self._calculate_sortino_ratio(),
            "calmar_ratio": self._calculate_calmar_ratio(),
            "recovery_factor": self._calculate_recovery_factor(),
            "expectancy": self._calculate_expectancy(trades_df),
            "consecutive_wins": self._calculate_consecutive_wins(trades_df),
            "consecutive_losses": self._calculate_consecutive_losses(trades_df),
            "avg_trade_duration": self._calculate_avg_trade_duration(trades_df),
            "monthly_returns": self._calculate_monthly_returns(),
            "var_95": self._calculate_var(0.95),
            "var_99": self._calculate_var(0.99)
        }

    def _trades_to_dataframe(self) -> pd.DataFrame:
        if not self.trade_history:
            return pd.DataFrame()

        trades_data = []
        for trade in self.trade_history:
            trades_data.append({
                "symbol": trade.symbol,
                "direction": trade.direction,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "size": trade.size,
                "entry_time": trade.entry_time,
                "exit_time": trade.exit_time,
                "pnl": trade.pnl,
                "commission": trade.commission,
                "duration": (trade.exit_time - trade.entry_time).total_seconds() / 3600,  # hours
                "exit_reason": trade.exit_reason
            })

        return pd.DataFrame(trades_data)

    def _calculate_win_rate(self, trades_df: pd.DataFrame) -> float:
        if trades_df.empty:
            return 0.0
        return len(trades_df[trades_df['pnl'] > 0]) / len(trades_df) * 100

    def _calculate_profit_factor(self, trades_df: pd.DataFrame) -> float:
        if trades_df.empty:
            return 0.0

        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())

        return gross_profit / gross_loss if gross_loss > 0 else float('inf')

    def _calculate_average_win(self, trades_df: pd.DataFrame) -> float:
        winning_trades = trades_df[trades_df['pnl'] > 0]['pnl']
        return winning_trades.mean() if not winning_trades.empty else 0.0

    def _calculate_average_loss(self, trades_df: pd.DataFrame) -> float:
        losing_trades = trades_df[trades_df['pnl'] < 0]['pnl']
        return losing_trades.mean() if not losing_trades.empty else 0.0

    def _calculate_max_drawdown(self) -> Dict[str, float]:
        if len(self.equity_curve) < 2:
            return {"percentage": 0.0, "absolute": 0.0, "duration_days": 0}

        equity_values = [point["balance"] for point in self.equity_curve]
        peak = equity_values[0]
        max_dd = 0.0
        max_dd_abs = 0.0
        dd_start = None
        max_dd_duration = 0

        for i, value in enumerate(equity_values):
            if value > peak:
                if dd_start is not None:
                    duration = (self.equity_curve[i]["timestamp"] - dd_start).days
                    max_dd_duration = max(max_dd_duration, duration)
                    dd_start = None
                peak = value
            else:
                if dd_start is None:
                    dd_start = self.equity_curve[i]["timestamp"]

                dd = (peak - value) / peak * 100
                dd_abs = peak - value

                if dd > max_dd:
                    max_dd = dd
                    max_dd_abs = dd_abs

        return {
            "percentage": max_dd,
            "absolute": max_dd_abs,
            "duration_days": max_dd_duration
        }

    def _calculate_sharpe_ratio(self, risk_free_rate: float = 0.02) -> float:
        if len(self.equity_curve) < 2:
            return 0.0

        returns = self._calculate_daily_returns()
        if not returns or np.std(returns) == 0:
            return 0.0

        excess_returns = np.array(returns) - (risk_free_rate / 252)  # Daily risk-free rate
        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)

    def _calculate_sortino_ratio(self, risk_free_rate: float = 0.02) -> float:
        if len(self.equity_curve) < 2:
            return 0.0

        returns = self._calculate_daily_returns()
        if not returns:
            return 0.0

        excess_returns = np.array(returns) - (risk_free_rate / 252)
        downside_returns = [r for r in excess_returns if r < 0]

        if not downside_returns:
            return float('inf')

        downside_deviation = np.sqrt(np.mean(np.square(downside_returns)))
        return np.mean(excess_returns) / downside_deviation * np.sqrt(252)

    def _calculate_calmar_ratio(self) -> float:
        if len(self.equity_curve) < 2:
            return 0.0

        annual_return = self._calculate_annual_return()
        max_dd = self._calculate_max_drawdown()["percentage"]

        return annual_return / max_dd if max_dd > 0 else float('inf')

    def _calculate_recovery_factor(self) -> float:
        total_return = ((self.current_balance - self.initial_balance) / self.initial_balance) * 100
        max_dd = self._calculate_max_drawdown()["percentage"]

        return total_return / max_dd if max_dd > 0 else float('inf')

    def _calculate_expectancy(self, trades_df: pd.DataFrame) -> float:
        if trades_df.empty:
            return 0.0

        win_rate = self._calculate_win_rate(trades_df) / 100
        avg_win = self._calculate_average_win(trades_df)
        avg_loss = abs(self._calculate_average_loss(trades_df))

        return (win_rate * avg_win) - ((1 - win_rate) * avg_loss)

    def _calculate_consecutive_wins(self, trades_df: pd.DataFrame) -> int:
        if trades_df.empty:
            return 0

        max_consecutive = 0
        current_consecutive = 0

        for pnl in trades_df['pnl']:
            if pnl > 0:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0

        return max_consecutive

    def _calculate_consecutive_losses(self, trades_df: pd.DataFrame) -> int:
        if trades_df.empty:
            return 0

        max_consecutive = 0
        current_consecutive = 0

        for pnl in trades_df['pnl']:
            if pnl < 0:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0

        return max_consecutive

    def _calculate_avg_trade_duration(self, trades_df: pd.DataFrame) -> float:
        if trades_df.empty:
            return 0.0
        return trades_df['duration'].mean()

    def _calculate_daily_returns(self) -> List[float]:
        if len(self.equity_curve) < 2:
            return []

        returns = []
        for i in range(1, len(self.equity_curve)):
            prev_balance = self.equity_curve[i-1]["balance"]
            curr_balance = self.equity_curve[i]["balance"]
            if prev_balance > 0:
                returns.append((curr_balance - prev_balance) / prev_balance)

        return returns

    def _calculate_annual_return(self) -> float:
        if len(self.equity_curve) < 2:
            return 0.0

        start_balance = self.equity_curve[0]["balance"]
        end_balance = self.equity_curve[-1]["balance"]
        start_date = self.equity_curve[0]["timestamp"]
        end_date = self.equity_curve[-1]["timestamp"]

        days = (end_date - start_date).days
        if days <= 0:
            return 0.0

        years = days / 365.25
        return ((end_balance / start_balance) ** (1 / years) - 1) * 100

    def _calculate_monthly_returns(self) -> Dict[str, float]:
        if len(self.equity_curve) < 2:
            return {}

        monthly_data = {}
        current_month = None
        month_start_balance = None

        for point in self.equity_curve:
            month_key = point["timestamp"].strftime("%Y-%m")

            if current_month != month_key:
                if current_month and month_start_balance:
                    monthly_return = ((point["balance"] - month_start_balance) / month_start_balance) * 100
                    monthly_data[current_month] = monthly_return

                current_month = month_key
                month_start_balance = point["balance"]

        return monthly_data

    def _calculate_var(self, confidence_level: float) -> float:
        returns = self._calculate_daily_returns()
        if not returns:
            return 0.0

        return np.percentile(returns, (1 - confidence_level) * 100) * self.current_balance

    def get_performance_metrics(self) -> Dict[str, any]:
        return self.metrics.copy()

    def get_trade_analysis(self) -> Dict[str, any]:
        trades_df = self._trades_to_dataframe()
        if trades_df.empty:
            return {}

        analysis = {
            "by_symbol": self._analyze_by_symbol(trades_df),
            "by_direction": self._analyze_by_direction(trades_df),
            "by_exit_reason": self._analyze_by_exit_reason(trades_df),
            "by_hour": self._analyze_by_hour(trades_df),
            "by_day_of_week": self._analyze_by_day_of_week(trades_df)
        }

        return analysis

    def _analyze_by_symbol(self, trades_df: pd.DataFrame) -> Dict[str, Dict]:
        return trades_df.groupby('symbol').agg({
            'pnl': ['count', 'sum', 'mean'],
            'duration': 'mean'
        }).to_dict()

    def _analyze_by_direction(self, trades_df: pd.DataFrame) -> Dict[str, Dict]:
        return trades_df.groupby('direction').agg({
            'pnl': ['count', 'sum', 'mean'],
            'duration': 'mean'
        }).to_dict()

    def _analyze_by_exit_reason(self, trades_df: pd.DataFrame) -> Dict[str, Dict]:
        return trades_df.groupby('exit_reason').agg({
            'pnl': ['count', 'sum', 'mean']
        }).to_dict()

    def _analyze_by_hour(self, trades_df: pd.DataFrame) -> Dict[str, Dict]:
        trades_df['hour'] = trades_df['entry_time'].dt.hour
        return trades_df.groupby('hour').agg({
            'pnl': ['count', 'sum', 'mean']
        }).to_dict()

    def _analyze_by_day_of_week(self, trades_df: pd.DataFrame) -> Dict[str, Dict]:
        trades_df['day_of_week'] = trades_df['entry_time'].dt.day_name()
        return trades_df.groupby('day_of_week').agg({
            'pnl': ['count', 'sum', 'mean']
        }).to_dict()

    def _save_portfolio_data(self):
        try:
            portfolio_data = {
                "balance": self.current_balance,
                "initial_balance": self.initial_balance,
                "equity_curve": [
                    {
                        "timestamp": point["timestamp"].isoformat(),
                        "balance": point["balance"],
                        "equity": point["equity"]
                    } for point in self.equity_curve
                ],
                "metrics": self.metrics,
                "last_update": datetime.now().isoformat()
            }

            with open("data/portfolio_data.json", "w") as f:
                json.dump(portfolio_data, f, indent=2)

        except Exception as e:
            self.logger.error(f"Error saving portfolio data: {e}")

    def load_portfolio_data(self):
        try:
            with open("data/portfolio_data.json", "r") as f:
                data = json.load(f)

            self.current_balance = data.get("balance", self.initial_balance)
            self.initial_balance = data.get("initial_balance", self.initial_balance)
            self.metrics = data.get("metrics", {})

            # Load equity curve
            self.equity_curve = []
            for point in data.get("equity_curve", []):
                self.equity_curve.append({
                    "timestamp": datetime.fromisoformat(point["timestamp"]),
                    "balance": point["balance"],
                    "equity": point["equity"]
                })

            self.logger.info("Portfolio data loaded successfully")

        except FileNotFoundError:
            self.logger.info("No existing portfolio data found, starting fresh")
        except Exception as e:
            self.logger.error(f"Error loading portfolio data: {e}")

    def reset_portfolio(self, new_balance: float = None):
        self.initial_balance = new_balance or self.initial_balance
        self.current_balance = self.initial_balance
        self.equity_curve = []
        self.trade_history = []
        self.metrics = {}
        self.logger.info(f"Portfolio reset with balance: {self.initial_balance}")

    def export_to_csv(self, filename: str = None):
        trades_df = self._trades_to_dataframe()
        if trades_df.empty:
            self.logger.warning("No trades to export")
            return

        filename = filename or f"trade_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        trades_df.to_csv(filename, index=False)
        self.logger.info(f"Trade history exported to {filename}")

    def generate_report(self) -> str:
        summary = self.get_portfolio_summary()
        metrics = self.get_performance_metrics()

        report = f"""
=== PORTFOLIO PERFORMANCE REPORT ===
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY:
- Initial Balance: ${self.initial_balance:,.2f}
- Current Balance: ${summary['current_balance']:,.2f}
- Total Return: {summary['total_return']:.2f}%
- Total Trades: {summary['total_trades']}

KEY METRICS:
- Win Rate: {metrics.get('win_rate', 0):.1f}%
- Profit Factor: {metrics.get('profit_factor', 0):.2f}
- Max Drawdown: {metrics.get('max_drawdown', {}).get('percentage', 0):.2f}%
- Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}
- Expectancy: ${metrics.get('expectancy', 0):.2f}

RISK METRICS:
- VaR (95%): ${metrics.get('var_95', 0):.2f}
- VaR (99%): ${metrics.get('var_99', 0):.2f}
- Recovery Factor: {metrics.get('recovery_factor', 0):.2f}
"""
        return report