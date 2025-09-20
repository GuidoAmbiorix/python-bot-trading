# main.py
"""
Advanced Trading Bot v3.0
A comprehensive trading system with technical analysis, machine learning,
risk management, and multi-timeframe analysis.
"""

import sys
import os
import time
import threading
import signal
from datetime import datetime
from typing import Dict, List, Optional

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Core imports
from config.settings import ConfigManager
from core.base import EventBus, EventType, Event
from utils.logger import TradingLogger, AlertSystem

# Component imports
from data_providers.image_data_provider import ImageDataProvider
from analysis.multi_timeframe import MultiTimeframeAnalyzer
from risk_management.risk_manager import AdvancedRiskManager
from risk_management.position_manager import PositionManager
from portfolio.portfolio_manager import PortfolioManager
from execution.trade_executor import TradeExecutor
from ml.prediction_engine import PredictionEngine
from strategies.strategy_engine import AdvancedTradingStrategy

class TradingBot:
    def __init__(self):
        self.config_manager = ConfigManager()
        self.config = self.config_manager.settings
        self.event_bus = EventBus()

        # Initialize logging
        self.logger_system = TradingLogger(self.config)
        self.alert_system = AlertSystem(self.config)

        # Initialize components
        self.data_provider = None
        self.analyzer = None
        self.risk_manager = None
        self.position_manager = None
        self.portfolio_manager = None
        self.executor = None
        self.ml_engine = None
        self.strategy = None

        # Control flags
        self.running = False
        self.zones_configured = False

        # Statistics
        self.stats = {
            'start_time': None,
            'total_signals': 0,
            'total_trades': 0,
            'last_signal_time': None,
            'last_trade_time': None
        }

        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def initialize(self) -> bool:
        """Initialize all bot components"""
        try:
            print("INITIALIZING: Trading Bot v3.0...")

            # Initialize data provider
            self.data_provider = ImageDataProvider(self.config, self.event_bus)
            if not self.data_provider.initialize():
                print("ERROR: Failed to initialize data provider")
                return False

            # Initialize multi-timeframe analyzer
            self.analyzer = MultiTimeframeAnalyzer(self.config, self.event_bus, self.data_provider)
            if not self.analyzer.initialize():
                print("ERROR: Failed to initialize analyzer")
                return False

            # Initialize risk manager
            self.risk_manager = AdvancedRiskManager(self.config, self.event_bus)
            if not self.risk_manager.initialize():
                print("ERROR: Failed to initialize risk manager")
                return False

            # Initialize position manager
            self.position_manager = PositionManager(self.config, self.event_bus)
            self.position_manager.set_risk_manager(self.risk_manager)
            if not self.position_manager.initialize():
                print("ERROR: Failed to initialize position manager")
                return False

            # Initialize portfolio manager
            self.portfolio_manager = PortfolioManager(self.config, self.event_bus)
            if not self.portfolio_manager.initialize():
                print("ERROR: Failed to initialize portfolio manager")
                return False

            # Load existing portfolio data
            self.portfolio_manager.load_portfolio_data()

            # Initialize trade executor
            self.executor = TradeExecutor(self.config, self.event_bus)
            if not self.executor.initialize():
                print("ERROR: Failed to initialize trade executor")
                return False

            # Initialize ML engine
            self.ml_engine = PredictionEngine(self.config, self.event_bus)
            if not self.ml_engine.initialize():
                print("ERROR: Failed to initialize ML engine")
                return False

            # Initialize trading strategy
            self.strategy = AdvancedTradingStrategy("MainStrategy", self.config, self.event_bus)

            # Subscribe to events
            self.event_bus.subscribe(EventType.SIGNAL_GENERATED, self._on_signal_generated)
            self.event_bus.subscribe(EventType.POSITION_OPENED, self._on_position_opened)
            self.event_bus.subscribe(EventType.POSITION_CLOSED, self._on_position_closed)
            self.event_bus.subscribe(EventType.RISK_LIMIT_HIT, self._on_risk_limit_hit)
            self.event_bus.subscribe(EventType.ERROR_OCCURRED, self._on_error_occurred)

            print("SUCCESS: All components initialized successfully")
            return True

        except Exception as e:
            print(f"ERROR: Initialization failed: {e}")
            return False

    def configure_zones(self) -> bool:
        """Configure trading zones through user interaction"""
        print("\n===== ZONE CONFIGURATION =====")
        print("Please ensure cTrader is visible and unobstructed.")

        zones = {}

        # Configure chart area
        input("\nPosition your mouse at the TOP-LEFT corner of the chart area and press ENTER...")
        time.sleep(2)
        import pyautogui
        x1, y1 = pyautogui.position()

        input("Now position your mouse at the BOTTOM-RIGHT corner of the chart area and press ENTER...")
        time.sleep(2)
        x2, y2 = pyautogui.position()

        zones["zona_vela"] = (x1, y1, x2 - x1, y2 - y1)
        print(f"SUCCESS: Chart area configured: {zones['zona_vela']}")

        # Configure buy button
        input("\nPosition your mouse over the BUY button and press ENTER...")
        time.sleep(2)
        zones["boton_buy"] = pyautogui.position()
        print(f"SUCCESS: Buy button configured: {zones['boton_buy']}")

        # Configure sell button
        input("Position your mouse over the SELL button and press ENTER...")
        time.sleep(2)
        zones["boton_sell"] = pyautogui.position()
        print(f"SUCCESS: Sell button configured: {zones['boton_sell']}")

        # Configure confirmation button
        input("Position your mouse over the ORDER CONFIRMATION button and press ENTER...")
        time.sleep(2)
        zones["boton_confirmar"] = pyautogui.position()
        print(f"SUCCESS: Confirmation button configured: {zones['boton_confirmar']}")

        # Configure markets
        markets = []
        while True:
            add_market = input(f"\nAdd market #{len(markets) + 1}? (y/n): ").lower()
            if add_market != 'y':
                break

            input(f"Position your mouse over market #{len(markets) + 1} tab and press ENTER...")
            time.sleep(2)
            market_pos = pyautogui.position()
            markets.append(market_pos)
            print(f"SUCCESS: Market #{len(markets)} configured: {market_pos}")

        zones["markets"] = markets

        # Set zones in components
        self.data_provider.set_zones(zones)
        self.executor.set_zones(zones)

        self.zones_configured = True
        print(f"\nSUCCESS: Zone configuration completed. {len(markets)} markets configured.")

        return True

    def start(self) -> bool:
        """Start the trading bot"""
        if not self.zones_configured:
            print("ERROR: Zones not configured. Please run configuration first.")
            return False

        try:
            print("\nSTARTING: Trading Bot...")

            # Start all components
            self.data_provider.start()
            self.analyzer.start()
            self.risk_manager.start()
            self.position_manager.start()
            self.portfolio_manager.start()
            self.executor.start()
            self.ml_engine.start()

            self.running = True
            self.stats['start_time'] = datetime.now()

            # Start main trading loop
            self._start_trading_loop()

            print("SUCCESS: Trading Bot started successfully")
            print("INFO: Bot is now analyzing markets and looking for trading opportunities...")

            return True

        except Exception as e:
            print(f"ERROR: Failed to start bot: {e}")
            return False

    def stop(self) -> None:
        """Stop the trading bot"""
        print("\nSTOPPING: Trading Bot...")

        self.running = False

        # Stop all components
        if self.data_provider:
            self.data_provider.stop()
        if self.analyzer:
            self.analyzer.stop()
        if self.risk_manager:
            self.risk_manager.stop()
        if self.position_manager:
            self.position_manager.stop()
        if self.portfolio_manager:
            self.portfolio_manager.stop()
        if self.executor:
            self.executor.stop()
        if self.ml_engine:
            self.ml_engine.stop()

        print("SUCCESS: Trading Bot stopped")

    def _start_trading_loop(self):
        """Start the main trading loop in a separate thread"""
        trading_thread = threading.Thread(target=self._trading_loop, daemon=True)
        trading_thread.start()

    def _trading_loop(self):
        """Main trading loop"""
        while self.running:
            try:
                # Check for trading opportunities
                self._check_trading_opportunities()

                # Rotate markets
                if len(self.data_provider.markets) > 1:
                    self.data_provider.rotate_markets()

                # Wait before next iteration
                time.sleep(5)

            except Exception as e:
                self.logger_system.log_error({
                    'component': 'trading_loop',
                    'error': str(e),
                    'function': '_trading_loop'
                })
                time.sleep(10)

    def _check_trading_opportunities(self):
        """Check for trading opportunities"""
        try:
            # Get current market analysis
            current_market = self.data_provider.markets[self.data_provider.current_market_index]
            analysis = self.analyzer.get_analysis(current_market.symbol)

            if not analysis:
                return

            # Get ML prediction
            ml_prediction = {}
            if self.config.machine_learning.enable_ml:
                # This would require historical data for prediction
                pass

            # Prepare indicators for strategy
            indicators = {
                'multi_timeframe_analysis': analysis,
                'latest_indicators': analysis.get('timeframes', {}).get(self.config.trading.primary_timeframe, {}).get('latest_indicators', {}),
                'ml_prediction': ml_prediction
            }

            # Get latest market data
            latest_data = self.data_provider.timeframe_data.get(self.config.trading.primary_timeframe, {}).get(current_market.symbol, [])
            if not latest_data:
                return

            # Generate signal
            signal = self.strategy.analyze(latest_data, indicators)

            if signal:
                self.stats['total_signals'] += 1
                self.stats['last_signal_time'] = datetime.now()

                # Publish signal event
                self.event_bus.publish(Event(
                    type=EventType.SIGNAL_GENERATED,
                    data=signal,
                    timestamp=datetime.now()
                ))

        except Exception as e:
            self.logger_system.log_error({
                'component': 'trading_opportunities',
                'error': str(e),
                'function': '_check_trading_opportunities'
            })

    def _on_signal_generated(self, event: Event):
        """Handle signal generation"""
        signal = event.data

        try:
            # Log signal
            self.logger_system.log_signal({
                'symbol': signal.symbol,
                'direction': signal.direction,
                'strength': signal.strength,
                'confidence': signal.confidence,
                'price': signal.price
            })

            # Get current positions
            current_positions = self.position_manager.get_open_positions()

            # Validate trade with risk manager
            if self.risk_manager.validate_trade(signal, current_positions):

                # Calculate position size
                portfolio_summary = self.portfolio_manager.get_portfolio_summary(current_positions)
                account_balance = portfolio_summary['total_equity']
                position_size = self.risk_manager.calculate_position_size(signal, account_balance)

                # Execute trade
                if self.executor.execute_order(signal, position_size):
                    # Calculate stop loss and take profit
                    stop_loss = self.risk_manager.calculate_stop_loss(signal)
                    take_profit = self.risk_manager.calculate_take_profit(signal, stop_loss)

                    # Open position
                    position_id = self.position_manager.open_position(
                        symbol=signal.symbol,
                        direction=signal.direction,
                        entry_price=signal.price,
                        size=position_size,
                        stop_loss=stop_loss,
                        take_profit=take_profit
                    )

                    # Send trade alert
                    self.alert_system.send_trade_alert({
                        'symbol': signal.symbol,
                        'direction': signal.direction,
                        'entry_price': signal.price,
                        'size': position_size,
                        'strategy_name': signal.strategy_name,
                        'confidence': signal.confidence
                    })

                    self.stats['total_trades'] += 1
                    self.stats['last_trade_time'] = datetime.now()

        except Exception as e:
            self.logger_system.log_error({
                'component': 'signal_handler',
                'error': str(e),
                'function': '_on_signal_generated'
            })

    def _on_position_opened(self, event: Event):
        """Handle position opening"""
        self.logger_system.log_trade({
            'type': 'POSITION_OPENED',
            'data': event.data
        })

    def _on_position_closed(self, event: Event):
        """Handle position closing"""
        trade = event.data
        self.logger_system.log_trade({
            'type': 'POSITION_CLOSED',
            'symbol': trade.symbol,
            'direction': trade.direction,
            'entry_price': trade.entry_price,
            'exit_price': trade.exit_price,
            'pnl': trade.pnl,
            'exit_reason': trade.exit_reason
        })

    def _on_risk_limit_hit(self, event: Event):
        """Handle risk limit events"""
        risk_data = event.data
        self.alert_system.send_risk_alert(risk_data)

        # Emergency stop if critical
        if risk_data.get('limits', {}).get('daily_loss') or risk_data.get('limits', {}).get('weekly_loss'):
            self.position_manager.close_all_positions("risk_limit")

    def _on_error_occurred(self, event: Event):
        """Handle error events"""
        error_data = event.data
        self.alert_system.send_error_alert(error_data)

    def _signal_handler(self, signum, frame):
        """Handle system signals"""
        print(f"\n⚠️  Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)

    def get_status(self) -> Dict:
        """Get current bot status"""
        if not self.running:
            return {'status': 'stopped'}

        positions = self.position_manager.get_open_positions()
        portfolio_summary = self.portfolio_manager.get_portfolio_summary(positions)

        return {
            'status': 'running',
            'uptime': (datetime.now() - self.stats['start_time']).total_seconds() if self.stats['start_time'] else 0,
            'total_signals': self.stats['total_signals'],
            'total_trades': self.stats['total_trades'],
            'open_positions': len(positions),
            'portfolio_balance': portfolio_summary['current_balance'],
            'total_equity': portfolio_summary['total_equity'],
            'total_return': portfolio_summary['total_return'],
            'last_signal': self.stats['last_signal_time'],
            'last_trade': self.stats['last_trade_time']
        }

    def print_status(self):
        """Print current status to console"""
        status = self.get_status()

        print("\n" + "="*50)
        print("TRADING BOT STATUS")
        print("="*50)
        print(f"Status: {status['status'].upper()}")

        if status['status'] == 'running':
            uptime_hours = status['uptime'] / 3600
            print(f"Uptime: {uptime_hours:.1f} hours")
            print(f"Signals Generated: {status['total_signals']}")
            print(f"Trades Executed: {status['total_trades']}")
            print(f"Open Positions: {status['open_positions']}")
            print(f"Portfolio Balance: ${status['portfolio_balance']:,.2f}")
            print(f"Total Equity: ${status['total_equity']:,.2f}")
            print(f"Total Return: {status['total_return']:.2f}%")

            if status['last_signal']:
                print(f"Last Signal: {status['last_signal'].strftime('%H:%M:%S')}")
            if status['last_trade']:
                print(f"Last Trade: {status['last_trade'].strftime('%H:%M:%S')}")

        print("="*50)

def main():
    """Main entry point"""
    # Set console encoding for Windows
    import sys
    if sys.platform == "win32":
        import os
        os.system('chcp 65001 >nul 2>&1')  # Set UTF-8 encoding

    print("Advanced Trading Bot v3.0")
    print("=" * 30)

    bot = TradingBot()

    try:
        # Initialize
        if not bot.initialize():
            print("ERROR: Initialization failed. Exiting.")
            return

        # Configure zones
        if not bot.configure_zones():
            print("ERROR: Zone configuration failed. Exiting.")
            return

        # Start bot
        if not bot.start():
            print("ERROR: Failed to start bot. Exiting.")
            return

        # Main loop
        print("\nCommands:")
        print("  's' - Show status")
        print("  'p' - Show portfolio report")
        print("  'q' - Quit")
        print("  'h' - Show help")

        while bot.running:
            try:
                command = input("\n>>> ").lower().strip()

                if command == 'q':
                    break
                elif command == 's':
                    bot.print_status()
                elif command == 'p':
                    report = bot.portfolio_manager.generate_report()
                    print(report)
                elif command == 'h':
                    print("\nAvailable Commands:")
                    print("  's' - Show status")
                    print("  'p' - Show portfolio report")
                    print("  'q' - Quit")
                    print("  'h' - Show help")
                else:
                    print("Unknown command. Type 'h' for help.")

            except KeyboardInterrupt:
                break
            except EOFError:
                break

    except Exception as e:
        print(f"ERROR: Unexpected error: {e}")

    finally:
        bot.stop()
        print("Goodbye!")

if __name__ == "__main__":
    main()