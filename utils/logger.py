# utils/logger.py
import logging
import logging.handlers
import os
from datetime import datetime
from typing import Optional
import json

class TradingLogger:
    def __init__(self, config, log_dir: str = "logs"):
        self.config = config
        self.log_dir = log_dir
        self.ensure_log_directory()

        # Configure root logger
        self.setup_root_logger()

        # Create specialized loggers
        self.trade_logger = self.create_trade_logger()
        self.error_logger = self.create_error_logger()
        self.performance_logger = self.create_performance_logger()

    def ensure_log_directory(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

    def setup_root_logger(self):
        # Clear any existing handlers
        logging.getLogger().handlers.clear()

        # Set log level from config
        log_level = getattr(logging, self.config.log_level.upper(), logging.INFO)
        logging.getLogger().setLevel(log_level)

        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )

        simple_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(simple_formatter)

        # File handler for general logs
        general_log_file = os.path.join(self.log_dir, "trading_bot.log")
        file_handler = logging.handlers.RotatingFileHandler(
            general_log_file,
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(detailed_formatter)

        # Add handlers to root logger
        root_logger = logging.getLogger()
        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)

    def create_trade_logger(self):
        trade_logger = logging.getLogger('trading.trades')

        # Trade log file
        trade_log_file = os.path.join(self.log_dir, "trades.log")
        trade_handler = logging.handlers.RotatingFileHandler(
            trade_log_file,
            maxBytes=50*1024*1024,  # 50MB
            backupCount=10
        )

        trade_formatter = logging.Formatter(
            '%(asctime)s - %(message)s'
        )
        trade_handler.setFormatter(trade_formatter)
        trade_logger.addHandler(trade_handler)

        return trade_logger

    def create_error_logger(self):
        error_logger = logging.getLogger('trading.errors')

        # Error log file
        error_log_file = os.path.join(self.log_dir, "errors.log")
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_file,
            maxBytes=20*1024*1024,  # 20MB
            backupCount=5
        )

        error_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        error_handler.setFormatter(error_formatter)
        error_logger.addHandler(error_handler)

        return error_logger

    def create_performance_logger(self):
        perf_logger = logging.getLogger('trading.performance')

        # Performance log file
        perf_log_file = os.path.join(self.log_dir, "performance.log")
        perf_handler = logging.handlers.RotatingFileHandler(
            perf_log_file,
            maxBytes=30*1024*1024,  # 30MB
            backupCount=10
        )

        perf_formatter = logging.Formatter(
            '%(asctime)s - %(message)s'
        )
        perf_handler.setFormatter(perf_formatter)
        perf_logger.addHandler(perf_handler)

        return perf_logger

    def log_trade(self, trade_data: dict):
        """Log trade information in structured format"""
        trade_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "TRADE",
            **trade_data
        }
        self.trade_logger.info(json.dumps(trade_entry))

    def log_signal(self, signal_data: dict):
        """Log trading signal information"""
        signal_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "SIGNAL",
            **signal_data
        }
        self.trade_logger.info(json.dumps(signal_entry))

    def log_performance(self, performance_data: dict):
        """Log performance metrics"""
        perf_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "PERFORMANCE",
            **performance_data
        }
        self.performance_logger.info(json.dumps(perf_entry))

    def log_error(self, error_data: dict):
        """Log error information"""
        error_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "ERROR",
            **error_data
        }
        self.error_logger.error(json.dumps(error_entry))

    def log_market_data(self, market_data: dict):
        """Log market data updates"""
        if self.config.debug_mode:
            market_entry = {
                "timestamp": datetime.now().isoformat(),
                "type": "MARKET_DATA",
                **market_data
            }
            logging.getLogger('trading.market_data').debug(json.dumps(market_entry))

    def log_risk_event(self, risk_data: dict):
        """Log risk management events"""
        risk_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "RISK_EVENT",
            **risk_data
        }
        logging.getLogger('trading.risk').warning(json.dumps(risk_entry))

class AlertSystem:
    def __init__(self, config):
        self.config = config.notifications
        self.logger = logging.getLogger(__name__)

    def send_email_alert(self, subject: str, message: str, priority: str = "normal"):
        """Send email alert"""
        if not self.config.email_enabled:
            return

        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart()
            msg['From'] = self.config.email_username
            msg['Subject'] = f"[Trading Bot - {priority.upper()}] {subject}"

            body = f"""
Trading Bot Alert

Priority: {priority.upper()}
Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Message:
{message}

---
Automated Trading Bot
"""

            msg.attach(MIMEText(body, 'plain'))

            # Send to all recipients
            for recipient in self.config.email_recipients:
                msg['To'] = recipient

                server = smtplib.SMTP(self.config.email_smtp_server, self.config.email_port)
                server.starttls()
                server.login(self.config.email_username, self.config.email_password)

                text = msg.as_string()
                server.sendmail(self.config.email_username, recipient, text)
                server.quit()

            self.logger.info(f"Email alert sent: {subject}")

        except Exception as e:
            self.logger.error(f"Failed to send email alert: {e}")

    def send_telegram_alert(self, message: str, priority: str = "normal"):
        """Send Telegram alert"""
        if not self.config.telegram_enabled:
            return

        try:
            import requests

            url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/sendMessage"

            formatted_message = f"""
🤖 *Trading Bot Alert*

*Priority:* {priority.upper()}
*Time:* {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{message}
"""

            payload = {
                'chat_id': self.config.telegram_chat_id,
                'text': formatted_message,
                'parse_mode': 'Markdown'
            }

            response = requests.post(url, data=payload, timeout=10)
            response.raise_for_status()

            self.logger.info("Telegram alert sent successfully")

        except Exception as e:
            self.logger.error(f"Failed to send Telegram alert: {e}")

    def send_trade_alert(self, trade_data: dict):
        """Send alert when trade is executed"""
        subject = f"Trade Executed: {trade_data.get('direction', '')} {trade_data.get('symbol', '')}"
        message = f"""
Trade Details:
- Symbol: {trade_data.get('symbol', 'N/A')}
- Direction: {trade_data.get('direction', 'N/A')}
- Entry Price: {trade_data.get('entry_price', 'N/A')}
- Size: {trade_data.get('size', 'N/A')}
- Strategy: {trade_data.get('strategy_name', 'N/A')}
- Confidence: {trade_data.get('confidence', 'N/A')}
"""

        self.send_email_alert(subject, message, "normal")
        self.send_telegram_alert(message, "normal")

    def send_risk_alert(self, risk_data: dict):
        """Send alert when risk limits are hit"""
        subject = f"Risk Alert: {risk_data.get('type', 'Unknown')}"
        message = f"""
Risk Event Details:
- Type: {risk_data.get('type', 'N/A')}
- Description: {risk_data.get('description', 'N/A')}
- Action Taken: {risk_data.get('action', 'N/A')}
- Current P&L: {risk_data.get('current_pnl', 'N/A')}
"""

        self.send_email_alert(subject, message, "high")
        self.send_telegram_alert(message, "high")

    def send_error_alert(self, error_data: dict):
        """Send alert when critical errors occur"""
        subject = f"Bot Error: {error_data.get('component', 'Unknown')}"
        message = f"""
Error Details:
- Component: {error_data.get('component', 'N/A')}
- Error: {error_data.get('error', 'N/A')}
- Function: {error_data.get('function', 'N/A')}
- Bot Status: {error_data.get('bot_status', 'N/A')}
"""

        self.send_email_alert(subject, message, "critical")
        self.send_telegram_alert(message, "critical")

    def send_performance_alert(self, performance_data: dict):
        """Send periodic performance updates"""
        if not performance_data:
            return

        subject = "Trading Bot Performance Update"
        message = f"""
Performance Summary:
- Total Trades: {performance_data.get('total_trades', 'N/A')}
- Win Rate: {performance_data.get('win_rate', 'N/A')}%
- Total P&L: ${performance_data.get('total_pnl', 'N/A')}
- Max Drawdown: {performance_data.get('max_drawdown', 'N/A')}%
- Sharpe Ratio: {performance_data.get('sharpe_ratio', 'N/A')}
"""

        self.send_email_alert(subject, message, "normal")

class LogAnalyzer:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir

    def analyze_trade_logs(self, days: int = 7) -> dict:
        """Analyze trade logs for patterns and insights"""
        trade_log_file = os.path.join(self.log_dir, "trades.log")

        if not os.path.exists(trade_log_file):
            return {}

        analysis = {
            "total_trades": 0,
            "signals_generated": 0,
            "trade_distribution": {},
            "hourly_distribution": {},
            "symbol_distribution": {}
        }

        try:
            with open(trade_log_file, 'r') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        self._process_log_entry(data, analysis)
                    except json.JSONDecodeError:
                        continue

        except Exception as e:
            logging.error(f"Error analyzing trade logs: {e}")

        return analysis

    def _process_log_entry(self, data: dict, analysis: dict):
        """Process individual log entry"""
        entry_type = data.get("type", "")

        if entry_type == "TRADE":
            analysis["total_trades"] += 1

            # Symbol distribution
            symbol = data.get("symbol", "unknown")
            analysis["symbol_distribution"][symbol] = analysis["symbol_distribution"].get(symbol, 0) + 1

            # Hourly distribution
            timestamp = data.get("timestamp", "")
            if timestamp:
                try:
                    dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                    hour = dt.hour
                    analysis["hourly_distribution"][hour] = analysis["hourly_distribution"].get(hour, 0) + 1
                except:
                    pass

        elif entry_type == "SIGNAL":
            analysis["signals_generated"] += 1

    def get_error_summary(self, days: int = 7) -> dict:
        """Get summary of errors from error logs"""
        error_log_file = os.path.join(self.log_dir, "errors.log")

        if not os.path.exists(error_log_file):
            return {}

        error_summary = {
            "total_errors": 0,
            "error_types": {},
            "components_with_errors": {}
        }

        try:
            with open(error_log_file, 'r') as f:
                for line in f:
                    try:
                        if "ERROR" in line or "CRITICAL" in line:
                            error_summary["total_errors"] += 1
                            # You could parse more detailed error information here
                    except:
                        continue

        except Exception as e:
            logging.error(f"Error analyzing error logs: {e}")

        return error_summary