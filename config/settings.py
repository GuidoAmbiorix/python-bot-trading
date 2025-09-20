# config/settings.py
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
import logging

@dataclass
class TechnicalIndicatorSettings:
    sma_fast: int = 5
    sma_slow: int = 15
    sma_filter: int = 50
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std_dev: float = 2.0
    atr_period: int = 14

@dataclass
class FibonacciSettings:
    enable_fibonacci: bool = True
    lookback_periods: int = 100
    min_swing_threshold: float = 0.01
    fib_levels: List[float] = None
    fib_extensions: List[float] = None

    def __post_init__(self):
        if self.fib_levels is None:
            self.fib_levels = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
        if self.fib_extensions is None:
            self.fib_extensions = [1.272, 1.414, 1.618, 2.0, 2.618]

@dataclass
class RiskManagementSettings:
    max_risk_per_trade: float = 0.02  # 2% of account
    max_daily_loss: float = 0.06      # 6% of account
    max_weekly_loss: float = 0.15     # 15% of account
    stop_loss_atr_multiplier: float = 2.0
    take_profit_multiplier: float = 3.0  # Risk:Reward ratio
    trailing_stop_enabled: bool = True
    trailing_stop_atr_multiplier: float = 1.5
    position_sizing_method: str = "kelly"  # "fixed", "kelly", "volatility"
    kelly_lookback: int = 50

@dataclass
class ImageRecognitionSettings:
    tesseract_path: str = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    price_color_lower_hsv: Tuple[int, int, int] = (5, 150, 150)
    price_color_upper_hsv: Tuple[int, int, int] = (25, 255, 255)
    template_matching_threshold: float = 0.8
    max_search_time_seconds: int = 120
    screenshot_interval: float = 0.5

@dataclass
class TradingSettings:
    timeframes: List[str] = None
    primary_timeframe: str = "5M"
    confirmation_timeframes: List[str] = None
    market_session_start: str = "09:00"
    market_session_end: str = "17:00"
    pause_post_operation: int = 30
    max_concurrent_positions: int = 3

    def __post_init__(self):
        if self.timeframes is None:
            self.timeframes = ["1M", "5M", "15M", "1H"]
        if self.confirmation_timeframes is None:
            self.confirmation_timeframes = ["15M", "1H"]

@dataclass
class NotificationSettings:
    email_enabled: bool = False
    email_smtp_server: str = ""
    email_port: int = 587
    email_username: str = ""
    email_password: str = ""
    email_recipients: List[str] = None
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    def __post_init__(self):
        if self.email_recipients is None:
            self.email_recipients = []

@dataclass
class MachineLearningSettings:
    enable_ml: bool = True
    model_retrain_frequency: int = 100  # trades
    prediction_horizon: int = 10        # bars
    feature_engineering_enabled: bool = True
    ensemble_models: bool = True
    min_training_samples: int = 500

@dataclass
class BotSettings:
    technical_indicators: TechnicalIndicatorSettings = None
    fibonacci: FibonacciSettings = None
    risk_management: RiskManagementSettings = None
    image_recognition: ImageRecognitionSettings = None
    trading: TradingSettings = None
    notifications: NotificationSettings = None
    machine_learning: MachineLearningSettings = None

    debug_mode: bool = True
    log_level: str = "INFO"
    data_storage_path: str = "data/"
    models_storage_path: str = "models/"

    def __post_init__(self):
        if self.technical_indicators is None:
            self.technical_indicators = TechnicalIndicatorSettings()
        if self.fibonacci is None:
            self.fibonacci = FibonacciSettings()
        if self.risk_management is None:
            self.risk_management = RiskManagementSettings()
        if self.image_recognition is None:
            self.image_recognition = ImageRecognitionSettings()
        if self.trading is None:
            self.trading = TradingSettings()
        if self.notifications is None:
            self.notifications = NotificationSettings()
        if self.machine_learning is None:
            self.machine_learning = MachineLearningSettings()

class ConfigManager:
    def __init__(self, config_path: str = "config/bot_config.json"):
        self.config_path = config_path
        self.settings = self.load_config()

    def load_config(self) -> BotSettings:
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    config_dict = json.load(f)
                return self._dict_to_settings(config_dict)
            except Exception as e:
                logging.warning(f"Failed to load config: {e}. Using defaults.")

        return BotSettings()

    def save_config(self):
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        with open(self.config_path, 'w') as f:
            json.dump(self._settings_to_dict(self.settings), f, indent=4)

    def _settings_to_dict(self, settings: BotSettings) -> dict:
        return asdict(settings)

    def _dict_to_settings(self, config_dict: dict) -> BotSettings:
        settings = BotSettings()

        if 'technical_indicators' in config_dict:
            settings.technical_indicators = TechnicalIndicatorSettings(**config_dict['technical_indicators'])
        if 'fibonacci' in config_dict:
            settings.fibonacci = FibonacciSettings(**config_dict['fibonacci'])
        if 'risk_management' in config_dict:
            settings.risk_management = RiskManagementSettings(**config_dict['risk_management'])
        if 'image_recognition' in config_dict:
            settings.image_recognition = ImageRecognitionSettings(**config_dict['image_recognition'])
        if 'trading' in config_dict:
            settings.trading = TradingSettings(**config_dict['trading'])
        if 'notifications' in config_dict:
            settings.notifications = NotificationSettings(**config_dict['notifications'])
        if 'machine_learning' in config_dict:
            settings.machine_learning = MachineLearningSettings(**config_dict['machine_learning'])

        for key in ['debug_mode', 'log_level', 'data_storage_path', 'models_storage_path']:
            if key in config_dict:
                setattr(settings, key, config_dict[key])

        return settings

    def update_setting(self, category: str, setting: str, value):
        if hasattr(self.settings, category):
            category_obj = getattr(self.settings, category)
            if hasattr(category_obj, setting):
                setattr(category_obj, setting, value)
                self.save_config()
                return True
        return False

    def get_setting(self, category: str, setting: str):
        if hasattr(self.settings, category):
            category_obj = getattr(self.settings, category)
            if hasattr(category_obj, setting):
                return getattr(category_obj, setting)
        return None