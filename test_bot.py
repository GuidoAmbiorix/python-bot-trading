# test_bot.py - Simple test to verify bot components work
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("Testing Trading Bot Components...")

try:
    # Test imports
    from config.settings import ConfigManager
    from core.base import EventBus
    print("SUCCESS: Core imports successful")

    # Test config
    config_manager = ConfigManager()
    config = config_manager.settings
    print("SUCCESS: Configuration loaded successfully")

    # Test event bus
    event_bus = EventBus()
    print("SUCCESS: Event bus created successfully")

    # Test data provider
    from data_providers.image_data_provider import ImageDataProvider
    data_provider = ImageDataProvider(config, event_bus)
    print("SUCCESS: Data provider created successfully")

    # Test technical analysis
    from analysis.technical_indicators import TechnicalIndicators
    ta = TechnicalIndicators(config)
    print("SUCCESS: Technical analysis module loaded")

    # Test machine learning
    from ml.prediction_engine import PredictionEngine
    ml_engine = PredictionEngine(config, event_bus)
    print("SUCCESS: Machine learning engine loaded")

    # Test strategy
    from strategies.strategy_engine import AdvancedTradingStrategy
    strategy = AdvancedTradingStrategy("TestStrategy", config, event_bus)
    print("SUCCESS: Trading strategy loaded")

    print("\nALL TESTS PASSED!")
    print("\nThe bot is ready to run. To start:")
    print("1. Ensure cTrader is open and visible")
    print("2. Run: python main.py")
    print("3. Follow the zone configuration prompts")
    print("4. The bot will start trading automatically")

except Exception as e:
    print(f"ERROR: Test failed: {e}")
    import traceback
    traceback.print_exc()