# Advanced Trading Bot v3.0

A comprehensive, professional-grade automated trading bot with advanced technical analysis, machine learning, multi-timeframe analysis, and robust risk management.

## 🚀 Features

### Technical Analysis
- **Moving Averages**: SMA, EMA with multiple periods
- **Momentum Indicators**: RSI, MACD, Stochastic, Williams %R
- **Volatility Indicators**: Bollinger Bands, ATR
- **Volume Indicators**: OBV, VWAP
- **Fibonacci Analysis**: Retracements, Extensions, Time Zones
- **Chart Patterns**: Candlestick patterns, Support/Resistance, Triangles, Head & Shoulders

### Machine Learning
- **Ensemble Models**: Random Forest, Gradient Boosting, SVM
- **Feature Engineering**: 50+ technical and price action features
- **Prediction Engine**: Price direction prediction with confidence scores
- **Model Management**: Automatic retraining and performance tracking

### Multi-Timeframe Analysis
- **Timeframe Confluence**: 1M, 5M, 15M, 1H analysis
- **Trend Detection**: Higher timeframe trend filtering
- **Signal Confluence**: Cross-timeframe signal validation

### Risk Management
- **Position Sizing**: Kelly Criterion, Volatility-based, Fixed percentage
- **Stop Loss/Take Profit**: ATR-based dynamic levels
- **Trailing Stops**: Adaptive trailing stop management
- **Risk Limits**: Daily/weekly loss limits, max positions
- **Portfolio Heat**: Correlation analysis and exposure management

### Portfolio Management
- **Performance Tracking**: 20+ metrics including Sharpe, Sortino, Calmar ratios
- **Drawdown Analysis**: Real-time drawdown monitoring
- **Trade Analytics**: Win rate, profit factor, expectancy
- **Risk Metrics**: VaR, maximum consecutive losses

### Execution & Monitoring
- **Image Recognition**: Chart reading via computer vision
- **GUI Automation**: Automated order execution
- **Real-time Alerts**: Email and Telegram notifications
- **Comprehensive Logging**: Trade logs, error tracking, performance logs

## 📋 Requirements

### Software Dependencies
```bash
pip install -r requirements.txt
```

### System Requirements
- **Tesseract OCR**: Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
- **Python 3.8+**
- **Windows 10/11** (for GUI automation)
- **Trading Platform**: cTrader (configured and visible)

## 🔧 Installation

1. **Clone/Download** the project to your desired directory

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Install Tesseract OCR**:
   - Download from [Tesseract GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
   - Install to default location: `C:\Program Files\Tesseract-OCR\`
   - Or update the path in `config/settings.py`

4. **Setup Trading Platform**:
   - Open cTrader
   - Ensure all trading buttons are visible
   - Have markets/instruments ready for trading

## 🚀 Usage

### Basic Startup
```bash
python main.py
```

### Configuration Process
1. **Zone Configuration**: The bot will guide you through configuring:
   - Chart area for price detection
   - Buy/Sell buttons
   - Order confirmation button
   - Market selection tabs

2. **Trading Start**: After configuration, the bot will:
   - Begin analyzing markets
   - Generate trading signals
   - Execute trades based on strategy
   - Monitor positions and risk

### Interactive Commands
- `s` - Show current status
- `p` - Display portfolio report
- `q` - Quit the bot
- `h` - Show help

## ⚙️ Configuration

### Main Configuration File: `config/settings.py`

#### Technical Indicators
```python
sma_fast: int = 5          # Fast moving average period
sma_slow: int = 15         # Slow moving average period
sma_filter: int = 50       # Trend filter period
rsi_period: int = 14       # RSI calculation period
```

#### Risk Management
```python
max_risk_per_trade: float = 0.02      # 2% risk per trade
max_daily_loss: float = 0.06          # 6% daily loss limit
stop_loss_atr_multiplier: float = 2.0 # Stop loss distance
take_profit_multiplier: float = 3.0   # Risk:Reward ratio
```

#### Machine Learning
```python
enable_ml: bool = True                # Enable ML predictions
model_retrain_frequency: int = 100    # Retrain every N trades
prediction_horizon: int = 10          # Predict N bars ahead
```

## 📊 Strategy Logic

### Signal Generation
The bot combines multiple analysis methods:

1. **Trend Analysis** (25% weight)
   - Multi-timeframe trend alignment
   - Moving average confluence

2. **Momentum Analysis** (20% weight)
   - RSI, MACD, Stochastic alignment
   - Momentum divergence detection

3. **Fibonacci Analysis** (15% weight)
   - Support/resistance at Fib levels
   - Extension target identification

4. **Pattern Recognition** (15% weight)
   - Candlestick reversal patterns
   - Chart pattern breakouts

5. **Volume Analysis** (10% weight)
   - Volume confirmation
   - Volume profile analysis

6. **Machine Learning** (15% weight)
   - Ensemble model predictions
   - Feature-based analysis

### Entry Conditions
- **Minimum Signal Strength**: 60%
- **Multi-timeframe Confluence**: Required
- **Risk-Reward Ratio**: Minimum 1.5:1
- **Risk Limits Check**: Must pass all risk checks

### Exit Conditions
- **Stop Loss**: ATR-based or Fibonacci levels
- **Take Profit**: Risk-reward based targets
- **Trailing Stops**: Dynamic ATR-based trailing
- **Time-based**: Maximum position holding time
- **Opposite Signal**: Strong counter-trend signals

## 📈 Performance Monitoring

### Real-time Metrics
- Win Rate
- Profit Factor
- Sharpe Ratio
- Maximum Drawdown
- Current P&L

### Portfolio Analytics
- Monthly returns
- Risk-adjusted returns
- Correlation analysis
- Trade distribution analysis

### Alerts & Notifications
- Trade execution alerts
- Risk limit warnings
- System error notifications
- Performance summaries

## 🔒 Risk Management Features

### Position Management
- **Dynamic Position Sizing**: Based on volatility and account equity
- **Correlation Limits**: Prevents over-exposure to correlated assets
- **Maximum Positions**: Limits concurrent trades

### Emergency Protocols
- **Daily Loss Limits**: Auto-shutdown on excessive losses
- **Weekly Loss Limits**: Extended period protection
- **Emergency Close All**: Manual emergency position closure

### Performance Protection
- **Drawdown Monitoring**: Real-time drawdown tracking
- **Recovery Factor**: Drawdown recovery analysis
- **Risk-Adjusted Sizing**: Reduces size during poor performance

## 📝 Logging & Analysis

### Log Files
- `logs/trading_bot.log` - General bot operations
- `logs/trades.log` - All trade executions
- `logs/errors.log` - Error tracking
- `logs/performance.log` - Performance metrics

### Data Storage
- `data/portfolio_data.json` - Portfolio state
- `models/` - Trained ML models
- Trade history CSV exports

## ⚠️ Important Notes

### Risk Disclaimer
- **This is educational software** for learning automated trading concepts
- **Test thoroughly** with demo accounts before live trading
- **Past performance does not guarantee future results**
- **Trading involves substantial risk** of loss

### System Requirements
- **Stable Internet**: Required for real-time operation
- **Dedicated Machine**: Recommended for uninterrupted operation
- **Screen Resolution**: 1920x1080 or higher recommended
- **No Interference**: Screen should remain unobstructed during operation

### Limitations
- **Platform Dependency**: Currently supports cTrader only
- **GUI Automation**: Sensitive to UI changes and screen resolution
- **Single Market Focus**: Analyzes one market at a time
- **Manual Position Closure**: Positions must be manually closed in platform

## 🛠️ Troubleshooting

### Common Issues

1. **Tesseract Not Found**
   ```
   Update tesseract_path in config/settings.py
   ```

2. **GUI Automation Fails**
   ```
   Reconfigure zones with proper screen resolution
   Ensure trading platform is visible and unobstructed
   ```

3. **Price Detection Issues**
   ```
   Adjust price color HSV values in configuration
   Ensure chart has clear price line visibility
   ```

4. **ML Models Not Loading**
   ```
   Check models directory exists
   Retrain models if corruption detected
   ```

## 📚 Architecture Overview

```
Trading Bot v3.0
├── config/           # Configuration management
├── core/             # Base classes and event system
├── analysis/         # Technical analysis modules
├── ml/               # Machine learning components
├── strategies/       # Trading strategy engine
├── risk_management/  # Risk and position management
├── portfolio/        # Portfolio tracking and analytics
├── execution/        # Trade execution engine
├── data_providers/   # Market data providers
├── utils/            # Logging and utilities
└── main.py          # Main application entry point
```

## 🔮 Future Enhancements

- API-based data providers (MT4/MT5, Interactive Brokers)
- Web-based dashboard for remote monitoring
- Advanced pattern recognition with deep learning
- Multi-asset portfolio optimization
- Social trading signal integration
- Mobile app for monitoring and alerts

## 📞 Support

For issues, questions, or contributions:
1. Check the troubleshooting section
2. Review log files for error details
3. Ensure all dependencies are properly installed
4. Test with demo account before live trading

---

**Remember**: Always test extensively with demo accounts and never risk more than you can afford to lose. This software is provided for educational purposes and comes with no guarantees of profitability.#   p y t h o n - b o t - t r a d i n g  
 