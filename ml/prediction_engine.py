# ml/prediction_engine.py
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import logging
from core.base import MarketData, BaseComponent

class FeatureEngineer:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def create_features(self, market_data: List[MarketData], indicators: Dict[str, List[float]]) -> pd.DataFrame:
        """Create comprehensive feature set for ML models"""
        if len(market_data) < 50:
            return pd.DataFrame()

        try:
            # Basic price features
            df = self._create_price_features(market_data)

            # Technical indicator features
            df = self._add_indicator_features(df, indicators)

            # Price action features
            df = self._add_price_action_features(df)

            # Time-based features
            df = self._add_time_features(df, market_data)

            # Volatility features
            df = self._add_volatility_features(df)

            # Momentum features
            df = self._add_momentum_features(df)

            # Pattern features
            df = self._add_pattern_features(df)

            # Remove NaN values
            df = df.dropna()

            return df

        except Exception as e:
            self.logger.error(f"Error creating features: {e}")
            return pd.DataFrame()

    def _create_price_features(self, market_data: List[MarketData]) -> pd.DataFrame:
        """Create basic OHLC features"""
        data = []
        for md in market_data:
            data.append({
                'timestamp': md.timestamp,
                'open': md.open,
                'high': md.high,
                'low': md.low,
                'close': md.close,
                'volume': md.volume
            })

        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)

        # Price ratios
        df['hl_ratio'] = (df['high'] - df['low']) / df['close']
        df['oc_ratio'] = (df['close'] - df['open']) / df['open']

        return df

    def _add_indicator_features(self, df: pd.DataFrame, indicators: Dict[str, List[float]]) -> pd.DataFrame:
        """Add technical indicator features"""
        for name, values in indicators.items():
            if len(values) == len(df):
                df[name] = values

        # Indicator ratios and relationships
        if 'rsi' in df.columns:
            df['rsi_oversold'] = (df['rsi'] < 30).astype(int)
            df['rsi_overbought'] = (df['rsi'] > 70).astype(int)

        if 'macd' in df.columns and 'signal' in df.columns:
            df['macd_signal_diff'] = df['macd'] - df['signal']
            df['macd_bullish'] = (df['macd'] > df['signal']).astype(int)

        if 'bb_upper' in df.columns and 'bb_lower' in df.columns:
            df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

        return df

    def _add_price_action_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price action features"""
        # Returns
        df['return_1'] = df['close'].pct_change(1)
        df['return_5'] = df['close'].pct_change(5)
        df['return_10'] = df['close'].pct_change(10)

        # Price position relative to recent highs/lows
        df['high_10'] = df['high'].rolling(10).max()
        df['low_10'] = df['low'].rolling(10).min()
        df['price_position_10'] = (df['close'] - df['low_10']) / (df['high_10'] - df['low_10'])

        # Gap analysis
        df['gap'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)

        return df

    def _add_time_features(self, df: pd.DataFrame, market_data: List[MarketData]) -> pd.DataFrame:
        """Add time-based features"""
        timestamps = [md.timestamp for md in market_data]

        df['hour'] = [ts.hour for ts in timestamps]
        df['day_of_week'] = [ts.weekday() for ts in timestamps]
        df['is_market_open'] = [(9 <= ts.hour <= 17) for ts in timestamps]

        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        return df

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility-based features"""
        # True Range and ATR
        df['prev_close'] = df['close'].shift(1)
        df['tr1'] = df['high'] - df['low']
        df['tr2'] = abs(df['high'] - df['prev_close'])
        df['tr3'] = abs(df['low'] - df['prev_close'])
        df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        df['atr_14'] = df['true_range'].rolling(14).mean()

        # Volatility ratios
        df['vol_ratio'] = df['true_range'] / df['atr_14']

        # Rolling volatility
        df['volatility_5'] = df['return_1'].rolling(5).std()
        df['volatility_20'] = df['return_1'].rolling(20).std()

        return df

    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum features"""
        # Rate of change
        df['roc_5'] = ((df['close'] - df['close'].shift(5)) / df['close'].shift(5)) * 100
        df['roc_10'] = ((df['close'] - df['close'].shift(10)) / df['close'].shift(10)) * 100

        # Momentum oscillator
        df['momentum_10'] = df['close'] / df['close'].shift(10)

        return df

    def _add_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add candlestick pattern features"""
        # Body and shadow sizes
        df['body_size'] = abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']

        # Pattern indicators
        df['is_doji'] = (df['body_size'] < (df['high'] - df['low']) * 0.1).astype(int)
        df['is_hammer'] = ((df['lower_shadow'] > df['body_size'] * 2) &
                          (df['upper_shadow'] < df['body_size'])).astype(int)

        return df

class PredictionEngine(BaseComponent):
    def __init__(self, config, event_bus):
        super().__init__(config, event_bus)
        self.config = config.machine_learning
        self.feature_engineer = FeatureEngineer()
        self.models = {}
        self.scalers = {}
        self.training_data = []
        self.model_performance = {}

        # Model configurations
        self.model_configs = {
            'random_forest': {
                'class': RandomForestClassifier,
                'params': {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'min_samples_split': 5,
                    'random_state': 42
                }
            },
            'gradient_boosting': {
                'class': GradientBoostingClassifier,
                'params': {
                    'n_estimators': 100,
                    'learning_rate': 0.1,
                    'max_depth': 6,
                    'random_state': 42
                }
            },
            'svm': {
                'class': SVC,
                'params': {
                    'kernel': 'rbf',
                    'C': 1.0,
                    'gamma': 'scale',
                    'probability': True,
                    'random_state': 42
                }
            }
        }

    def initialize(self) -> bool:
        self._ensure_model_directory()
        self._load_models()
        self.logger.info("Prediction Engine initialized")
        return True

    def start(self):
        self._running = True
        self.logger.info("Prediction Engine started")

    def stop(self):
        self._running = False
        self._save_models()
        self.logger.info("Prediction Engine stopped")

    def _ensure_model_directory(self):
        model_dir = "models"  # Use default models directory
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)

    def predict_price_direction(self, market_data: List[MarketData],
                              indicators: Dict[str, List[float]],
                              prediction_horizon: int = None) -> Dict[str, Any]:
        """Predict price direction using ensemble of models"""

        if not self.config.enable_ml:
            return {}

        prediction_horizon = prediction_horizon or self.config.prediction_horizon

        try:
            # Create features
            features_df = self.feature_engineer.create_features(market_data, indicators)
            if features_df.empty:
                return {}

            # Get latest features for prediction
            latest_features = features_df.iloc[-1:].drop(['open', 'high', 'low', 'close', 'volume'], axis=1, errors='ignore')

            # Make predictions with each model
            predictions = {}
            probabilities = {}

            for model_name, model in self.models.items():
                if model and model_name in self.scalers:
                    try:
                        # Scale features
                        scaled_features = self.scalers[model_name].transform(latest_features)

                        # Make prediction
                        prediction = model.predict(scaled_features)[0]
                        probability = model.predict_proba(scaled_features)[0]

                        predictions[model_name] = prediction
                        probabilities[model_name] = {
                            'class_0': probability[0],  # Down/Sell
                            'class_1': probability[1],  # Up/Buy
                            'class_2': probability[2] if len(probability) > 2 else 0.0  # Neutral
                        }

                    except Exception as e:
                        self.logger.error(f"Error making prediction with {model_name}: {e}")

            # Ensemble prediction
            ensemble_prediction = self._ensemble_predictions(predictions, probabilities)

            return {
                'individual_predictions': predictions,
                'probabilities': probabilities,
                'ensemble_prediction': ensemble_prediction,
                'confidence': ensemble_prediction.get('confidence', 0.0),
                'prediction_horizon': prediction_horizon,
                'features_used': list(latest_features.columns),
                'timestamp': datetime.now()
            }

        except Exception as e:
            self.logger.error(f"Error in price direction prediction: {e}")
            return {}

    def _ensemble_predictions(self, predictions: Dict[str, int],
                            probabilities: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Combine predictions from multiple models"""
        if not predictions:
            return {'direction': 0, 'confidence': 0.0}

        # Weight models by their performance
        model_weights = {}
        total_weight = 0

        for model_name in predictions.keys():
            performance = self.model_performance.get(model_name, {})
            accuracy = performance.get('accuracy', 0.5)
            weight = max(accuracy, 0.1)  # Minimum weight
            model_weights[model_name] = weight
            total_weight += weight

        # Normalize weights
        for model_name in model_weights:
            model_weights[model_name] /= total_weight

        # Weighted average of probabilities
        ensemble_probs = {'class_0': 0.0, 'class_1': 0.0, 'class_2': 0.0}

        for model_name, probs in probabilities.items():
            weight = model_weights.get(model_name, 0.0)
            for class_name, prob in probs.items():
                ensemble_probs[class_name] += prob * weight

        # Determine final prediction
        max_class = max(ensemble_probs, key=ensemble_probs.get)
        confidence = ensemble_probs[max_class]

        direction_map = {'class_0': -1, 'class_1': 1, 'class_2': 0}  # Sell, Buy, Hold
        final_direction = direction_map[max_class]

        return {
            'direction': final_direction,
            'confidence': confidence,
            'probabilities': ensemble_probs,
            'model_weights': model_weights
        }

    def train_models(self, market_data: List[MarketData],
                    indicators: Dict[str, List[float]],
                    labels: List[int] = None) -> Dict[str, Dict]:
        """Train all ML models"""

        if not self.config.enable_ml:
            return {}

        try:
            # Create features
            features_df = self.feature_engineer.create_features(market_data, indicators)
            if features_df.empty or len(features_df) < self.config.min_training_samples:
                self.logger.warning("Insufficient data for training")
                return {}

            # Create labels if not provided
            if labels is None:
                labels = self._create_labels(features_df)

            if len(labels) != len(features_df):
                min_len = min(len(labels), len(features_df))
                labels = labels[:min_len]
                features_df = features_df.iloc[:min_len]

            # Prepare features for training
            feature_columns = features_df.drop(['open', 'high', 'low', 'close', 'volume'], axis=1, errors='ignore')

            # Train each model
            training_results = {}

            for model_name, model_config in self.model_configs.items():
                try:
                    result = self._train_single_model(
                        model_name,
                        model_config,
                        feature_columns,
                        labels
                    )
                    training_results[model_name] = result

                except Exception as e:
                    self.logger.error(f"Error training {model_name}: {e}")
                    training_results[model_name] = {'error': str(e)}

            self.logger.info(f"Model training completed for {len(training_results)} models")
            return training_results

        except Exception as e:
            self.logger.error(f"Error in model training: {e}")
            return {}

    def _train_single_model(self, model_name: str, model_config: Dict,
                          features: pd.DataFrame, labels: List[int]) -> Dict:
        """Train a single ML model"""

        # Initialize model
        model_class = model_config['class']
        model_params = model_config['params']
        model = model_class(**model_params)

        # Scale features
        scaler = RobustScaler()
        scaled_features = scaler.fit_transform(features)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            scaled_features, labels, test_size=0.2, random_state=42, stratify=labels
        )

        # Train model
        model.fit(X_train, y_train)

        # Evaluate model
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        y_pred = model.predict(X_test)

        # Cross validation
        cv_scores = cross_val_score(model, scaled_features, labels, cv=5)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        class_report = classification_report(y_test, y_pred, output_dict=True)

        # Store model and scaler
        self.models[model_name] = model
        self.scalers[model_name] = scaler

        # Store performance metrics
        self.model_performance[model_name] = {
            'accuracy': accuracy,
            'train_score': train_score,
            'test_score': test_score,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'classification_report': class_report,
            'last_trained': datetime.now()
        }

        result = {
            'model_name': model_name,
            'accuracy': accuracy,
            'train_score': train_score,
            'test_score': test_score,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'feature_importance': self._get_feature_importance(model, features.columns),
            'training_samples': len(X_train),
            'test_samples': len(X_test)
        }

        return result

    def _create_labels(self, features_df: pd.DataFrame) -> List[int]:
        """Create training labels based on future price movement"""
        labels = []

        horizon = self.config.prediction_horizon
        threshold = 0.001  # 0.1% price movement threshold

        for i in range(len(features_df) - horizon):
            current_price = features_df.iloc[i]['close']
            future_price = features_df.iloc[i + horizon]['close']

            price_change = (future_price - current_price) / current_price

            if price_change > threshold:
                labels.append(1)  # Buy signal
            elif price_change < -threshold:
                labels.append(-1)  # Sell signal
            else:
                labels.append(0)  # Hold signal

        # Pad with neutral labels for remaining samples
        labels.extend([0] * horizon)

        return labels

    def _get_feature_importance(self, model, feature_names: List[str]) -> Dict[str, float]:
        """Get feature importance from trained model"""
        try:
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                return dict(zip(feature_names, importance))
            elif hasattr(model, 'coef_'):
                # For linear models
                importance = np.abs(model.coef_[0])
                return dict(zip(feature_names, importance))
            else:
                return {}
        except:
            return {}

    def _save_models(self):
        """Save trained models and scalers"""
        try:
            model_dir = "models"  # Use default models directory

            for model_name, model in self.models.items():
                if model:
                    model_file = os.path.join(model_dir, f"{model_name}_model.joblib")
                    joblib.dump(model, model_file)

            for scaler_name, scaler in self.scalers.items():
                if scaler:
                    scaler_file = os.path.join(model_dir, f"{scaler_name}_scaler.joblib")
                    joblib.dump(scaler, scaler_file)

            # Save performance metrics
            performance_file = os.path.join(model_dir, "model_performance.joblib")
            joblib.dump(self.model_performance, performance_file)

            self.logger.info("Models saved successfully")

        except Exception as e:
            self.logger.error(f"Error saving models: {e}")

    def _load_models(self):
        """Load previously trained models"""
        try:
            model_dir = "models"  # Use default models directory

            if not os.path.exists(model_dir):
                return

            # Load models
            for model_name in self.model_configs.keys():
                model_file = os.path.join(model_dir, f"{model_name}_model.joblib")
                if os.path.exists(model_file):
                    self.models[model_name] = joblib.load(model_file)

                scaler_file = os.path.join(model_dir, f"{model_name}_scaler.joblib")
                if os.path.exists(scaler_file):
                    self.scalers[model_name] = joblib.load(scaler_file)

            # Load performance metrics
            performance_file = os.path.join(model_dir, "model_performance.joblib")
            if os.path.exists(performance_file):
                self.model_performance = joblib.load(performance_file)

            self.logger.info(f"Loaded {len(self.models)} models")

        except Exception as e:
            self.logger.error(f"Error loading models: {e}")

    def should_retrain(self, trade_count: int) -> bool:
        """Determine if models should be retrained"""
        return (self.config.enable_ml and
                trade_count % self.config.model_retrain_frequency == 0 and
                trade_count > 0)

    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of all models"""
        summary = {
            'models_loaded': list(self.models.keys()),
            'performance': self.model_performance,
            'config': {
                'enable_ml': self.config.enable_ml,
                'prediction_horizon': self.config.prediction_horizon,
                'retrain_frequency': self.config.model_retrain_frequency,
                'min_training_samples': self.config.min_training_samples
            },
            'last_update': datetime.now()
        }

        return summary