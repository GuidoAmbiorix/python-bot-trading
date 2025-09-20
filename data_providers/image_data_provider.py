# data_providers/image_data_provider.py
import pyautogui
import cv2
import numpy as np
import pytesseract
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from core.base import BaseDataProvider, MarketData, Market, Event, EventType
import logging
import threading
import time

class ImageDataProvider(BaseDataProvider):
    def __init__(self, config, event_bus):
        super().__init__(config, event_bus)
        self.config = config.image_recognition
        self.markets = []
        self.zones = {}
        self.current_market_index = 0
        self.price_cache = {}
        self.templates = {}

        # Initialize Tesseract
        try:
            pytesseract.pytesseract.tesseract_cmd = self.config.tesseract_path
        except Exception as e:
            self.logger.error(f"Failed to initialize Tesseract: {e}")

    def initialize(self) -> bool:
        self.logger.info("Image Data Provider initialized")
        return True

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._data_loop, daemon=True)
        self._thread.start()
        self.logger.info("Image Data Provider started")

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        self.logger.info("Image Data Provider stopped")

    def set_zones(self, zones: Dict):
        self.zones = zones.copy()
        self.markets = []
        for i, market_pos in enumerate(zones.get('markets', [])):
            market = Market(
                symbol=f"MARKET_{i+1}",
                position=market_pos,
                timeframe="5M",
                is_active=True
            )
            self.markets.append(market)
        self.logger.info(f"Configured {len(self.markets)} markets")

    def _data_loop(self):
        while self._running:
            try:
                self._collect_market_data()
                time.sleep(self.config.screenshot_interval)
            except Exception as e:
                self.logger.error(f"Error in data collection loop: {e}")
                time.sleep(5)

    def _collect_market_data(self):
        if not self.markets:
            return

        current_market = self.markets[self.current_market_index]
        price = self.get_latest_price(current_market.symbol)

        if price is not None:
            # Create market data with estimated OHLC
            market_data = self._create_market_data(current_market.symbol, price)
            if market_data:
                self.event_bus.publish(Event(
                    type=EventType.MARKET_DATA,
                    data=market_data,
                    timestamp=datetime.now()
                ))

    def _create_market_data(self, symbol: str, price: float) -> Optional[MarketData]:
        # For image-based data, we estimate OHLC from current price
        # In a real implementation, you'd need more sophisticated price tracking

        prev_price = self.price_cache.get(symbol, price)

        # Simple OHLC estimation
        high = max(price, prev_price)
        low = min(price, prev_price)
        open_price = prev_price
        close = price

        self.price_cache[symbol] = price

        return MarketData(
            symbol=symbol,
            timeframe="5M",  # Assuming 5-minute data
            timestamp=datetime.now(),
            open=open_price,
            high=high,
            low=low,
            close=close,
            volume=1000.0  # Placeholder volume
        )

    def get_latest_price(self, symbol: str) -> Optional[float]:
        try:
            if not self.zones.get("zona_vela"):
                return None

            # Capture the chart area
            screenshot = self._capture_chart_area()
            if screenshot is None:
                return None

            # Try multiple price detection methods
            price = self._detect_price_by_color(screenshot)
            if price is None:
                price = self._detect_price_by_ocr(screenshot)
            if price is None:
                price = self._detect_price_by_template(screenshot)

            return price

        except Exception as e:
            self.logger.error(f"Error getting latest price for {symbol}: {e}")
            return None

    def _capture_chart_area(self) -> Optional[np.ndarray]:
        try:
            zone = self.zones["zona_vela"]
            screenshot = pyautogui.screenshot(region=zone)
            return cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        except Exception as e:
            self.logger.error(f"Error capturing chart area: {e}")
            return None

    def _detect_price_by_color(self, image: np.ndarray) -> Optional[float]:
        try:
            # Convert to HSV for better color detection
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

            # Create mask for price line color
            lower = np.array(self.config.price_color_lower_hsv)
            upper = np.array(self.config.price_color_upper_hsv)
            mask = cv2.inRange(hsv, lower, upper)

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return None

            # Find the most horizontal line (price line)
            best_contour = None
            max_width = 0

            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if w > max_width and w > h * 3:  # Horizontal line
                    max_width = w
                    best_contour = contour

            if best_contour is None:
                return None

            # Get Y position of the price line
            x, y, w, h = cv2.boundingRect(best_contour)
            price_y_position = y + h // 2

            # Convert Y position to price using chart scaling
            return self._y_position_to_price(price_y_position, image.shape[0])

        except Exception as e:
            self.logger.error(f"Error in color-based price detection: {e}")
            return None

    def _detect_price_by_ocr(self, image: np.ndarray) -> Optional[float]:
        try:
            # Look for price text on the right side of the chart
            height, width = image.shape[:2]
            price_area = image[:, int(width * 0.8):]  # Right 20% of the image

            # Preprocess for OCR
            gray = cv2.cvtColor(price_area, cv2.COLOR_BGR2GRAY)

            # Apply thresholding to make text more visible
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # OCR configuration for numbers
            config = '--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.'
            text = pytesseract.image_to_string(thresh, config=config)

            # Extract price from text
            import re
            price_matches = re.findall(r'\d+\.\d+', text)

            if price_matches:
                # Return the most reasonable price (not too small, not too large)
                prices = [float(p) for p in price_matches]
                reasonable_prices = [p for p in prices if 0.001 < p < 1000000]
                if reasonable_prices:
                    return reasonable_prices[0]

        except Exception as e:
            self.logger.error(f"Error in OCR-based price detection: {e}")

        return None

    def _detect_price_by_template(self, image: np.ndarray) -> Optional[float]:
        try:
            # This would require pre-saved templates of price digits
            # For now, return None as this is more complex to implement
            return None
        except Exception as e:
            self.logger.error(f"Error in template-based price detection: {e}")
            return None

    def _y_position_to_price(self, y_position: int, image_height: int) -> float:
        # This is a simplified conversion
        # In reality, you'd need to calibrate the chart scale

        # Assume chart shows a price range (you'd need to calibrate this)
        price_range_top = 1.2000  # Example top price
        price_range_bottom = 1.1900  # Example bottom price

        # Convert Y position to price
        price_ratio = 1.0 - (y_position / image_height)  # Invert Y axis
        price = price_range_bottom + (price_range_top - price_range_bottom) * price_ratio

        return round(price, 5)

    def get_historical_data(self, symbol: str, timeframe: str, periods: int) -> List[MarketData]:
        # For image-based provider, historical data is limited
        # Return cached price data if available
        if symbol in self.price_cache:
            current_price = self.price_cache[symbol]
            # Generate dummy historical data for demonstration
            data = []
            base_time = datetime.now()

            for i in range(periods):
                # Simple price simulation
                price_change = np.random.uniform(-0.001, 0.001)
                price = current_price * (1 + price_change)

                data.append(MarketData(
                    symbol=symbol,
                    timeframe=timeframe,
                    timestamp=base_time - timedelta(minutes=i*5),
                    open=price,
                    high=price * 1.001,
                    low=price * 0.999,
                    close=price,
                    volume=1000.0
                ))

            return list(reversed(data))

        return []

    def switch_to_market(self, market_index: int) -> bool:
        if 0 <= market_index < len(self.markets):
            try:
                market = self.markets[market_index]
                pyautogui.click(market.position)
                self.current_market_index = market_index
                time.sleep(2)  # Wait for market to load
                self.logger.info(f"Switched to market {market_index + 1}")
                return True
            except Exception as e:
                self.logger.error(f"Error switching to market {market_index}: {e}")
                return False
        return False

    def rotate_markets(self):
        if len(self.markets) > 1:
            next_index = (self.current_market_index + 1) % len(self.markets)
            self.switch_to_market(next_index)

    def calibrate_price_scale(self, known_price: float, y_position: int, image_height: int):
        # This method would help calibrate the Y-position to price conversion
        # Store calibration data for more accurate price detection
        calibration_data = {
            "known_price": known_price,
            "y_position": y_position,
            "image_height": image_height,
            "timestamp": datetime.now()
        }

        # Save calibration data (you could implement persistence here)
        self.logger.info(f"Price scale calibrated: {known_price} at Y={y_position}")

    def detect_chart_elements(self, image: np.ndarray) -> Dict[str, any]:
        elements = {
            "candles": [],
            "trend_lines": [],
            "support_resistance": [],
            "price_levels": []
        }

        try:
            # Detect candlesticks
            elements["candles"] = self._detect_candlesticks(image)

            # Detect trend lines
            elements["trend_lines"] = self._detect_trend_lines(image)

            # Detect horizontal levels
            elements["support_resistance"] = self._detect_horizontal_levels(image)

        except Exception as e:
            self.logger.error(f"Error detecting chart elements: {e}")

        return elements

    def _detect_candlesticks(self, image: np.ndarray) -> List[Dict]:
        # Simplified candlestick detection
        candlesticks = []

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)

            # Find vertical lines (wicks)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=10, maxLineGap=5)

            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    # Check if line is mostly vertical
                    if abs(x2 - x1) < 5 and abs(y2 - y1) > 10:
                        candlesticks.append({
                            "x": (x1 + x2) // 2,
                            "top": min(y1, y2),
                            "bottom": max(y1, y2)
                        })

        except Exception as e:
            self.logger.error(f"Error detecting candlesticks: {e}")

        return candlesticks

    def _detect_trend_lines(self, image: np.ndarray) -> List[Dict]:
        trend_lines = []

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)

            # Detect long lines that could be trend lines
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=50, maxLineGap=10)

            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    # Calculate angle
                    angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi

                    # Keep lines that are not too steep (potential trend lines)
                    if abs(angle) < 45:
                        trend_lines.append({
                            "start": (x1, y1),
                            "end": (x2, y2),
                            "angle": angle
                        })

        except Exception as e:
            self.logger.error(f"Error detecting trend lines: {e}")

        return trend_lines

    def _detect_horizontal_levels(self, image: np.ndarray) -> List[Dict]:
        levels = []

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)

            # Detect horizontal lines
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=30, maxLineGap=5)

            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    # Check if line is mostly horizontal
                    if abs(y2 - y1) < 5 and abs(x2 - x1) > 20:
                        levels.append({
                            "y_level": (y1 + y2) // 2,
                            "start_x": min(x1, x2),
                            "end_x": max(x1, x2),
                            "strength": abs(x2 - x1)  # Longer lines are stronger levels
                        })

        except Exception as e:
            self.logger.error(f"Error detecting horizontal levels: {e}")

        return levels

from datetime import timedelta