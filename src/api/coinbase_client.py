"""Coinbase API client for market data."""

import requests
from typing import List, Dict, Optional
from datetime import datetime


class CoinbaseClient:
    """Client for interacting with Coinbase API."""
    
    EXCHANGE_URL = "https://api.exchange.coinbase.com"
    
    # Valid granularity values (in seconds)
    VALID_GRANULARITIES = [60, 300, 900, 3600, 21600, 86400]
    
    def __init__(self):
        """Initialize Coinbase client."""
        self.session = requests.Session()
    
    def get_ohlcv(
        self,
        product_id: str,
        start_time: datetime,
        end_time: datetime,
        interval: int
    ) -> List[Dict]:
        """
        Get OHLCV (Open, High, Low, Close, Volume) candle data.
        
        Args:
            product_id: Trading pair (e.g., "BTC-USD", "ETH-USD")
            start_time: Start datetime
            end_time: End datetime
            interval: Candle interval in seconds (60, 300, 900, 3600, 21600, 86400)
            
        Returns:
            List of dictionaries with OHLCV data:
            [
                {
                    "timestamp": datetime,
                    "open": float,
                    "high": float,
                    "low": float,
                    "close": float,
                    "volume": float
                },
                ...
            ]
        """
        if interval not in self.VALID_GRANULARITIES:
            raise ValueError(
                f"Invalid interval. Must be one of: {self.VALID_GRANULARITIES}"
            )
        
        url = f"{self.EXCHANGE_URL}/products/{product_id}/candles"
        
        # Convert datetime to ISO format timestamps
        start_iso = start_time.isoformat()
        end_iso = end_time.isoformat()
        
        params = {
            "start": start_iso,
            "end": end_iso,
            "granularity": interval
        }
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # Coinbase returns: [time, low, high, open, close, volume]
            # Convert to structured format
            ohlcv_data = []
            for candle in data:
                ohlcv_data.append({
                    "timestamp": datetime.fromtimestamp(candle[0]),
                    "open": float(candle[3]),
                    "high": float(candle[2]),
                    "low": float(candle[1]),
                    "close": float(candle[4]),
                    "volume": float(candle[5])
                })
            
            # Reverse to get chronological order (oldest first)
            return list(reversed(ohlcv_data))
            
        except Exception as e:
            raise Exception(f"Error fetching OHLCV data for {product_id}: {str(e)}")

