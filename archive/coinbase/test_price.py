"""Test file to fetch and display OHLCV data from Coinbase API."""

import sys
import json
from datetime import datetime
from src.api.coinbase_client import CoinbaseClient


def parse_datetime(date_string: str) -> datetime:
    """
    Parse datetime string in various formats.
    
    Supports:
    - YYYY-MM-DD
    - YYYY-MM-DD HH:MM:SS
    - YYYY-MM-DDTHH:MM:SS
    """
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d"
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(date_string, fmt)
        except ValueError:
            continue
    
    raise ValueError(f"Unable to parse datetime: {date_string}")


def parse_interval(interval_str: str) -> int:
    """
    Parse interval string to seconds.
    
    Supports:
    - Integer (seconds): 60, 300, 900, 3600, 21600, 86400
    - String formats: "1m", "5m", "15m", "1h", "6h", "1d"
    """
    # Try as integer first
    try:
        interval = int(interval_str)
        if interval in CoinbaseClient.VALID_GRANULARITIES:
            return interval
        raise ValueError(f"Invalid interval: {interval}. Must be one of {CoinbaseClient.VALID_GRANULARITIES}")
    except ValueError:
        pass
    
    # Try string formats
    interval_map = {
        "1m": 60,
        "5m": 300,
        "15m": 900,
        "1h": 3600,
        "6h": 21600,
        "1d": 86400
    }
    
    interval_lower = interval_str.lower()
    if interval_lower in interval_map:
        return interval_map[interval_lower]
    
    raise ValueError(f"Invalid interval format: {interval_str}")


def format_ohlcv_output(ohlcv_data: list, output_format: str = "table") -> str:
    """
    Format OHLCV data for output.
    
    Args:
        ohlcv_data: List of OHLCV dictionaries
        output_format: "table", "json", or "csv"
    """
    if output_format == "json":
        # Convert datetime to ISO string for JSON
        json_data = []
        for candle in ohlcv_data:
            json_data.append({
                "timestamp": candle["timestamp"].isoformat(),
                "open": candle["open"],
                "high": candle["high"],
                "low": candle["low"],
                "close": candle["close"],
                "volume": candle["volume"]
            })
        return json.dumps(json_data, indent=2)
    
    elif output_format == "csv":
        lines = ["timestamp,open,high,low,close,volume"]
        for candle in ohlcv_data:
            lines.append(
                f"{candle['timestamp'].isoformat()},"
                f"{candle['open']},{candle['high']},{candle['low']},"
                f"{candle['close']},{candle['volume']}"
            )
        return "\n".join(lines)
    
    else:  # table format
        lines = []
        lines.append("=" * 100)
        lines.append(f"{'Timestamp':<20} {'Open':>12} {'High':>12} {'Low':>12} {'Close':>12} {'Volume':>15}")
        lines.append("-" * 100)
        
        for candle in ohlcv_data:
            lines.append(
                f"{candle['timestamp'].strftime('%Y-%m-%d %H:%M:%S'):<20} "
                f"${candle['open']:>11,.2f} "
                f"${candle['high']:>11,.2f} "
                f"${candle['low']:>11,.2f} "
                f"${candle['close']:>11,.2f} "
                f"{candle['volume']:>15,.6f}"
            )
        
        lines.append("=" * 100)
        return "\n".join(lines)


def main(asset_input="BTC", interval_input="1h", starttime_input="2024-01-01", endtime_input="2024-01-02", format_input="table"):
    """Fetch and display OHLCV data."""
    # Initialize input parameters
    asset_input = "BTC"  # Trading pair (e.g., BTC, BTC-USD, ETH-USD)
    interval_input = "1h"  # Candle interval (60, 300, 900, 3600, 21600, 86400 or 1m, 5m, 15m, 1h, 6h, 1d)
    starttime_input = "2024-01-01"  # Start time (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)
    endtime_input = "2024-01-02"  # End time (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)
    format_input = "table"  # Output format: "table", "json", or "csv"
    
    # Process asset
    asset = asset_input.upper()
    if "-" not in asset:
        asset = f"{asset}-USD"
    
    # Parse interval
    try:
        interval = parse_interval(interval_input)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Parse datetimes
    try:
        start_time = parse_datetime(starttime_input)
        end_time = parse_datetime(endtime_input)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Validate time range
    if start_time >= end_time:
        print("Error: Start time must be before end time")
        sys.exit(1)
    
    # Validate output format
    if format_input not in ["table", "json", "csv"]:
        print(f"Warning: Invalid format '{format_input}', using default 'table'")
        format_input = "table"
    
    print("=" * 100)
    print(f"Fetching OHLCV data for {asset}")
    print(f"Interval: {interval_input} ({interval} seconds)")
    print(f"Start: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)
    print()
    
    # Fetch data
    client = CoinbaseClient()
    
    try:
        ohlcv_data = client.get_ohlcv(asset, start_time, end_time, interval)
        
        if not ohlcv_data:
            print("No data found for the specified time range.")
            sys.exit(0)
        
        print(f"Retrieved {len(ohlcv_data)} candles")
        print()
        
        # Format and print output
        output = format_ohlcv_output(ohlcv_data, format_input)
        print(output)
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main(asset_input="BTC", interval_input="1h", starttime_input="2024-01-01", endtime_input="2024-01-02", format_input="table")
