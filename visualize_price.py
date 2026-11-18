"""Example script to fetch and visualize OHLCV data as candlestick charts."""

import sys
from datetime import datetime
from src.api.coinbase_client import CoinbaseClient
from src.visualization import plot_candlesticks, plot_candlesticks_interactive
from test_price import parse_datetime, parse_interval


def main(
    asset_input="BTC",
    interval_input="1h",
    starttime_input="2024-01-01",
    endtime_input="2024-01-02",
    chart_type="static",
    show_volume=True,
    save_path=None
):
    """
    Fetch and visualize OHLCV data as candlestick charts.
    
    Args:
        asset_input: Trading pair (e.g., BTC, BTC-USD, ETH-USD)
        interval_input: Candle interval (60, 300, 900, 3600, 21600, 86400 or 1m, 5m, 15m, 1h, 6h, 1d)
        starttime_input: Start time (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)
        endtime_input: End time (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)
        chart_type: "static" (matplotlib) or "interactive" (plotly)
        show_volume: Whether to display volume bars
        save_path: Optional path to save the chart (e.g., "chart.png")
    """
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
        print(f"Generating {chart_type} candlestick chart...")
        print()
        
        # Create title
        title = f"{asset} - {interval_input} ({start_time.strftime('%Y-%m-%d')} to {end_time.strftime('%Y-%m-%d')})"
        
        # Plot chart
        if chart_type == "interactive":
            plot_candlesticks_interactive(
                ohlcv_data,
                title=title,
                show_volume=show_volume
            )
        else:
            plot_candlesticks(
                ohlcv_data,
                title=title,
                show_volume=show_volume,
                save_path=save_path
            )
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Example usage - modify these values as needed
    main(
        asset_input="BTC",
        interval_input="1h",
        starttime_input="2024-01-01",
        endtime_input="2024-01-03",
        chart_type="interactive",  # or "interactive"
        show_volume=True,
        save_path=None  # or "candlestick_chart.png" to save
    )

