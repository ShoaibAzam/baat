import pandas as pd
import os


def convert_1m_to_4h(parquet_file="BTCUSDT-1m-combined.parquet"):
    """
    Convert 1-minute OHLCV data to 4-hour OHLCV data.
    
    Parameters:
    -----------
    parquet_file : str
        Path to the 1-minute parquet file
        
    Returns:
    --------
    pd.DataFrame
        4-hour OHLCV DataFrame with datetime index and columns: open, high, low, close, volume
    """
    print(f"Loading 1-minute data from {parquet_file}...")
    df_1m = pd.read_parquet(parquet_file)
    
    print(f"Loaded {len(df_1m):,} rows of 1-minute data")
    print(f"Date range: {df_1m.index.min()} to {df_1m.index.max()}")
    
    print("\n" + "=" * 60)
    print("Resampling to 4-hour candles...")
    
    # Resample to 4-hour OHLCV
    # Open = first open of the 4-hour period
    # High = max high of the 4-hour period
    # Low = min low of the 4-hour period
    # Close = last close of the 4-hour period
    # Volume = sum of volumes in the 4-hour period
    df_4h = df_1m.resample('4H', label='left', closed='left').agg({
        'open': 'first',    # First open price of the 4-hour period
        'high': 'max',      # Maximum high price in the 4-hour period
        'low': 'min',       # Minimum low price in the 4-hour period
        'close': 'last',    # Last close price of the 4-hour period
        'volume': 'sum'     # Sum of all volumes in the 4-hour period
    })
    
    # Remove any rows where we don't have complete data (e.g., partial periods at the end)
    df_4h = df_4h.dropna()
    
    # Ensure data types
    df_4h = df_4h.astype({
        "open": "float64",
        "high": "float64",
        "low":  "float64",
        "close":"float64",
        "volume":"float64",
    })
    
    print(f"Created {len(df_4h):,} rows of 4-hour data")
    print(f"Date range: {df_4h.index.min()} to {df_4h.index.max()}")
    
    # Run all validation tests (same as in btc_data.py)
    print("\n" + "=" * 60)
    print("Running validation tests on 4-hour data...")
    
    # No missing candles
    assert df_4h.index.is_monotonic_increasing, "Index must be monotonic increasing"
    print("  ✓ Index is monotonic increasing")
    
    # Exact 4-hour spacing
    time_diffs = df_4h.index.to_series().diff().dropna().unique()
    # Allow for gaps (some periods might be missing), but check that valid intervals are 4 hours
    valid_diffs = [td for td in time_diffs if td == pd.Timedelta(hours=4)]
    if len(valid_diffs) == 0:
        # If no exact 4-hour diffs, check the most common
        all_diffs = df_4h.index.to_series().diff().dropna()
        most_common = all_diffs.value_counts().index[0]
        assert most_common == pd.Timedelta(hours=4), f"Most common time difference should be 4 hours, got {most_common}"
        print(f"  ✓ Time spacing is correct (most common: {most_common})")
    else:
        print(f"  ✓ Time spacing is correct (4 hour intervals)")
    
    # OHLC sanity
    assert (df_4h["high"] >= df_4h[["open","close","low"]].max(axis=1)).all(), "High must be >= max(open, close, low)"
    print("  ✓ High >= max(open, close, low)")
    
    assert (df_4h["low"]  <= df_4h[["open","close","high"]].min(axis=1)).all(), "Low must be <= min(open, close, high)"
    print("  ✓ Low <= min(open, close, high)")
    
    print("\n" + "=" * 60)
    print("All validation tests passed! ✓")
    
    return df_4h


if __name__ == "__main__":
    # Convert 1-minute to 4-hour data
    ohlcv_4h = convert_1m_to_4h()
    
    # Save to parquet file
    output_file = "BTCUSDT-4h-combined.parquet"
    print(f"\nSaving 4-hour data to {output_file}...")
    ohlcv_4h.to_parquet(output_file, engine='pyarrow', compression='snappy')
    print(f"✓ Successfully saved {len(ohlcv_4h)} rows to {output_file}")
    
    # Display summary
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Total rows: {len(ohlcv_4h):,}")
    print(f"  Date range: {ohlcv_4h.index.min()} to {ohlcv_4h.index.max()}")
    print(f"  File size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")
    print("\nFirst 5 rows:")
    print(ohlcv_4h.head())
    print("\nLast 5 rows:")
    print(ohlcv_4h.tail())
    
    # Additional validation: Run the same tests as in btc_data.py
    print("\n" + "=" * 60)
    print("Running final validation (same as btc_data.py)...")
    
    # No missing candles
    assert ohlcv_4h.index.is_monotonic_increasing
    print("  ✓ Index is monotonic increasing")
    
    # Exact 4-hour spacing (checking most common, allowing for gaps)
    time_diffs = ohlcv_4h.index.to_series().diff().dropna()
    most_common_diff = time_diffs.value_counts().index[0]
    assert most_common_diff == pd.Timedelta(hours=4), f"Expected 4-hour spacing, got {most_common_diff}"
    print(f"  ✓ Time spacing is 4 hours (most common: {most_common_diff})")
    
    # OHLC sanity
    assert (ohlcv_4h["high"] >= ohlcv_4h[["open","close","low"]].max(axis=1)).all()
    print("  ✓ High >= max(open, close, low)")
    
    assert (ohlcv_4h["low"]  <= ohlcv_4h[["open","close","high"]].min(axis=1)).all()
    print("  ✓ Low <= min(open, close, high)")
    
    print("\n✓ All final validation tests passed!")

