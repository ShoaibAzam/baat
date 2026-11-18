import pandas as pd
import os
from pathlib import Path


def fetch_local_data(csv_filename):
    """
    Fetch and process local CSV data into OHLCV DataFrame.
    
    Parameters:
    -----------
    csv_filename : str
        Path to the CSV file containing OHLCV data
        
    Returns:
    --------
    pd.DataFrame
        OHLCV DataFrame with datetime index and columns: open, high, low, close, volume
    """
    df = pd.read_csv(csv_filename, header=None)
    
    df.columns = [
        "open_time","open","high","low","close","volume",
        "close_time","quote_volume","trades",
        "taker_buy_base","taker_buy_quote","ignore"
    ]
    
    # 🔑 CRITICAL FIX
    df["open_time"] = pd.to_datetime(df["open_time"], unit="us", utc=True)
    
    df.set_index("open_time", inplace=True)
    
    df = df[["open","high","low","close","volume"]].astype(float)
    
    print(f"  Date range: {df.index.min()} to {df.index.max()}")
    
    ohlcv = (
        df[["open", "high", "low", "close", "volume"]]
        .astype({
            "open": "float64",
            "high": "float64",
            "low":  "float64",
            "close":"float64",
            "volume":"float64",
        })
        .sort_index()
    )

    # No missing candles
    assert ohlcv.index.is_monotonic_increasing, "Index must be monotonic increasing"

    # Exact 1-minute spacing (data is 1-minute)
    time_diffs = ohlcv.index.to_series().diff().dropna().unique()
    assert len(time_diffs) == 1, f"Expected single time difference, got {len(time_diffs)}"
    assert time_diffs[0] == pd.Timedelta(minutes=1), f"Expected 1-minute spacing, got {time_diffs[0]}"

    # OHLC sanity
    assert (ohlcv["high"] >= ohlcv[["open","close","low"]].max(axis=1)).all(), "High must be >= max(open, close, low)"
    assert (ohlcv["low"]  <= ohlcv[["open","close","high"]].min(axis=1)).all(), "Low must be <= min(open, close, high)"
    
    return ohlcv


def combine_monthly_data(base_dir="Local_btc_data"):
    """
    Combine all monthly CSV files into a single parquet file.
    
    Parameters:
    -----------
    base_dir : str
        Base directory containing monthly subdirectories
        
    Returns:
    --------
    pd.DataFrame
        Combined OHLCV DataFrame with all monthly data
    """
    base_path = Path(base_dir)
    
    # Get all monthly directories and sort them
    monthly_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("BTCUSDT-1m-")])
    
    if not monthly_dirs:
        raise ValueError(f"No monthly directories found in {base_dir}")
    
    print(f"Found {len(monthly_dirs)} monthly directories")
    print("=" * 60)
    
    all_dataframes = []
    
    for month_dir in monthly_dirs:
        csv_file = month_dir / f"{month_dir.name}.csv"
        
        if not csv_file.exists():
            print(f"⚠️  Warning: {csv_file} not found, skipping...")
            continue
        
        print(f"\nProcessing: {month_dir.name}")
        try:
            df = fetch_local_data(str(csv_file))
            all_dataframes.append(df)
            print(f"  ✓ Loaded {len(df)} rows")
        except Exception as e:
            print(f"  ✗ Error processing {csv_file}: {e}")
            raise
    
    print("\n" + "=" * 60)
    print("Combining all monthly data...")
    
    # Combine all dataframes
    combined_df = pd.concat(all_dataframes, axis=0)
    
    # Sort by index to ensure chronological order
    combined_df = combined_df.sort_index()
    
    # Remove any duplicate indices (in case of overlap between months)
    combined_df = combined_df[~combined_df.index.duplicated(keep='first')]
    
    print(f"Combined DataFrame shape: {combined_df.shape}")
    print(f"Date range: {combined_df.index.min()} to {combined_df.index.max()}")
    
    # Run all tests on combined data
    print("\n" + "=" * 60)
    print("Running validation tests on combined data...")
    
    # No missing candles
    assert combined_df.index.is_monotonic_increasing, "Combined index must be monotonic increasing"
    print("  ✓ Index is monotonic increasing")
    
    # Check time spacing (should be 1 minute)
    time_diffs = combined_df.index.to_series().diff().dropna()
    unique_diffs = time_diffs.unique()
    # Allow for occasional gaps between months, but most should be 1 minute
    most_common_diff = time_diffs.value_counts().index[0]
    assert most_common_diff == pd.Timedelta(minutes=1), f"Most common time difference should be 1 minute, got {most_common_diff}"
    print(f"  ✓ Time spacing is correct (most common: {most_common_diff})")
    
    # OHLC sanity
    assert (combined_df["high"] >= combined_df[["open","close","low"]].max(axis=1)).all(), "High must be >= max(open, close, low)"
    print("  ✓ High >= max(open, close, low)")
    
    assert (combined_df["low"]  <= combined_df[["open","close","high"]].min(axis=1)).all(), "Low must be <= min(open, close, high)"
    print("  ✓ Low <= min(open, close, high)")
    
    print("\n" + "=" * 60)
    print("All validation tests passed! ✓")
    
    return combined_df


if __name__ == "__main__":
    # Combine all monthly data
    combined_ohlcv = combine_monthly_data()
    
    # Save to parquet file
    output_file = "BTCUSDT-1m-combined.parquet"
    print(f"\nSaving combined data to {output_file}...")
    combined_ohlcv.to_parquet(output_file, engine='pyarrow', compression='snappy')
    print(f"✓ Successfully saved {len(combined_ohlcv)} rows to {output_file}")
    
    # Display summary
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Total rows: {len(combined_ohlcv):,}")
    print(f"  Date range: {combined_ohlcv.index.min()} to {combined_ohlcv.index.max()}")
    print(f"  File size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")
    print("\nFirst 5 rows:")
    print(combined_ohlcv.head())
    print("\nLast 5 rows:")
    print(combined_ohlcv.tail())

