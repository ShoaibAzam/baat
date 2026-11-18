import pandas as pd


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
    
    print(df.index.min(), df.index.max())
    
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
    assert ohlcv.index.is_monotonic_increasing

    # Exact 1-hour spacing
    assert ohlcv.index.to_series().diff().dropna().unique()[0] == pd.Timedelta(hours=1)

    # OHLC sanity
    assert (ohlcv["high"] >= ohlcv[["open","close","low"]].max(axis=1)).all()
    assert (ohlcv["low"]  <= ohlcv[["open","close","high"]].min(axis=1)).all()
    
    return ohlcv


ohlcv = fetch_local_data("BTCUSDT-1h-2025-11.csv")


print(ohlcv.head(5))


# No missing candles
assert ohlcv.index.is_monotonic_increasing

# Exact 1-hour spacing
assert ohlcv.index.to_series().diff().dropna().unique()[0] == pd.Timedelta(hours=1)

# OHLC sanity
assert (ohlcv["high"] >= ohlcv[["open","close","low"]].max(axis=1)).all()
assert (ohlcv["low"]  <= ohlcv[["open","close","high"]].min(axis=1)).all()

