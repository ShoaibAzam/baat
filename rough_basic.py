import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json


# Query candles for BTC-USD
# Using Coinbase Exchange API (public, no auth needed)
# Note: This API uses Unix timestamps and granularity in seconds
# API limit: Maximum 300 data points per request
today = datetime.now().date()
start_time = datetime.combine(today, datetime.min.time())
end_time = datetime.now()

url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
granularity = 60  # 60 seconds = 1 minute (minimum interval)
max_points_per_request = 300  # API limit
chunk_duration = max_points_per_request * granularity  # 300 minutes = 5 hours

# Split the day into chunks to stay within API limits
all_data = []
current_start = start_time

print(f"Fetching BTC price data from {start_time} to {end_time}")
print(f"Using 1-minute intervals (minimum possible)")

while current_start < end_time:
    # Calculate chunk end time (current_start + 5 hours, or end_time if sooner)
    chunk_end = min(
        current_start + pd.Timedelta(seconds=chunk_duration),
        end_time
    )
    
    params = {
        "start": int(current_start.timestamp()),
        "end": int(chunk_end.timestamp()),
        "granularity": granularity
    }
    
    print(f"  Fetching chunk: {current_start.strftime('%H:%M:%S')} to {chunk_end.strftime('%H:%M:%S')}")
    
    resp = requests.get(url, params=params)
    
    # Check response
    if resp.status_code != 200:
        print(f"  Error: Status code {resp.status_code}")
        print(f"  Response: {resp.text}")
        # Continue with next chunk instead of exiting
        current_start = chunk_end
        continue
    
    # Parse response - Coinbase Exchange API returns array of arrays
    try:
        chunk_data = resp.json()
        if chunk_data:
            all_data.extend(chunk_data)
            print(f"  Retrieved {len(chunk_data)} data points")
    except json.JSONDecodeError as e:
        print(f"  JSON decode error: {e}")
        print(f"  Response text (first 500 chars): {resp.text[:500]}")
    
    # Move to next chunk
    current_start = chunk_end

if not all_data:
    print("No data retrieved from API")
    exit(1)

data = all_data

# Normalize into DataFrame
# Coinbase Exchange API returns: [timestamp, low, high, open, close, volume]
df = pd.DataFrame(data, columns=["start", "low", "high", "open", "close", "volume"])
df["start"] = pd.to_datetime(df["start"], unit="s")
df.sort_values("start", inplace=True)

print(f"\nTotal retrieved: {len(df)} data points")
print(f"Date range: {df['start'].min()} to {df['start'].max()}")
print(f"Price range: ${df['close'].min():,.2f} - ${df['close'].max():,.2f}")

# Simple plot
plt.figure(figsize=(10, 5))
plt.plot(df["start"], df["close"], label="Close")
plt.title("BTC-USD Close Price")
plt.xlabel("Time")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()
