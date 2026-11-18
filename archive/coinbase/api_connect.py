import requests
from datetime import datetime, timedelta
import json

def get_btc_latest_price():
    """
    Get the latest BTC price from Coinbase public API
    """
    url = "https://api.coinbase.com/v2/exchange-rates?currency=BTC"
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        
        # Extract BTC to USD rate
        btc_price = data['data']['rates']['USD']
        return float(btc_price)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching latest price: {e}")
        return None

def get_btc_price_today_with_intervals():
    """
    Get BTC price data for today with minimum interval (1 minute)
    Using Coinbase Advanced Trade API public endpoint
    """
    # Get today's date range (Unix timestamps)
    today = datetime.now().date()
    start_time = datetime.combine(today, datetime.min.time())
    end_time = datetime.now()
    
    # Convert to Unix timestamps (required by Coinbase API)
    start_timestamp = int(start_time.timestamp())
    end_timestamp = int(end_time.timestamp())
    
    # Coinbase Advanced Trade API endpoint for historical data
    # Using 60 seconds granularity (1 minute - minimum interval)
    url = "https://api.coinbase.com/api/v3/brokerage/products/BTC-USD/candles"
    
    params = {
        'start': start_timestamp,
        'end': end_timestamp,
        'granularity': 'ONE_MINUTE'  # Minimum interval: 1 minute
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        if 'candles' in data:
            return data['candles']
        elif 'results' in data:
            return data['results']
        else:
            # Try alternative format or fallback
            print(f"Trying alternative API format...")
            return get_btc_price_alternative_historical(start_timestamp, end_timestamp)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching historical data: {e}")
        # Fallback to alternative endpoint
        return get_btc_price_alternative_historical(start_timestamp, end_timestamp)

def get_btc_price_alternative_historical(start_timestamp, end_timestamp):
    """
    Alternative method using Coinbase Pro/Exchange API (public, no auth needed)
    """
    # Coinbase Exchange API (public, no authentication required)
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    
    params = {
        'start': start_timestamp,
        'end': end_timestamp,
        'granularity': 60  # 60 seconds = 1 minute (minimum interval)
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Convert to standard format
        candles = []
        for candle in data:
            candles.append({
                'start': datetime.fromtimestamp(candle[0]).isoformat(),
                'low': candle[1],
                'high': candle[2],
                'open': candle[3],
                'close': candle[4],
                'volume': candle[5]
            })
        
        return candles
    except requests.exceptions.RequestException as e:
        print(f"Error with Exchange API: {e}")
        # Final fallback - just return current spot price
        return get_btc_spot_price_only()

def get_btc_spot_price_only():
    """
    Fallback: Get only current spot price
    """
    url = "https://api.coinbase.com/v2/prices/BTC-USD/spot"
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        price = float(data['data']['amount'])
        timestamp = datetime.now()
        
        return [{
            'start': timestamp.isoformat(),
            'low': price,
            'high': price,
            'open': price,
            'close': price,
            'volume': 0
        }]
    except requests.exceptions.RequestException as e:
        print(f"Error with spot price endpoint: {e}")
        return None

def main():
    print("=" * 50)
    print("BTC Price from Coinbase API")
    print("=" * 50)
    
    # Get latest price
    print("\n1. Latest BTC Price:")
    latest_price = get_btc_latest_price()
    if latest_price:
        print(f"   BTC/USD: ${latest_price:,.2f}")
    else:
        print("   Failed to fetch latest price")
    
    # Get today's price data with intervals
    print("\n2. Today's BTC Price Data (1-minute intervals):")
    today_data = get_btc_price_today_with_intervals()
    
    if today_data:
        print(f"   Total data points: {len(today_data)}")
        if len(today_data) > 0:
            # Show first and last data points
            first = today_data[0]
            last = today_data[-1]
            
            print(f"\n   First entry:")
            print(f"   - Time: {first.get('start', 'N/A')}")
            print(f"   - Open: ${float(first.get('open', 0)):,.2f}")
            print(f"   - Close: ${float(first.get('close', 0)):,.2f}")
            print(f"   - High: ${float(first.get('high', 0)):,.2f}")
            print(f"   - Low: ${float(first.get('low', 0)):,.2f}")
            
            print(f"\n   Last entry (most recent):")
            print(f"   - Time: {last.get('start', 'N/A')}")
            print(f"   - Open: ${float(last.get('open', 0)):,.2f}")
            print(f"   - Close: ${float(last.get('close', 0)):,.2f}")
            print(f"   - High: ${float(last.get('high', 0)):,.2f}")
            print(f"   - Low: ${float(last.get('low', 0)):,.2f}")
            
            # Save to JSON file
            with open('btc_price_today.json', 'w') as f:
                json.dump(today_data, f, indent=2)
            print(f"\n   Data saved to 'btc_price_today.json'")
    else:
        print("   Failed to fetch historical data")

if __name__ == "__main__":
    main()

