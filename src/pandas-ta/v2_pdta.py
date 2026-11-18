import pandas as pd 
import pandas_ta as ta

import requests
from datetime import datetime, timedelta, timezone


import plotly.graph_objects as go
from plotly.subplots import make_subplots

def fetch_coinbase_ohlcv(
    product_id: str,
    granularity: int,
    start: datetime,
    end: datetime,) -> pd.DataFrame:
    """
    Fetch OHLCV data from Coinbase Exchange.

    Parameters
    ----------
    product_id : str
        e.g. 'BTC-USD'
    granularity : int
        Candle size in seconds (60, 300, 900, 3600, 21600, 86400)
    start : datetime (UTC)
    end : datetime (UTC)

    Returns
    -------
    pd.DataFrame
        Indexed by UTC datetime with columns:
        Open, High, Low, Close, Volume
    """

    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware (UTC)")

    url = f"https://api.exchange.coinbase.com/products/{product_id}/candles"

    params = {
        "granularity": granularity,
        "start": start.isoformat(),
        "end": end.isoformat(),
    }

    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()

    data = resp.json()
    if not data:
        raise ValueError("No candle data returned")

    df = pd.DataFrame(
        data,
        columns=["Time", "Low", "High", "Open", "Close", "Volume"]
    )

    df["Time"] = pd.to_datetime(df["Time"], unit="s", utc=True)
    df.set_index("Time", inplace=True)
    df.sort_index(inplace=True)

    return df



import numpy as np
from scipy.signal import argrelextrema
 
def detect_pivots(df: pd.DataFrame, order: int = 5):

    """

    df columns: ['open','high','low','close'] (lowercase)

    order: how many candles left/right to confirm pivot

    returns: pivot_high_idx, pivot_low_idx

    """

    highs = df['High'].values

    lows  = df['Low'].values
 
    pivot_high_idx = argrelextrema(highs, np.greater_equal, order=order)[0]

    pivot_low_idx  = argrelextrema(lows,  np.less_equal,    order=order)[0]

    return pivot_high_idx, pivot_low_idx
 
def cluster_levels(prices: np.ndarray, tolerance: float):

    """

    Simple 1D clustering: sort prices and group those within 'tolerance'.

    tolerance should be in PRICE units (not %).

    returns list of clusters (each cluster is list of prices)

    """

    if len(prices) == 0:

        return []
 
    prices = np.sort(prices)

    clusters = [[prices[0]]]

    for p in prices[1:]:

        if abs(p - np.mean(clusters[-1])) <= tolerance:

            clusters[-1].append(p)

        else:

            clusters.append([p])

    return clusters
 
def build_sr_levels(df: pd.DataFrame, pivot_order: int = 8, atr_mult: float = 0.15, atr_period: int = 14):

    """

    returns DataFrame of levels: price, touches, type (mixed), band_low, band_high, rank

    """

    # ATR for dynamic tolerance

    tr = pd.concat([

        (df['High'] - df['Low']),

        (df['High'] - df['Close'].shift(1)).abs(),

        (df['Low']  - df['Close'].shift(1)).abs()

    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_period).mean()

    tol = float(np.nanmedian(atr) * atr_mult)  # tolerance band size
 
    hi_idx, lo_idx = detect_pivots(df, order=pivot_order)

    # Convert integer positions to actual DataFrame index positions
    pivot_high_prices = df.iloc[hi_idx]['High'].values if len(hi_idx) > 0 else np.array([])
    pivot_low_prices = df.iloc[lo_idx]['Low'].values if len(lo_idx) > 0 else np.array([])
    
    pivot_prices = np.concatenate([pivot_high_prices, pivot_low_prices])
 
    clusters = cluster_levels(pivot_prices, tolerance=tol)
 
    all_pivots = np.concatenate([pivot_high_prices, pivot_low_prices])
    
    # Get all pivot indices and prices together for matching
    all_pivot_indices = np.concatenate([hi_idx, lo_idx])
    all_pivot_prices = all_pivots
    
    # Get ranked pivots for composite ranking
    ranked_pivots = rank_pivots_by_price_change(df, pivot_order=pivot_order)
    
    # Create a mapping from pivot index to pivot rank for quick lookup
    pivot_idx_to_rank = {}
    if len(ranked_pivots) > 0:
        for _, pivot_row in ranked_pivots.iterrows():
            pivot_idx = pivot_row['index']
            pivot_rank = pivot_row['rank']
            pivot_idx_to_rank[pivot_idx] = pivot_rank

    rows = []

    for c in clusters:
        level_price = float(np.mean(c))
        band_low  = level_price - tol
        band_high = level_price + tol

        # Find which pivots touch this level (by price)
        touching_mask = (all_pivot_prices >= band_low) & (all_pivot_prices <= band_high)
        touching_pivot_indices = all_pivot_indices[touching_mask]
        touches = len(touching_pivot_indices)
        
        # Get ranks of touching pivots using their indices
        touching_pivot_ranks = []
        for pivot_idx in touching_pivot_indices:
            if pivot_idx in pivot_idx_to_rank:
                touching_pivot_ranks.append(pivot_idx_to_rank[pivot_idx])
        
        # Calculate composite score that prioritizes:
        # 1. High rank pivots (low rank number) + many touches = best
        # 2. Penalizes: high rank pivots but few touches
        # 3. Penalizes: many touches but all low rank pivots (high rank number)
        if touching_pivot_ranks:
            # Quality score: sum of (1/rank) - higher for better-ranked pivots
            quality_score = sum(1.0 / rank for rank in touching_pivot_ranks)
            
            # Average rank (lower is better)
            avg_pivot_rank = np.mean(touching_pivot_ranks)
            
            # Composite score formula:
            # - Use touches^1.5 to reward more touches (but with diminishing returns)
            # - Multiply by quality_score to reward high-quality pivots
            # - Divide by (1 + avg_rank/10) to penalize levels with many low-ranked pivots
            # This ensures:
            # - Many high-rank touches = very high score
            # - Few high-rank touches = moderate score (penalized by low touches^1.5)
            # - Many low-rank touches = lower score (penalized by avg_rank divisor)
            composite_score = quality_score * (touches ** 1.5) / (1 + avg_pivot_rank / 10.0)
        else:
            composite_score = 0.0
            avg_pivot_rank = np.nan

        rows.append({
            "price": level_price,
            "touches": int(touches),
            "band_low": band_low,
            "band_high": band_high,
            "composite_score": composite_score,
            "avg_pivot_rank": avg_pivot_rank
        })
 
    levels = pd.DataFrame(rows)
    
    # Sort by composite score (descending), then by touches, then by price
    levels = levels.sort_values(["composite_score", "touches", "price"], ascending=[False, False, True]).reset_index(drop=True)
    
    # Add rank column based on composite score (rank 1 = best composite score)
    levels['rank'] = levels['composite_score'].rank(ascending=False, method='min').astype(int)

    return levels, tol


def rank_pivots_by_price_change(df: pd.DataFrame, pivot_order: int = 5):
    """
    Rank pivots by their price difference from the pivot period values.
    - High pivots are compared to Low prices in the period around them
    - Low pivots are compared to High prices in the period around them
    
    The pivot period includes pivot_order candles on each side of the pivot.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with OHLCV data, indexed by datetime
    pivot_order : int
        Order parameter for pivot detection (how many candles left/right to confirm pivot)
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - timestamp: pivot timestamp
        - price: pivot price
        - type: 'high' or 'low'
        - period_min_price: minimum price in the pivot period
        - period_max_price: maximum price in the pivot period
        - period_avg_price: average price in the pivot period
        - max_price_diff: maximum price difference from period values
        - avg_price_diff: average price difference from period values
        - price_diff_pct: percentage price difference (max_diff / pivot_price * 100)
        - rank: rank by max_price_diff (1 = largest difference)
    """
    # Detect pivots
    hi_idx, lo_idx = detect_pivots(df, order=pivot_order)
    
    # Get pivot data with timestamps
    pivot_data = []
    
    # High pivots
    if len(hi_idx) > 0:
        for idx in hi_idx:
            pivot_data.append({
                'timestamp': df.index[idx],
                'price': df.iloc[idx]['High'],
                'type': 'high',
                'index': idx
            })
    
    # Low pivots
    if len(lo_idx) > 0:
        for idx in lo_idx:
            pivot_data.append({
                'timestamp': df.index[idx],
                'price': df.iloc[idx]['Low'],
                'type': 'low',
                'index': idx
            })
    
    if len(pivot_data) == 0:
        return pd.DataFrame()
    
    # Convert to DataFrame and sort by timestamp
    pivots_df = pd.DataFrame(pivot_data).sort_values('timestamp').reset_index(drop=True)
    
    # For each pivot, calculate difference from pivot period values
    period_min_prices = []
    period_max_prices = []
    period_avg_prices = []
    max_price_diffs = []
    avg_price_diffs = []
    price_diff_pcts = []
    
    for i, row in pivots_df.iterrows():
        pivot_idx = row['index']
        pivot_price = row['price']
        pivot_type = row['type']
        
        # Get the period range (pivot_order candles on each side)
        start_idx = max(0, pivot_idx - pivot_order)
        end_idx = min(len(df), pivot_idx + pivot_order + 1)
        period_df = df.iloc[start_idx:end_idx]
        
        if pivot_type == 'high':
            # For high pivots, compare to Low prices in the period
            period_prices = period_df['Low'].values
            # Calculate how much higher the pivot is than period lows
            price_diffs = pivot_price - period_prices
        else:  # low pivot
            # For low pivots, compare to High prices in the period
            period_prices = period_df['High'].values
            # Calculate how much lower the pivot is than period highs
            price_diffs = period_prices - pivot_price
        
        # Calculate statistics
        period_min_prices.append(float(np.min(period_prices)))
        period_max_prices.append(float(np.max(period_prices)))
        period_avg_prices.append(float(np.mean(period_prices)))
        
        max_price_diff = float(np.max(price_diffs))
        avg_price_diff = float(np.mean(price_diffs))
        price_diff_pct = (max_price_diff / pivot_price) * 100
        
        max_price_diffs.append(max_price_diff)
        avg_price_diffs.append(avg_price_diff)
        price_diff_pcts.append(price_diff_pct)
    
    # Add columns to DataFrame
    pivots_df['period_min_price'] = period_min_prices
    pivots_df['period_max_price'] = period_max_prices
    pivots_df['period_avg_price'] = period_avg_prices
    pivots_df['max_price_diff'] = max_price_diffs
    pivots_df['avg_price_diff'] = avg_price_diffs
    pivots_df['price_diff_pct'] = price_diff_pcts
    
    # Rank by max price difference (1 = largest difference)
    pivots_df['rank'] = pivots_df['max_price_diff'].rank(ascending=False, method='min').astype(int)
    
    # Sort by rank
    pivots_df = pivots_df.sort_values('rank').reset_index(drop=True)
    
    return pivots_df

 
# def build_sr_levels(
#     df: pd.DataFrame,
#     pivot_order: int = 5,
#     atr_mult: float = 0.1,
#     atr_period: int = 14,
#     break_atr_mult: float = 0.75):

#     """
#     Returns:
#       levels_df, tolerance

#     levels_df columns:
#       price, touches, breaks, strength, band_low, band_high
#     """

#     # ---- ATR (volatility) ----
#     tr = pd.concat([
#         (df['High'] - df['Low']),
#         (df['High'] - df['Close'].shift(1)).abs(),
#         (df['Low']  - df['Close'].shift(1)).abs()
#     ], axis=1).max(axis=1)

#     atr = tr.rolling(atr_period).mean()
#     atr_med = float(np.nanmedian(atr))
#     tol = atr_med * atr_mult

#     # ---- Detect pivots ----
#     hi_idx, lo_idx = detect_pivots(df, order=pivot_order)

#     pivot_high_prices = df.iloc[hi_idx]['High'].values if len(hi_idx) else np.array([])
#     pivot_low_prices  = df.iloc[lo_idx]['Low'].values  if len(lo_idx) else np.array([])

#     pivot_prices = np.concatenate([pivot_high_prices, pivot_low_prices])

#     clusters = cluster_levels(pivot_prices, tolerance=tol)

#     # Pivot candle ranges
#     pivot_idx = np.unique(np.concatenate([hi_idx, lo_idx]))
#     pivot_ranges = df.iloc[pivot_idx][['Low', 'High']]

#     rows = []

#     for c in clusters:
#         level_price = float(np.mean(c))
#         band_low  = level_price - tol
#         band_high = level_price + tol

#         # ---- TOUCHES (pivot candle overlaps band) ----
#         touches = (
#             (pivot_ranges['High'] >= band_low) &
#             (pivot_ranges['Low']  <= band_high)
#         ).sum()

#         # ---- CLEAN BREAK DETECTION ----
#         breaks = 0

#         for i in range(len(df)):
#             close = df['Close'].iloc[i]

#             # Break UP
#             if close > band_high:
#                 future_high = df['High'].iloc[i:].max()
#                 if future_high >= band_high + break_atr_mult * atr_med:
#                     breaks += 1
#                     break

#             # Break DOWN
#             if close < band_low:
#                 future_low = df['Low'].iloc[i:].min()
#                 if future_low <= band_low - break_atr_mult * atr_med:
#                     breaks += 1
#                     break

#         strength = max(int(touches - breaks), 0)

#         rows.append({
#             "price": level_price,
#             "touches": int(touches),
#             "breaks": int(breaks),
#             "strength": strength,
#             "band_low": band_low,
#             "band_high": band_high
#         })

#     levels = (
#         pd.DataFrame(rows)
#         .sort_values(["strength", "touches", "price"], ascending=[False, False, True])
#         .reset_index(drop=True)
#     )

#     return levels, tol



#fetch coinbase data 

end = datetime.now(timezone.utc) - timedelta(days=6)
start = end - timedelta(days=16)

df = fetch_coinbase_ohlcv(
    product_id="SOL-USD",
    granularity=21600,  # 1H
    start=start,
    end=end,
)


#calculate technical indicators using pandas-ta 

df["EMA_9"]  = ta.ema(df["Close"], length=9)
df["EMA_21"] = ta.ema(df["Close"], length=21)
df["RSI_14"] = ta.rsi(df["Close"], length=14)

df["VWAP"] = ta.vwap(
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    volume=df["Volume"]
)




# # Find local minima (possible bottoms/support) and maxima (possible tops/resistance)
# second_deriv_values = df["Close"].diff().diff().values
# second_deriv_series = df["Close"].diff().diff()

# # Calculate first derivative to find where it changes sign
# first_deriv = df["Close"].diff()

# # Find local extrema using second derivative test
# # Local maxima: first derivative changes from + to -, and second derivative < 0
# # Local minima: first derivative changes from - to +, and second derivative > 0

# # Find sign changes in first derivative
# first_deriv_sign = first_deriv > 0  # True if positive, False if negative
# first_deriv_sign_change = first_deriv_sign.diff()  # True where sign changes

# # Local maxima: first derivative goes from + to - (sign change from True to False)
# # and second derivative is negative
# maxima_mask = (first_deriv_sign_change == False) & (second_deriv_series < 0)

# # Local minima: first derivative goes from - to + (sign change from False to True)  
# # and second derivative is positive
# minima_mask = (first_deriv_sign_change == True) & (second_deriv_series > 0)

# # Get all local maxima and minima
# local_maxima = df.loc[maxima_mask, "Close"]
# local_minima = df.loc[minima_mask, "Close"]

# # Find global maximum and minimum from local extrema
# if len(local_maxima) > 0:
#     global_max_idx = local_maxima.idxmax()
#     global_max_value = local_maxima.max()
#     print(f"Global Maximum: {global_max_value:.2f} at {global_max_idx}")
    
#     # Top 2 highest local maxima
#     top_2_maxima = local_maxima.nlargest(2)
#     print(f"\nTop 2 Local Maxima:")
#     print(top_2_maxima)

# if len(local_minima) > 0:
#     global_min_idx = local_minima.idxmin()
#     global_min_value = local_minima.min()
#     print(f"\nGlobal Minimum: {global_min_value:.2f} at {global_min_idx}")
    
#     # Top 2 lowest local minima
#     top_2_minima = local_minima.nsmallest(2)
#     print(f"\nTop 2 Local Minima:")
#     print(top_2_minima)





# Build support/resistance levels
levels, tol = build_sr_levels(df)
print(levels)
print(tol)

# Get all pivot points for visualization
hi_idx, lo_idx = detect_pivots(df, order=5)
pivot_high_times = df.index[hi_idx] if len(hi_idx) > 0 else pd.DatetimeIndex([])
pivot_high_prices = df.iloc[hi_idx]['High'].values if len(hi_idx) > 0 else np.array([])
pivot_low_times = df.index[lo_idx] if len(lo_idx) > 0 else pd.DatetimeIndex([])
pivot_low_prices = df.iloc[lo_idx]['Low'].values if len(lo_idx) > 0 else np.array([])

# Rank pivots by price difference from pivot period values
ranked_pivots = rank_pivots_by_price_change(df, pivot_order=5)
print("\n" + "="*80)
print("PIVOTS RANKED BY PRICE DIFFERENCE FROM PIVOT PERIOD VALUES")
print("="*80)
if len(ranked_pivots) > 0:
    print(f"\nTotal pivots: {len(ranked_pivots)}")
    print("\nTop 10 Pivots by Price Difference from Period:")
    print("-" * 100)
    for idx, row in ranked_pivots.head(10).iterrows():
        print(f"Rank {row['rank']:3d} | {row['type'].upper():4s} | "
              f"Pivot Price: ${row['price']:10.2f} | "
              f"Period Range: ${row['period_min_price']:8.2f} - ${row['period_max_price']:8.2f} | "
              f"Max Diff: ${row['max_price_diff']:10.2f} ({row['price_diff_pct']:6.2f}%) | "
              f"Avg Diff: ${row['avg_price_diff']:10.2f} | "
              f"Time: {row['timestamp']}")
    print("\nFull ranked pivots DataFrame:")
    print(ranked_pivots[['rank', 'timestamp', 'type', 'price', 'period_min_price', 'period_max_price',
                         'max_price_diff', 'avg_price_diff', 'price_diff_pct']].to_string())
else:
    print("No pivots found.")
print("="*80 + "\n")

#plot the data using plotly


import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    row_heights=[0.7, 0.3],
    specs=[[{"secondary_y": False}], [{"secondary_y": False}]],
)

# --- Candlesticks ---
fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="BTC Price",
    ),
    row=1,
    col=1,
)

# --- Indicators ---
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA_9"],
        name="EMA 9",
        line=dict(width=1),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA_21"],
        name="EMA 21",
        line=dict(width=1),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["VWAP"],
        name="VWAP",
        line=dict(width=1),
    ),
    row=1,
    col=1,
)

# --- Pivot Points ---
# High pivots (resistance) with cross markers
if len(pivot_high_times) > 0:
    fig.add_trace(
        go.Scatter(
            x=pivot_high_times,
            y=pivot_high_prices,
            mode="markers",
            name="Pivot Highs",
            marker=dict(
                symbol="x",
                size=10,
                color="red",
                line=dict(width=2, color="darkred"),
            ),
        ),
        row=1,
        col=1,
    )

# Low pivots (support) with dot markers
if len(pivot_low_times) > 0:
    fig.add_trace(
        go.Scatter(
            x=pivot_low_times,
            y=pivot_low_prices,
            mode="markers",
            name="Pivot Lows",
            marker=dict(
                symbol="circle",
                size=8,
                color="green",
                line=dict(width=2, color="darkgreen"),
            ),
        ),
        row=1,
        col=1,
    )

# --- Top 8 Ranked Pivots (by price change) ---
if len(ranked_pivots) > 0:
    top_8_pivots = ranked_pivots.head(8)
    
    # Separate high and low pivots for different styling
    top_highs = top_8_pivots[top_8_pivots['type'] == 'high']
    top_lows = top_8_pivots[top_8_pivots['type'] == 'low']
    
    # Top ranked high pivots with star markers
    if len(top_highs) > 0:
        fig.add_trace(
            go.Scatter(
                x=top_highs['timestamp'],
                y=top_highs['price'],
                mode="markers+text",
                name="Top Ranked Highs",
                text=[f"#{int(r)}" for r in top_highs['rank']],
                textposition="top center",
                textfont=dict(size=10, color="gold", family="Arial Black"),
                marker=dict(
                    symbol="star",
                    size=16,
                    color="gold",
                    line=dict(width=3, color="orange"),
                ),
            ),
            row=1,
            col=1,
        )
    
    # Top ranked low pivots with diamond markers
    if len(top_lows) > 0:
        fig.add_trace(
            go.Scatter(
                x=top_lows['timestamp'],
                y=top_lows['price'],
                mode="markers+text",
                name="Top Ranked Lows",
                text=[f"#{int(r)}" for r in top_lows['rank']],
                textposition="bottom center",
                textfont=dict(size=10, color="purple", family="Arial Black"),
                marker=dict(
                    symbol="diamond",
                    size=16,
                    color="purple",
                    line=dict(width=3, color="darkviolet"),
                ),
            ),
            row=1,
            col=1,
        )

# --- Support/Resistance Level Bands ---
for idx, row in levels.iterrows():
    if row['rank'] >7:  # only show levels with rank less than 6
        continue
    fig.add_hrect(
        y0=row['band_low'],
        y1=row['band_high'],
        fillcolor="rgba(255, 0, 0, 0.2)",
        layer="below",
        line_width=0,
        annotation_text=f"Level {idx+1}: ${row['price']:.2f} ({row['touches']} touches)",
        annotation_position="top left",
        row=1,
        col=1,
    )
    # Add center line for the level price
    fig.add_hline(
        y=row['price'],
        line_dash="dot",
        line_color="red",
        opacity=0.5,
        annotation_text=f"${row['price']:.2f}",
        row=1,
        col=1,
    )

# # --- Top 2 Maxima (Resistance) ---
# if len(local_maxima) > 0:
#     top_2_maxima = local_maxima.nlargest(2)
#     fig.add_trace(
#         go.Scatter(
#             x=top_2_maxima.index,
#             y=top_2_maxima.values,
#             mode="markers",
#             name="Top 2 Maxima",
#             marker=dict(
#                 symbol="triangle-down",
#                 size=12,
#                 color="red",
#                 line=dict(width=2, color="darkred"),
#             ),
#         ),
#         row=1,
#         col=1,
#     )

# # --- Top 2 Minima (Support) ---
# if len(local_minima) > 0:
#     top_2_minima = local_minima.nsmallest(2)
#     fig.add_trace(
#         go.Scatter(
#             x=top_2_minima.index,
#             y=top_2_minima.values,
#             mode="markers",
#             name="Top 2 Minima",
#             marker=dict(
#                 symbol="triangle-up",
#                 size=12,
#                 color="green",
#                 line=dict(width=2, color="darkgreen"),
#             ),
#         ),
#         row=1,
#         col=1,
#     )

# --- RSI ---
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["RSI_14"],
        name="RSI 14",
        line=dict(width=1),
    ),
    row=2,
    col=1,
)

fig.add_hline(y=80, line_dash="dash", row=2, col=1)
fig.add_hline(y=50, line_dash="dot", row=2, col=1)
fig.add_hline(y=20, line_dash="dash", row=2, col=1)

# --- Layout ---
fig.update_layout(
    title="BTC-USD | 1H | Interactive",
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
    template="seaborn",
)

fig.update_yaxes(title_text="Price", row=1, col=1)
fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100])

fig.show()
