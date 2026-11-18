import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os


def plot_ohlcv(df, title, timeframe):
    """
    Create a candlestick chart with volume for OHLCV data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        OHLCV DataFrame with datetime index
    title : str
        Title for the chart
    timeframe : str
        Timeframe label (e.g., "1m", "1h", "4h")
    """
    # Create subplots with secondary y-axis for volume
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f'{title} - Price', 'Volume')
    )
    
    # Add candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    # Add volume bars
    colors = ['red' if df['close'].iloc[i] < df['open'].iloc[i] else 'green' 
              for i in range(len(df))]
    
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df['volume'],
            name='Volume',
            marker_color=colors,
            showlegend=False
        ),
        row=2, col=1
    )
    
    # Update layout
    fig.update_layout(
        title=f'{title} - {timeframe} Data',
        xaxis_title='Time',
        yaxis_title='Price (USDT)',
        yaxis2_title='Volume',
        height=800,
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        hovermode='x unified'
    )
    
    # Update x-axis labels
    fig.update_xaxes(title_text="Time", row=2, col=1)
    fig.update_yaxes(title_text="Price (USDT)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    
    return fig


def main():
    """Load and plot all three timeframes."""
    
    files = {
        '1-minute': 'BTCUSDT-1m-combined.parquet',
        '1-hour': 'BTCUSDT-1h-combined.parquet',
        '4-hour': 'BTCUSDT-4h-combined.parquet'
    }
    
    figures = {}
    
    print("Loading data files...")
    print("=" * 60)
    
    for timeframe, filename in files.items():
        if not os.path.exists(filename):
            print(f"⚠️  Warning: {filename} not found, skipping {timeframe} data")
            continue
        
        print(f"\nLoading {timeframe} data from {filename}...")
        df = pd.read_parquet(filename)
        
        print(f"  ✓ Loaded {len(df):,} rows")
        print(f"  Date range: {df.index.min()} to {df.index.max()}")
        
        # For visualization, we might want to sample if there's too much data
        # For 1-minute data, show a reasonable sample (e.g., last 7 days or first 10k rows)
        if timeframe == '1-minute' and len(df) > 10000:
            print(f"  ⚠️  Large dataset ({len(df):,} rows). Sampling for visualization...")
            # Show last 7 days or first 10k rows, whichever is smaller
            sample_size = min(10000, len(df))
            df_plot = df.tail(sample_size).copy()
            print(f"  Showing last {len(df_plot):,} rows for visualization")
        else:
            df_plot = df.copy()
        
        # Create plot
        print(f"  Creating plot for {timeframe} data...")
        fig = plot_ohlcv(df_plot, f'BTC/USDT', timeframe)
        figures[timeframe] = fig
    
    print("\n" + "=" * 60)
    print("Displaying plots in separate browser windows...")
    print("=" * 60)
    
    # Show each figure in a separate browser window
    for timeframe, fig in figures.items():
        print(f"\nOpening {timeframe} chart...")
        fig.show(renderer='browser')
        print(f"  ✓ {timeframe} chart opened")
    
    print("\n" + "=" * 60)
    print("All charts displayed! Check your browser windows.")
    print("=" * 60)


if __name__ == "__main__":
    main()

