"""Module for visualizing OHLCV data as candlestick charts."""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from typing import List, Dict, Optional
from datetime import datetime


def plot_candlesticks(
    ohlcv_data: List[Dict],
    title: Optional[str] = None,
    show_volume: bool = True,
    figsize: tuple = (14, 8),
    save_path: Optional[str] = None) -> None:
    """
    Plot OHLCV data as candlestick chart.
    
    Args:
        ohlcv_data: List of OHLCV dictionaries with keys:
                    timestamp, open, high, low, close, volume
        title: Chart title (default: "Candlestick Chart")
        show_volume: Whether to display volume bars below the chart
        figsize: Figure size (width, height) in inches
        save_path: Optional path to save the chart (e.g., "chart.png")
    """
    if not ohlcv_data:
        raise ValueError("OHLCV data cannot be empty")
    
    # Extract data
    timestamps = [candle["timestamp"] for candle in ohlcv_data]
    opens = [candle["open"] for candle in ohlcv_data]
    highs = [candle["high"] for candle in ohlcv_data]
    lows = [candle["low"] for candle in ohlcv_data]
    closes = [candle["close"] for candle in ohlcv_data]
    volumes = [candle["volume"] for candle in ohlcv_data]
    
    # Determine number of subplots
    n_subplots = 2 if show_volume else 1
    height_ratios = [3, 1] if show_volume else [1]
    
    # Create figure and subplots
    fig, axes = plt.subplots(
        n_subplots, 1,
        figsize=figsize,
        height_ratios=height_ratios,
        sharex=True
    )
    
    if n_subplots == 1:
        axes = [axes]
    
    ax_price = axes[0]
    
    # Plot candlesticks
    for i, (ts, open_price, high, low, close) in enumerate(
        zip(timestamps, opens, highs, lows, closes)
    ):
        # Determine color: green for bullish (close > open), red for bearish
        color = 'green' if close >= open_price else 'red'
        
        # Draw the wick (high-low line)
        ax_price.plot(
            [i, i],
            [low, high],
            color='black',
            linewidth=0.8,
            alpha=0.7
        )
        
        # Draw the body (rectangle)
        body_height = abs(close - open_price)
        body_bottom = min(open_price, close)
        
        # Make body slightly wider than wick for better visibility
        width = 0.6
        
        rect = Rectangle(
            (i - width/2, body_bottom),
            width,
            body_height,
            facecolor=color,
            edgecolor='black',
            linewidth=0.5,
            alpha=0.8
        )
        ax_price.add_patch(rect)
    
    # Set price chart properties
    ax_price.set_ylabel('Price (USD)', fontsize=12, fontweight='bold')
    ax_price.grid(True, alpha=0.3, linestyle='--')
    ax_price.set_title(
        title or f"Candlestick Chart ({len(ohlcv_data)} candles)",
        fontsize=14,
        fontweight='bold',
        pad=20
    )
    
    # Format x-axis
    ax_price.set_xlim(-0.5, len(timestamps) - 0.5)
    
    # Set x-axis ticks (show fewer labels for readability)
    n_ticks = min(10, len(timestamps))
    tick_indices = [int(i * (len(timestamps) - 1) / (n_ticks - 1)) 
                    for i in range(n_ticks)] if n_ticks > 1 else [0]
    
    ax_price.set_xticks(tick_indices)
    ax_price.set_xticklabels(
        [timestamps[i].strftime('%Y-%m-%d\n%H:%M') for i in tick_indices],
        rotation=45,
        ha='right'
    )
    
    # Add price range annotation
    price_min = min(lows)
    price_max = max(highs)
    price_range = price_max - price_min
    ax_price.text(
        0.02, 0.98,
        f"High: ${price_max:,.2f}\nLow: ${price_min:,.2f}\nRange: ${price_range:,.2f}",
        transform=ax_price.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        fontsize=9
    )
    
    # Plot volume if requested
    if show_volume:
        ax_volume = axes[1]
        
        # Color volume bars based on price movement
        volume_colors = [
            'green' if closes[i] >= opens[i] else 'red'
            for i in range(len(volumes))
        ]
        
        ax_volume.bar(
            range(len(volumes)),
            volumes,
            color=volume_colors,
            alpha=0.6,
            width=0.8
        )
        
        ax_volume.set_ylabel('Volume', fontsize=12, fontweight='bold')
        ax_volume.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax_volume.set_xlabel('Time', fontsize=12, fontweight='bold')
        
        # Format volume x-axis
        ax_volume.set_xlim(-0.5, len(timestamps) - 0.5)
        ax_volume.set_xticks(tick_indices)
        ax_volume.set_xticklabels(
            [timestamps[i].strftime('%Y-%m-%d\n%H:%M') for i in tick_indices],
            rotation=45,
            ha='right'
        )
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Chart saved to {save_path}")
    
    plt.show()


def plot_candlesticks_interactive(
    ohlcv_data: List[Dict],
    title: Optional[str] = None,
    show_volume: bool = True) -> None:
    """
    Plot OHLCV data as interactive candlestick chart using plotly.
    
    Args:
        ohlcv_data: List of OHLCV dictionaries with keys:
                    timestamp, open, high, low, close, volume
        title: Chart title (default: "Candlestick Chart")
        show_volume: Whether to display volume bars below the chart
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "plotly is required for interactive charts. "
            "Install it with: pip install plotly"
        )
    
    if not ohlcv_data:
        raise ValueError("OHLCV data cannot be empty")
    
    # Extract data
    timestamps = [candle["timestamp"] for candle in ohlcv_data]
    opens = [candle["open"] for candle in ohlcv_data]
    highs = [candle["high"] for candle in ohlcv_data]
    lows = [candle["low"] for candle in ohlcv_data]
    closes = [candle["close"] for candle in ohlcv_data]
    volumes = [candle["volume"] for candle in ohlcv_data]
    
    # Create subplots
    if show_volume:
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.7, 0.3],
            subplot_titles=('Price', 'Volume')
        )
    else:
        fig = go.Figure()
    
    # Add candlestick chart
    candlestick = go.Candlestick(
        x=timestamps,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        name="Price",
        increasing_line_color='green',
        decreasing_line_color='red',
        increasing_fillcolor='green',
        decreasing_fillcolor='red'
    )
    
    if show_volume:
        fig.add_trace(candlestick, row=1, col=1)
        
        # Add volume bars
        volume_colors = [
            'green' if closes[i] >= opens[i] else 'red'
            for i in range(len(volumes))
        ]
        
        volume_bar = go.Bar(
            x=timestamps,
            y=volumes,
            name="Volume",
            marker_color=volume_colors,
            opacity=0.6
        )
        fig.add_trace(volume_bar, row=2, col=1)
    else:
        fig.add_trace(candlestick)
    
    # Update layout
    fig.update_layout(
        title=title or f"Candlestick Chart ({len(ohlcv_data)} candles)",
        xaxis_title="Time",
        yaxis_title="Price (USD)",
        template="plotly_white",
        height=800,
        hovermode='x unified',
        showlegend=False
    )
    
    if show_volume:
        fig.update_yaxes(title_text="Volume", row=2, col=1)
    
    fig.show()

