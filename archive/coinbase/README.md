# Archived: Coinbase API track

First attempt at getting market data: pulling candles from the Coinbase
public API. Shelved because Coinbase caps each request at 300 candles, which
made long histories slow and fragile. The project moved to Binance's bulk
historical files instead (see `baat.data`).

Kept here for reference only. It is not part of the `baat` package, isn't
tested, and its imports (`from src.api ...`) point at the old layout, so it
won't run as-is.
