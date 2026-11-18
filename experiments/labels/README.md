# Pattern labels

Labels from the visual review galleries (`scripts/pattern_gallery.py`).
Open a gallery, mark detections Good / Bad / Unsure, press
"Download labels", and save the JSON file here, e.g.
`BTCUSDT-15m-converging-labels.json`.

Each file maps a card id (`<timeframe>-<pattern>-<trigger time>`) to a label.
They'll be used to tune detector settings (what share of detections a
person agrees with, before and after a change).
