# Swing Trade Signal Prototype

A small Python prototype that pulls historical prices from Yahoo Finance, computes technical indicators, and outputs swing-trade signal candidates using a rule-based label and a RandomForest classifier.

## Features
- Downloads daily OHLCV data with `yfinance`
- Computes RSI, EMA(9/21), ATR, and ATR-based support/resistance
- Labels trends (bullish / bearish / neutral) from indicator rules
- Trains a simple RandomForest and scores the latest day

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install yfinance pandas numpy ta scikit-learn
```

## Usage
```powershell
python base.py
```

## Notes
- This model classifies your rule labels; it is not a forward-return forecast.
- Use for research and learning only, not financial advice.

## License
MIT
