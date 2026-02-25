import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

class StockPredictor:
    tickers = ['NVDA', 'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'TSLA']

    def stockdata(ticker, start="2024-01-01", end=None):
        # Fetch data for a single ticker
        data = yf.download(ticker, start=start, end=end, progress=False)
        if data.empty:
            print(f"No data for {ticker}")
            return None

        # Debug: Print column names to diagnose structure
        print(f"Columns for {ticker}: {data.columns.tolist()}")

        # Handle MultiIndex or single-level columns
        if isinstance(data.columns, pd.MultiIndex):
            # For single ticker, use the first level if ticker is in columns
            data.columns = data.columns.get_level_values(0)
        elif data.columns.name is not None:
            data.columns.name = None

        # Normalize column names to a safe, known set
        rename_map = {}
        for col in data.columns:
            col_lower = str(col).strip().lower()
            if col_lower == "open":
                rename_map[col] = "Open"
            elif col_lower == "high":
                rename_map[col] = "High"
            elif col_lower == "low":
                rename_map[col] = "Low"
            elif col_lower == "close":
                rename_map[col] = "Close"
            elif col_lower in ("adj close", "adj_close", "adjclose"):
                rename_map[col] = "Adj Close"
            elif col_lower == "volume":
                rename_map[col] = "Volume"
        if rename_map:
            data = data.rename(columns=rename_map)

        # Ensure inputs are 1D Series
        try:
            close = data['Close'].squeeze()
            high = data['High'].squeeze()
            low = data['Low'].squeeze()
        except KeyError as e:
            print(f"KeyError: {e} not found in columns for {ticker}")
            return None

        # Calculate indicators
        data['RSI'] = RSIIndicator(close, window=14).rsi()
        data['EMA_9'] = EMAIndicator(close, window=9).ema_indicator()
        data['EMA_21'] = EMAIndicator(close, window=21).ema_indicator()
        data['ATR'] = AverageTrueRange(high, low, close, window=14).average_true_range()

        # ATR Trailing Stops
        multiplier = 2  # Risk Tolerance
        data['ATR_Sup'] = close - (data['ATR'].squeeze() * multiplier)  # Bullish Stop (support)
        data['ATR_Res'] = close + (data['ATR'].squeeze() * multiplier)  # Bearish Stop (resistance)

        # Define trends for swing trading
        data['Trend'] = 0  # Neutral
        data.loc[(data['RSI'] > 55) & (data['Close'] > data['EMA_9']) & 
                 (data['EMA_9'] > data['EMA_21']) & (data['Close'] > data['ATR_Sup']), 'Trend'] = 1  # Bullish
        data.loc[(data['RSI'] < 45) & (data['Close'] < data['EMA_9']) & 
                 (data['EMA_9'] < data['EMA_21']) & (data['Close'] < data['ATR_Res']), 'Trend'] = -1  # Bearish

        # Features for ML model
        features = ['RSI', 'EMA_9', 'EMA_21', 'ATR', 'Close']
        data = data.dropna()
        return data, features
    
    def train_model(data, features):
        X = data[features]
        y = data['Trend']

        # Guard against tiny/imbalanced classes
        class_counts = y.value_counts()
        if class_counts.min() < 2:
            return None, None

        # Ensure stratified split handles imbalanced classes
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            # Fallback if stratify fails
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        latest_data = X.iloc[-1:].values
        proba = model.predict_proba(latest_data)[0]
        classes = list(model.classes_)
        prediction = dict(zip(classes, proba))

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        return prediction, accuracy
    
    def stock_analysis():
        results = []
        for ticker in StockPredictor.tickers:
            result = StockPredictor.stockdata(ticker)
            if result is None:
                continue
            data, features = result

            prediction, accuracy = StockPredictor.train_model(data, features)
            if prediction is None:
                continue

            latest = data.iloc[-1]
            bullish_score = prediction.get(1, 0.0)
            bearish_score = prediction.get(-1, 0.0)

            if bullish_score > 0.6 or bearish_score > 0.6:
                trend = 'Bullish' if bullish_score > bearish_score else 'Bearish'
                results.append({
                    'Ticker': ticker,
                    'Trend': trend,
                    'Date': latest.name.date(),
                    'Close': latest['Close'],
                    'RSI': latest['RSI'],
                    'EMA_9': latest['EMA_9'],
                    'EMA_21': latest['EMA_21'],
                    'ATR': latest['ATR'],
                    'ATR_Sup': latest['ATR_Sup'],
                    'ATR_Res': latest['ATR_Res'],
                    'Bullish_Score': bullish_score,
                    'Bearish_Score': bearish_score,
                    'Model_Accuracy': accuracy
                })
        
        if results:
            rec_df = pd.DataFrame(results)
            rec_df = rec_df.sort_values(by='Model_Accuracy', ascending=False).reset_index(drop=True)
            latest_date = rec_df['Date'].max()
            print(f"\nSwing Trade Recommendations (as of {latest_date}):")
            print(rec_df[['Ticker', 'Trend', 'RSI', 'Close', 'Model_Accuracy']].to_string(index=False))
        else:
            print("No strong trade signals detected.")

if __name__ == "__main__":
    StockPredictor.stock_analysis()
