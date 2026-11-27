import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def get_stock_data(ticker: str, period: str = "2mo", interval: str = "1h") -> pd.DataFrame:
    """Fetch historical stock data from Yahoo Finance."""
    stock = yf.Ticker(ticker)
    return stock.history(period=period, interval=interval)


def create_sequences(data: np.ndarray, seq_length: int):
    """Convert time series array into supervised sliding-window sequences."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def create_lstm_model(input_shape: tuple) -> Sequential:
    """Build a 3-layer stacked LSTM architecture for price forecasting."""
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])
    return model


def predict_next_hours(model: Sequential, last_sequence: np.ndarray, scaler: MinMaxScaler, hours: int = 24) -> np.ndarray:
    """Iteratively forecast the next N hours using the trained LSTM model."""
    predictions = []
    current_seq = last_sequence.copy()
    seq_length = len(last_sequence)

    for _ in range(hours):
        next_pred = model.predict(current_seq.reshape(1, seq_length, 1), verbose=0)
        predictions.append(next_pred[0, 0])
        current_seq = np.append(current_seq[1:], next_pred)

    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1))


def main():
    print("TensorFlow version:", tf.__version__)
    ticker_symbol = input("Enter stock ticker symbol (e.g., AAPL, TSLA, GOOGL): ").upper().strip()

    print(f"\nFetching data for {ticker_symbol}...")
    stock_data = get_stock_data(ticker_symbol, period="2mo", interval="1h")

    # Data Preprocessing
    df = stock_data.copy()
    df.index = df.index.tz_localize(None)
    df = df.dropna()
    print(f"Rows after cleaning: {len(df)}")

    data = df[["Close"]].values
    print(f"Close price range: ${data.min():.2f} - ${data.max():.2f}")

    # Plot historical hourly prices
    plt.figure(figsize=(15, 5))
    plt.plot(df.index, df["Close"], linewidth=1)
    plt.title(f"{ticker_symbol} Stock Price - Last 2 Months (Hourly)", fontsize=14)
    plt.xlabel("Date")
    plt.ylabel("Close Price ($)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{ticker_symbol}_hourly_history.png", dpi=300)
    plt.show()

    # Scale and create 60-hour sequences
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    sequence_length = 60
    X, y = create_sequences(scaled_data, sequence_length)

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

    # Build & train LSTM model
    model = create_lstm_model((X_train.shape[1], X_train.shape[2]))
    model.summary()

    early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1,
    )

    # Evaluate model
    y_train_actual = scaler.inverse_transform(y_train)
    y_pred_train_actual = scaler.inverse_transform(model.predict(X_train))

    y_test_actual = scaler.inverse_transform(y_test)
    y_pred_test_actual = scaler.inverse_transform(model.predict(X_test))

    train_rmse = np.sqrt(mean_squared_error(y_train_actual, y_pred_train_actual))
    train_mae = mean_absolute_error(y_train_actual, y_pred_train_actual)
    train_r2 = r2_score(y_train_actual, y_pred_train_actual)

    test_rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_test_actual))
    test_mae = mean_absolute_error(y_test_actual, y_pred_test_actual)
    test_r2 = r2_score(y_test_actual, y_pred_test_actual)

    print(f"\nTraining Metrics -> RMSE: ${train_rmse:.2f} | MAE: ${train_mae:.2f} | R²: {train_r2:.4f}")
    print(f"Test Metrics     -> RMSE: ${test_rmse:.2f} | MAE: ${test_mae:.2f} | R²: {test_r2:.4f}")

    # Plot 4-panel diagnostics
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0, 0].plot(history.history["loss"], label="Training Loss")
    axes[0, 0].plot(history.history["val_loss"], label="Validation Loss")
    axes[0, 0].set_title("Model Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(y_train_actual, label="Actual", alpha=0.7)
    axes[0, 1].plot(y_pred_train_actual, label="Predicted", alpha=0.7)
    axes[0, 1].set_title(f"Training Set Predictions (R²={train_r2:.3f})")
    axes[0, 1].set_xlabel("Time Steps")
    axes[0, 1].set_ylabel("Price ($)")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(y_test_actual, label="Actual", alpha=0.7)
    axes[1, 0].plot(y_pred_test_actual, label="Predicted", alpha=0.7)
    axes[1, 0].set_title(f"Test Set Predictions (R²={test_r2:.3f})")
    axes[1, 0].set_xlabel("Time Steps")
    axes[1, 0].set_ylabel("Price ($)")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].scatter(y_test_actual, y_pred_test_actual, alpha=0.5)
    axes[1, 1].plot(
        [y_test_actual.min(), y_test_actual.max()],
        [y_test_actual.min(), y_test_actual.max()],
        "r--",
        lw=2,
    )
    axes[1, 1].set_title("Actual vs Predicted")
    axes[1, 1].set_xlabel("Actual Price ($)")
    axes[1, 1].set_ylabel("Predicted Price ($)")
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(f"{ticker_symbol}_model_performance.png", dpi=300)
    plt.show()

    # 24-hour forward forecast
    last_sequence = scaled_data[-sequence_length:]
    future_predictions = predict_next_hours(model, last_sequence, scaler, hours=24)

    print(f"\nNext 24 Hour Predictions for {ticker_symbol}:")
    print(f"Current Price:             ${data[-1][0]:.2f}")
    print(f"Predicted Price (1 hour):  ${future_predictions[0][0]:.2f}")
    print(f"Predicted Price (6 hours): ${future_predictions[5][0]:.2f}")
    print(f"Predicted Price (12 hours):${future_predictions[11][0]:.2f}")
    print(f"Predicted Price (24 hours):${future_predictions[23][0]:.2f}")

    plt.figure(figsize=(15, 6))
    recent_data = data[-100:]
    plt.plot(range(len(recent_data)), recent_data, label="Historical", linewidth=2)
    future_range = range(len(recent_data), len(recent_data) + len(future_predictions))
    plt.plot(future_range, future_predictions, label="Predicted (Next 24h)", linewidth=2, linestyle="--", color="red")
    plt.title(f"{ticker_symbol} Stock Price Prediction - Next 24 Hours")
    plt.xlabel("Time Steps")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{ticker_symbol}_24h_forecast.png", dpi=300)
    plt.show()

    price_change = future_predictions[-1][0] - data[-1][0]
    price_change_pct = (price_change / data[-1][0]) * 100
    print(f"\nPredicted Change (24h): ${price_change:.2f} ({price_change_pct:.2f}%) {'UP ↑' if price_change > 0 else 'DOWN ↓'}")

    # Save artifacts
    model.save(f"{ticker_symbol}_lstm_model.h5")
    with open(f"{ticker_symbol}_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f"Saved {ticker_symbol}_lstm_model.h5 and {ticker_symbol}_scaler.pkl")


if __name__ == "__main__":
    main()
