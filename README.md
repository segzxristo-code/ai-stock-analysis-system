# ai-stock-analysis-system
# Integrated Stock Market Analysis System
**Combining Deep Learning (LSTM) Hourly Price Prediction with AI-Powered Financial Ratio Analysis**

## Overview

Traditional stock market evaluation separates technical price forecasting from fundamental financial health analysis, forcing investors to manually synthesize insights across different tools. This project implements a dual-component decision support pipeline that pairs **short-term quantitative forecasting** (using a 3-layer Long Short-Term Memory neural network) with **long-term qualitative fundamental evaluation** (using the DeepSeek-R1 LLM via OpenRouter API).

---

## System Architecture & Methodology

1. **Data Ingestion & Preprocessing**
   * Collects two months of hourly historical stock data via Yahoo Finance (`yfinance`).
   * Applies timezone normalization, missing value removal, and `MinMaxScaler` normalization ($[0, 1]$).
   * Structures data into supervised sliding windows of **60 consecutive hours** to predict the next hourly closing price.

2. **LSTM Price Prediction Model**
   * **Architecture:** 3 stacked LSTM layers (`128` $\rightarrow$ `64` $\rightarrow$ `32` units, each followed by `0.2` dropout), a `16`-unit Dense layer, and a single linear output node (**128,929 trainable parameters**).
   * **Training:** Adam optimizer with Mean Squared Error (MSE) loss, 80/20 train-test split (with 20% of training data reserved for validation), batch size of `32`, and Early Stopping (`patience=10`).

3. **AI-Powered Financial Ratio Analysis**
   * Evaluates **10 key financial ratios** across **Liquidity** (Current, Quick, Cash), **Profitability** (ROE, ROA, Net Margin), and **Leverage** (Debt-to-Equity, Debt-to-Assets).
   * Sends structured financial metrics for major tech equities (**AAPL, TSLA, MSFT, GOOGL**) to **DeepSeek-R1** (`temperature=0.7`) via OpenRouter API to generate automated strengths, weaknesses, buy considerations, and risk cautions

---

## Key Results & Findings

### Visualizations
![AAPL Hourly Stock Price](AAPL_hourly_history.png)
![LSTM Model Performance](AAPL_model_performance.png)
![AAPL 24-Hour Price Forecast](AAPL_24h_forecast.png)

### 1. LSTM Forecasting Performance (AAPL)
Evaluated on 297 hourly data points (October 6 – December 4, 2025), yielding 237 sliding-window sequences (189 training, 48 testing)

| Metric | Training Set | Test Set |
| :--- | :---: | :---: |
| **RMSE** | $3.17 | $6.45 |
| **MAE** | $2.51 | $5.81 |
| **$R^2$ Score** | 0.7252 | -2.4248 |

* **24-Hour Forward Forecast:** Predicted a **2.69% ($7.54) decline** for AAPL over a 24-hour horizon, moving from **$280.65** to **$277.79** (1h), **$276.62** (6h), **$275.17** (12h), and **$273.11** (24h).
* **Model Insight:** While the network captured training trends effectively ($R^2 = 0.7252$), negative test $R^2$ highlights the difficulty of short-horizon hourly financial time-series generalization without external sentiment or macroeconomic features

### 2. Comparative Financial Ratio Analysis (FY2024)

| Metric | AAPL | TSLA | MSFT | GOOGL |
| :--- | :---: | :---: | :---: | :---: |
| **Current Ratio** | 1.07x | 1.84x | 1.27x | **2.74x** |
| **Quick Ratio** | 0.95x | 1.42x | 1.25x | **2.72x** |
| **Return on Equity (ROE)** | **147%** | 19% | 36% | 29% |
| **Return on Assets (ROA)** | **22%** | 8% | 18% | 19% |
| **Net Margin** | 23.6% | 12% | **36%** | 27% |
| **Debt-to-Equity** | 1.97x | 0.18x | 0.41x | **0.12x** |
| **Revenue** | **$391B** | $95B | $245B | $307B |

* **AAPL:** Industry-leading ROE (147%) and revenue ($391B), offset by tighter liquidity (1.07x) and higher leverage (1.97x).
* **GOOGL:** Strongest balance sheet liquidity (2.74x current ratio) and lowest debt-to-equity (0.12x) alongside 27% net margins.
* **MSFT:** Highest net profit margin (36%) with balanced leverage (0.41x) and strong ROE (36%).
* **TSLA:** Solid liquidity (1.84x) and low leverage (0.18x), though trailing peers in profitability and asset efficiency

---

## Tech Stack
* **Language:** Python 3.x
* **Deep Learning & Data:** TensorFlow / Keras, Scikit-Learn, Pandas, NumPy, `yfinance`
* **Visualization:** Matplotlib
* **LLM Integration:** DeepSeek-R1 via OpenRouter API

---

## Project Structure

```text
ai-stock-analysis-system/
├── src/                    # Python scripts / Jupyter notebooks for LSTM & API pipeline
├── assets/                 # Output charts (loss curves, 24h forecast, ratio comparisons)
├── report/                 # Academic paper / technical report
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
