# Bitcoin Price Prediction: Regression, ARIMA and LSTM

Course project for Blockchain & Data Analytics (CCDS 436). It forecasts Bitcoin's next-day closing price and compares regression models, ARIMA and an LSTM network against a naive persistence baseline.

**Author:** Asim Alharshni

## Dataset

The project uses `coin_Bitcoin.csv` from the Kaggle dataset [Cryptocurrency Historical Prices](https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory) by Sudalai Rajkumar, sourced from CoinMarketCap. It has 2,991 daily observations from 29 April 2013 to 6 July 2021. The dataset is not included here; download it and place it next to the script.

## Pipeline

1. **Preparation:**
   - fill missing calendar days with time interpolation
   - treat zero-volume rows as missing
   - add returns, log price, moving averages and rolling volatility
2. **EDA:**
   - price history and distribution plots
   - correlation matrix
   - ADF stationarity tests
   - ACF/PACF plots and seasonal decomposition
3. **Split:** chronological, 80% train and 20% test.
4. **Models:**
   - naive persistence baseline
   - Linear Regression and Random Forest on lag features
   - ARIMA on log price, with the order chosen by AIC: (1,1,3)
   - two-layer LSTM on 60-day windows of log returns
5. **Evaluation:**
   - RMSE, MAE, MAPE and R²
   - direction accuracy
   - a 30-day ARIMA forecast

## Results (test set)

| Model | RMSE (USD) | MAPE |
|---|---|---|
| **LSTM** | **1,212.50** | 2.70% |
| Naive (persistence) | 1,215.93 | 2.69% |
| ARIMA(1,1,3) | 1,217.87 | – |
| Linear Regression | 1,256.87 | – |
| Random Forest | 17,122.34 | 22.46% |

The best models only barely beat the naive baseline, by under 1%, and their direction accuracy is around 50%. This is consistent with the near-random-walk behavior of daily Bitcoin prices. Random Forest does poorly because it cannot extrapolate beyond the price range it saw in training.

## Files

| Path | Description |
|---|---|
| `bitcoin_price_prediction.py` | Full pipeline; writes figures to `figures/` and tables to `results/` |
| `report/Bitcoin_Price_Prediction_Report.pdf` | Final report |
| `presentation/Bitcoin_Price_Prediction_Slides.pptx` | Presentation slides |

## Running

```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels tensorflow
python bitcoin_price_prediction.py
```
