# Quantum-Enhanced Financial Volatility Forecasting and Tail-Risk Estimation

**Researcher: Aswini Murathoti**

QFRA LAB is the short dashboard brand; the full title above is the official project title.

A Streamlit research application for the project **Quantum-Enhanced Financial Volatility Forecasting and Tail-Risk Estimation**.

## What is included
- HF Data Library 1-minute OHLCV download using its documented REST API.
- CSV / Parquet upload path.
- Intraday-to-daily aggregation and realized variance / volatility features.
- Random Forest, Histogram Gradient Boosting, and a four-qubit PennyLane VQR.
- Chronological 70% training / 15% reserved validation / 15% untouched test design; the current baseline does not fit on the reserved validation interval.
- Historical and Gaussian-parametric VaR / CVaR.
- Research output ZIP with CSV metrics, test predictions, metadata, and 300-dpi figures.
- IEEEtran LaTeX paper starter and editable PowerPoint presentation template.

## 1. Set up locally
Use Python 3.10–3.12 (recommended). Python 3.13 may have compatibility issues with some scientific packages.

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

## 2. Connect HF Data Library
1. Create/verify your free account at https://hfdatalibrary.com/pages/download.
2. Complete your profile and create an API key. The key expires every 30 days.
3. Open the app, enter a ticker (e.g. AAPL, MSFT, SPY), choose `clean`, paste the key into the password field, and click **Fetch 1-minute data**.
4. Or download a CSV/Parquet file from the HF Data Library and upload it.

The API returns the full ticker history as Parquet; the app aggregates it locally. Never commit your API key to GitHub. Use Streamlit secrets or the password field; do not put it in source code.

## 3. Run the experiment
- Go to **Volatility Forecast** and run the model comparison.
- Review the holdout metrics and actual-vs-predicted graph.
- Go to **Tail-Risk Analysis** to calculate VaR/CVaR.
- Go to **Graph Comparisons** to download the research output ZIP.

## 4. Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload the project files (not your API key or downloaded market data).
2. In Streamlit Community Cloud, create an app from that repository and select `app.py`.
3. Add packages from `requirements.txt` (Cloud will install them automatically).
4. Open the deployed app and enter your HF API key in the sidebar. For a persistent private secret, configure `HF_API_KEY` in Streamlit secrets and modify the app to read it; never expose secrets in a public repo.

## 5. Important research notes
- HF Data Library is based on IEX historical data, not consolidated all-venue U.S. market data and not a real-time feed.
- The Clean version is recommended for volatility/spread empirical work; missing-minute gaps are preserved and not automatically filled.
- Dataset attribution required: Ahmed Elkassabgi (2026), HF Data Library, Zenodo DOI `10.5281/zenodo.19501604`; credit IEX as the underlying data source. License: CC BY 4.0 (subject to source terms).
- The quantum model is a local simulator experiment. Do not claim quantum advantage unless supported by rigorous, repeated, statistically defensible comparisons.
- The app computes historical and Gaussian-parametric tail estimates. Add formal VaR backtesting before claiming calibrated risk forecasts.
- Do not submit template placeholders as experimental results. Run the experiment and replace paper tables/figures with the generated outputs.

## References
- https://hfdatalibrary.com/
- https://hfdatalibrary.com/pages/api
- https://hfdatalibrary.com/pages/versions
- https://hfdatalibrary.com/pages/terms
- IEEE template selector: https://template-selector.ieee.org/


## Screen-by-screen presentation walkthrough

1. **Overview:** connect a ticker first. Present the ticker, number of minute bars, number of daily sessions, date coverage, close-price trend, and realized-volatility chart. All displayed values come from the loaded file/API response.
2. **Data Explorer:** show the OHLC candlestick chart, daily aggregated table, date coverage, and download the daily CSV. Explain that one-minute bars are aggregated into daily OHLCV and realized variance.
3. **Volatility Forecast:** choose the quantum epochs and training-sample cap, run the model comparison, then present the chronological holdout metrics and actual-versus-predicted chart. Do not edit or invent metric values.
4. **Tail-Risk Analysis:** set portfolio value, horizon, and confidence level. Explain historical VaR as the loss threshold and CVaR as the average loss in the tail beyond VaR.
5. **Graph Comparisons:** compare actual and predicted volatility, model error metrics, and tail-risk estimates. Download the underlying CSV files and comparison figures.

The generated visual mockup is an illustrative design reference only. It is not a screenshot of a running app and its sample numbers must not be quoted as results.
