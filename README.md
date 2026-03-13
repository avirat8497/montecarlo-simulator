## Monte Carlo Stock Price Web App

This project is a simple web application to visualize Monte Carlo simulations of a stock price using a geometric Brownian motion model.

### Features

- **Inputs (left panel)**
  - (Optional) Ticker: fetch latest price (and optionally estimate return/volatility) from Yahoo Finance via `yfinance`
  - Current Price
  - Expected Annual Return (%)
  - Annual Volatility (%)
  - Number of trading days
  - Number of simulations
  - Number of paths in the fan chart
  - "Run Simulation" button

- **Outputs (right side)**
  - Distribution histogram of ending prices
  - Price paths fan chart (sample paths over time)
  - Statistics table: median, VaR (95%), percentiles, probability of profit
  - Optional Gemini LLM summary in plain English

### Setup

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

> Note: If `pip install` fails due to a restricted package index / no internet access, you can still use the app by
> manually entering inputs and skipping the ticker fetch and Gemini summarization functionality.

3. Run the Streamlit app:

```bash
streamlit run app.py
```

4. Open the URL shown in your terminal (typically `http://localhost:8501`) in your browser.

### Enabling Gemini LLM summaries

1. Ensure `google-generativeai` is installed (it is listed in `requirements.txt`).
2. Set your Gemini API key in the environment before running Streamlit, for example:

```bash
export GEMINI_API_KEY="your_api_key_here"
streamlit run app.py
```

3. After running a simulation, click **"Explain in simple terms"** under the statistics table to have Gemini summarize the results for a non-technical audience.
