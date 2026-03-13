import os

import streamlit as st
import numpy as np
import pandas as pd

from montecarlo import run_monte_carlo
import altair as alt
from datetime import date, datetime, timedelta

try:
    import google.generativeai as genai  # type: ignore
except Exception:
    genai = None


st.set_page_config(
    page_title="Monte Carlo Simulator",
    layout="wide",
)

st.title("Monte Carlo Stock Price Simulator")
st.caption(
    "Simulate future stock prices using a geometric Brownian motion Monte Carlo model."
)

# Single dark theme (Bloomberg-style) with cyan accent
dark_css = """
    <style>
    .stApp {
        background-color: #050608;
        color: #e5e7eb;
        font-family: "IBM Plex Mono", Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b0e11 !important;
        border-right: 1px solid #1f2933;
    }
    .stButton button {
        background-color: #00d4ff !important;
        color: #020617 !important;
        border-radius: 0 !important;
        border: 1px solid #00d4ff !important;
        font-weight: 600 !important;
    }
    .stButton button:hover {
        background-color: #22e0ff !important;
        border-color: #7ee6ff !important;
    }
    input[type="range"]::-webkit-slider-thumb {
        background-color: #00d4ff;
    }
    input[type="range"]::-moz-range-thumb {
        background-color: #00d4ff;
    }
    .stSlider label {
        font-size: 0.95rem;
        color: #e5e7eb;
    }
    .stSlider span {
        font-size: 0.95rem;
    }
    h3 {
        font-size: 1.3rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase;
    }
    .stTable td, .stTable th {
        background-color: #020617 !important;
        color: #e5e7eb !important;
        border-color: #1f2937 !important;
    }
    .stDataFrame table thead tr th {
        background-color: #111827 !important;
        color: #00d4ff !important;
        font-weight: 600 !important;
    }
    .summary-card {
        border-radius: 0.5rem;
        padding: 1rem 1.25rem;
        background: radial-gradient(circle at top left, rgba(0,212,255,0.14), transparent 55%),
                    radial-gradient(circle at bottom right, rgba(34,197,94,0.16), transparent 55%),
                    #020617;
        border: 1px solid rgba(0,212,255,0.75);
        box-shadow: 0 0 20px rgba(0,212,255,0.22);
        font-size: 0.9rem;
        line-height: 1.4;
    }
    .ticker-header {
        font-size: 1.4rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        margin-bottom: 0.75rem;
        color: #e5e7eb;
    }
    [data-testid="stExpander"] {
        border: 1px solid #1f2937;
        border-radius: 0.25rem;
        margin-top: 0.5rem;
    }
    [data-testid="stExpander"] summary {
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .stats-table-wrapper {
        max-height: 260px;
        overflow-y: auto;
    }
    .block-container {
        padding-top: 2rem;
    }
    </style>
"""

st.markdown(dark_css, unsafe_allow_html=True)


with st.sidebar:
    st.header("Inputs")

    # -----------------------------
    # Optional: fetch from yfinance
    # -----------------------------
    st.subheader("Ticker (optional)")
    ticker = st.text_input("Ticker", value="", placeholder="e.g. AAPL, MSFT, TSLA").strip().upper()
    lookback_years = st.slider("Lookback (years) for estimates", min_value=1, max_value=10, value=3, step=1)

    yf_available = True
    try:
        import yfinance as yf  # type: ignore
    except Exception:
        yf_available = False

    fetch_col1, fetch_col2 = st.columns([1, 1])
    with fetch_col1:
        fetch_button = st.button("Fetch from Yahoo Finance", disabled=not bool(ticker))
    with fetch_col2:
        apply_estimates = st.checkbox("Also estimate return/vol", value=True)

    if fetch_button:
        if not yf_available:
            st.error(
                "yfinance isn't installed. Install it with `pip install yfinance` (and ensure your pip index can reach it)."
            )
        else:
            try:
                start = date.today() - timedelta(days=int(365 * lookback_years))
                df = yf.download(
                    tickers=ticker,
                    start=start.isoformat(),
                    progress=False,
                    auto_adjust=False,
                )

                if df is None or df.empty:
                    raise RuntimeError("No data returned (invalid ticker or no connectivity).")

                price_series = None
                for col in ["Adj Close", "Close"]:
                    if col in df.columns:
                        price_series = df[col].dropna()
                        break
                if price_series is None or price_series.empty:
                    raise RuntimeError("Price column not found in downloaded data.")

                last_price = float(price_series.iloc[-1])
                st.session_state["current_price"] = last_price

                if apply_estimates:
                    log_returns = np.log(price_series / price_series.shift(1)).dropna()
                    if log_returns.empty:
                        raise RuntimeError("Not enough data to compute returns.")

                    mu_annual = float(log_returns.mean() * 252.0)
                    vol_annual = float(log_returns.std(ddof=1) * np.sqrt(252.0))
                    st.session_state["exp_return_pct"] = mu_annual * 100.0
                    st.session_state["volatility_pct"] = vol_annual * 100.0

                st.success(f"Loaded {ticker}. Updated inputs from latest data.")

                # Store last fetched time for display
                now = datetime.now()
                st.session_state["last_fetched"] = now.strftime("%I:%M %p").lstrip("0")
            except Exception as e:
                st.error(f"Failed to fetch data for {ticker}: {e}")

    # Last fetched timestamp (if available)
    last_fetched = st.session_state.get("last_fetched")
    if last_fetched:
        st.caption(f"Last fetched: {last_fetched}")

    st.divider()
    st.subheader("Simulation Inputs")

    preset_defaults = {
        "Bear": {"exp": -5.0, "vol": 40.0},
        "Base": {"exp": 10.0, "vol": 25.0},
        "Bull": {"exp": 25.0, "vol": 20.0},
    }

    # Scenario preset selector (Bear / Base / Bull / Custom)
    preset = st.session_state.get("scenario_preset", "Base")
    preset = st.segmented_control(
        "Scenario Preset",
        options=["Bear", "Base", "Bull", "Custom"],
        default=preset if preset in ["Bear", "Base", "Bull", "Custom"] else "Base",
    )
    st.session_state["scenario_preset"] = preset

    # If a non-Custom preset was chosen, override exp/vol defaults
    if preset in preset_defaults:
        st.session_state["exp_return_pct"] = preset_defaults[preset]["exp"]
        st.session_state["volatility_pct"] = preset_defaults[preset]["vol"]

    current_price = st.number_input(
        "Current Price",
        min_value=0.01,
        value=float(st.session_state.get("current_price", 255.42)),
        step=1.0,
        format="%.2f",
    )

    exp_return_pct = st.slider(
        "Expected Annual Return (%)",
        min_value=-50.0,
        max_value=50.0,
        value=float(st.session_state.get("exp_return_pct", 15.0)),
        step=0.5,
    )

    volatility_pct = st.slider(
        "Annual Volatility (%)",
        min_value=1.0,
        max_value=150.0,
        value=float(st.session_state.get("volatility_pct", 30.0)),
        step=1.0,
    )

    # If sliders no longer match the active preset values, switch to Custom
    if preset in preset_defaults:
        preset_exp = preset_defaults[preset]["exp"]
        preset_vol = preset_defaults[preset]["vol"]
        if not np.isclose(exp_return_pct, preset_exp) or not np.isclose(
            volatility_pct, preset_vol
        ):
            st.session_state["scenario_preset"] = "Custom"

    num_days = st.slider(
        "Number of Trading Days",
        min_value=30,
        max_value=756,
        value=252,
        step=21,
    )

    with st.expander("Advanced settings"):
        num_simulations = st.number_input(
            "Number of Simulations",
            min_value=100,
            max_value=100_000,
            value=10_000,
            step=100,
        )

        num_paths_for_chart = st.slider(
            "Number of Paths in Fan Chart",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
        )

        st.markdown("**Scenario B (comparison)**")
        enable_scenario_b = st.checkbox("Enable Scenario B", value=False)

        if enable_scenario_b:
            exp_return_pct_b = st.slider(
                "Scenario B Expected Annual Return (%)",
                min_value=-50.0,
                max_value=50.0,
                value=float(
                    st.session_state.get("exp_return_pct_b", exp_return_pct - 5.0)
                ),
                step=0.5,
                key="exp_return_pct_b_slider",
            )
            volatility_pct_b = st.slider(
                "Scenario B Annual Volatility (%)",
                min_value=1.0,
                max_value=150.0,
                value=float(
                    st.session_state.get("volatility_pct_b", volatility_pct + 10.0)
                ),
                step=1.0,
                key="volatility_pct_b_slider",
            )
            num_days_b = st.slider(
                "Scenario B Number of Trading Days",
                min_value=30,
                max_value=756,
                value=int(st.session_state.get("num_days_b", num_days)),
                step=21,
                key="num_days_b_slider",
            )
        else:
            exp_return_pct_b = exp_return_pct
            volatility_pct_b = volatility_pct
            num_days_b = num_days

    run_button = st.button("Run Simulation", type="primary")
    auto_run = st.checkbox("Auto-run on change", value=False)


left_col, right_col = st.columns(2)


def summarize_with_gemini(
    stats: dict,
    ticker: str | None,
    num_days: int,
    num_simulations: int,
) -> str:
    """
    Use Gemini to summarize the Monte Carlo result in simple layman terms.
    """
    if genai is None:
        return "Gemini client library (`google-generativeai`) is not installed, so AI summaries are disabled."

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Set the `GEMINI_API_KEY` environment variable to enable Gemini summaries."

    try:
        # Log a masked version of the API key for debugging
        masked = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "***masked***"
        print(f"[Gemini debug] GEMINI_API_KEY (masked): {masked} (length={len(api_key)})")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemma-3-27b-it")
        asset_label = ticker if ticker else "this asset"

        prompt = f"""
<start_of_turn>user
You are helping a non-technical investor understand a Monte Carlo stock price simulation in very simple terms.

Here are the key numbers:
- Asset: {asset_label}
- Starting price: ${stats['starting_price']:.2f}
- Median ending price after {num_days} trading days: ${stats['median_ending_price']:.2f}
- 5th percentile ending price: ${stats['p5']:.2f}
- 95th percentile ending price: ${stats['p95']:.2f}
- Probability of finishing above the starting price: {stats['prob_profit_pct']:.1f}%
- 95% Value at Risk (how much you could lose in a bad year): ${stats['var_95']:.2f}
- Number of simulated future paths: {num_simulations}

In 3–6 short sentences, explain in friendly, plain English:
- What this range of prices roughly means for the investor
- How to think about the upside vs downside risk
- A gentle reminder that this is just a model and not a guarantee

Avoid jargon. Do not restate every number mechanically; focus on intuition.
<end_of_turn>
"""

        response = model.generate_content(prompt)
        text = getattr(response, "text", "") or ""
        return text.strip() or "Gemini did not return any text for this request."
    except Exception as exc:
        message = str(exc)
        if " 429 " in message or "quota" in message.lower():
            return (
                "Gemini is currently over its usage quota for this API key, so I can't generate a summary right now. "
                "You can either wait a bit and try again, or use a key/project with available quota."
            )
        return f"Gemini summarization failed: {exc}"

params_now = {
    "current_price": float(current_price),
    "exp_return_pct": float(exp_return_pct),
    "volatility_pct": float(volatility_pct),
    "num_days": int(num_days),
    "num_simulations": int(num_simulations),
    "num_paths_for_chart": int(num_paths_for_chart),
    "enable_scenario_b": bool(
        "enable_scenario_b" in locals() and enable_scenario_b  # type: ignore[name-defined]
    ),
}

prev_params = st.session_state.get("last_params")
st.session_state["last_params"] = params_now

should_run = run_button or (auto_run and params_now != prev_params)


if should_run:
    exp_return = exp_return_pct / 100.0
    volatility = volatility_pct / 100.0

    # Visual loading indicator while simulations run
    progress_placeholder = st.empty()
    progress_bar = progress_placeholder.progress(
        0, text="Running Monte Carlo simulations... 0%"
    )

    def on_progress(fraction: float) -> None:
        percent = int(max(0, min(100, fraction * 100)))
        progress_bar.progress(
            percent,
            text=f"Running Monte Carlo simulations... {percent}%",
        )

    with st.spinner("Running Monte Carlo simulations..."):
        end_prices, paths, stats = run_monte_carlo(
            current_price=current_price,
            exp_return=exp_return,
            volatility=volatility,
            num_days=num_days,
            num_simulations=int(num_simulations),
            num_paths_for_chart=int(num_paths_for_chart),
            progress_callback=on_progress,
        )

        result_a = {
            "end_prices": end_prices,
            "paths": paths,
            "stats": stats,
            "params": {
                "ticker": ticker or None,
                "num_days": int(num_days),
                "num_simulations": int(num_simulations),
                "label": "Scenario A",
            },
        }

        result_b = None
        if "enable_scenario_b" in locals() and enable_scenario_b:  # type: ignore[name-defined]
            exp_return_b = exp_return_pct_b / 100.0  # type: ignore[name-defined]
            volatility_b = volatility_pct_b / 100.0  # type: ignore[name-defined]

            end_prices_b, paths_b, stats_b = run_monte_carlo(
                current_price=current_price,
                exp_return=exp_return_b,
                volatility=volatility_b,
                num_days=int(num_days_b),  # type: ignore[name-defined]
                num_simulations=int(num_simulations),
                num_paths_for_chart=int(num_paths_for_chart),
                progress_callback=None,
            )

            result_b = {
                "end_prices": end_prices_b,
                "paths": paths_b,
                "stats": stats_b,
                "params": {
                    "ticker": ticker or None,
                    "num_days": int(num_days_b),  # type: ignore[name-defined]
                    "num_simulations": int(num_simulations),
                    "label": "Scenario B",
                },
            }

    progress_placeholder.empty()

    st.session_state["mc_results"] = {
        "A": result_a,
        "B": result_b,
    }


results = st.session_state.get("mc_results")

if results is not None:
    result_a = results.get("A")
    result_b = results.get("B")

    end_prices = result_a["end_prices"]
    paths = result_a["paths"]
    stats = result_a["stats"]
    params = result_a.get("params", {})

    # Ticker + price header
    header_ticker = params.get("ticker") or "ASSET"
    header_price = stats["starting_price"]
    st.markdown(
        f'<div class="ticker-header">{header_ticker} · ${header_price:,.2f}</div>',
        unsafe_allow_html=True,
    )

    # Inline stats bar (Median, P(Profit), VaR)
    median_val = stats["median_ending_price"]
    prob_profit = stats["prob_profit_pct"]
    var_95 = stats["var_95"]

    bar_cols = st.columns(3)
    with bar_cols[0]:
        st.markdown(
            f"<div style='font-size:0.7rem; color:#9ca3af;'>Median Ending Price</div>"
            f"<div style='font-size:1.1rem; font-weight:600;'>${median_val:,.2f}</div>",
            unsafe_allow_html=True,
        )
    with bar_cols[1]:
        color = "#22c55e" if prob_profit >= 50.0 else "#ef4444"
        st.markdown(
            f"<div style='font-size:0.7rem; color:#9ca3af;'>Probability of Profit</div>"
            f"<div style='font-size:1.1rem; font-weight:600; color:{color};'>{prob_profit:.1f}%</div>",
            unsafe_allow_html=True,
        )
    with bar_cols[2]:
        st.markdown(
            f"<div style='font-size:0.7rem; color:#9ca3af;'>Value at Risk (95%)</div>"
            f"<div style='font-size:1.1rem; font-weight:600; color:#ef4444;'>${var_95:,.2f}</div>",
            unsafe_allow_html=True,
        )

    # Scenario outcomes cards (10th / 50th / 90th percentiles)
    p10, p50, p90 = np.percentile(end_prices, [10, 50, 90])
    card_cols = st.columns(3)
    with card_cols[0]:
        st.markdown(
            "<div style='font-size:0.75rem; color:#9ca3af;'>Bear (10th)</div>"
            f"<div style='font-size:1.1rem; font-weight:600; color:#ef4444;'>${p10:,.2f}</div>",
            unsafe_allow_html=True,
        )
    with card_cols[1]:
        st.markdown(
            "<div style='font-size:0.75rem; color:#9ca3af;'>Base (50th)</div>"
            f"<div style='font-size:1.1rem; font-weight:600;'>${p50:,.2f}</div>",
            unsafe_allow_html=True,
        )
    with card_cols[2]:
        st.markdown(
            "<div style='font-size:0.75rem; color:#9ca3af;'>Bull (90th)</div>"
            f"<div style='font-size:1.1rem; font-weight:600; color:#22c55e;'>${p90:,.2f}</div>",
            unsafe_allow_html=True,
        )

    # Top row: two equal charts
    top_left, top_right = st.columns(2)

    with top_left:
        st.subheader("Ending Price Distribution")

        # Build manual histogram so we can color "good" vs "bad" outcomes
        upper = float(np.percentile(end_prices, 99))
        clipped = end_prices[end_prices <= upper]
        if clipped.size < 10:
            clipped = end_prices

        counts, bin_edges = np.histogram(clipped, bins=50)
        bin_starts = bin_edges[:-1]
        bin_ends = bin_edges[1:]
        bin_centers = 0.5 * (bin_starts + bin_ends)
        is_good = bin_centers >= current_price

        hist_df = pd.DataFrame(
            {
                "bin_start": bin_starts,
                "bin_end": bin_ends,
                "count": counts,
                "is_good": is_good,
            }
        )

        hist = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.9)
            .encode(
                x=alt.X(
                    "bin_start:Q",
                    bin="binned",
                    title="Ending Price ($)",
                    axis=alt.Axis(format=",.2f"),
                ),
                x2="bin_end:Q",
                y=alt.Y("count:Q", title="Count"),
                color=alt.condition(
                    "datum.is_good",
                    alt.value("#22c55e"),  # green for profitable
                    alt.value("#FF4444"),  # vivid red for loss
                ),
                tooltip=[
                    alt.Tooltip("bin_start:Q", title="From", format=",.2f"),
                    alt.Tooltip("bin_end:Q", title="To", format=",.2f"),
                    alt.Tooltip("count:Q", title="Count"),
                ],
            )
        )

        # Theoretical normal curve overlay scaled to histogram height
        mu = float(end_prices.mean())
        sigma = float(end_prices.std(ddof=1)) or 1.0
        x_vals = np.linspace(bin_edges[0], bin_edges[-1], 200)
        pdf = (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(
            -0.5 * ((x_vals - mu) / sigma) ** 2
        )
        pdf_scaled = pdf / pdf.max() * (counts.max() if counts.max() > 0 else 1.0)
        curve_df = pd.DataFrame({"x": x_vals, "count": pdf_scaled})

        curve = (
            alt.Chart(curve_df)
            .mark_line(color="#38bdf8", strokeWidth=2)
            .encode(
                x="x:Q",
                y="count:Q",
            )
        )

        start_line = (
            alt.Chart(pd.DataFrame({"x": [current_price]}))
            .mark_rule(color="#f97316")
            .encode(x="x:Q")
        )

        layered_hist = hist + curve + start_line

        # Optional Scenario B overlay as outline
        if result_b is not None:
            end_prices_b = result_b["end_prices"]
            upper_b = float(np.percentile(end_prices_b, 99))
            clipped_b = end_prices_b[end_prices_b <= upper_b]
            if clipped_b.size < 10:
                clipped_b = end_prices_b

            counts_b, bin_edges_b = np.histogram(clipped_b, bins=50)
            bin_starts_b = bin_edges_b[:-1]
            bin_ends_b = bin_edges_b[1:]

            hist_df_b = pd.DataFrame(
                {
                    "bin_start": bin_starts_b,
                    "bin_end": bin_ends_b,
                    "count": counts_b,
                }
            )

            outline_b = (
                alt.Chart(hist_df_b)
                .mark_line(color="#00d4ff", strokeWidth=2, opacity=0.8)
                .encode(
                    x=alt.X(
                        "bin_start:Q",
                        title="Ending Price ($)",
                        axis=alt.Axis(format=",.2f"),
                    ),
                    y=alt.Y("count:Q", title="Count"),
                )
            )

            layered_hist = layered_hist + outline_b

        st.altair_chart(
            layered_hist.properties(height=320),
            use_container_width=True,
        )

    with top_right:
        st.subheader("Price Paths Percentile Bands")

        days = np.arange(paths.shape[0])
        p5 = np.percentile(paths, 5, axis=1)
        p50 = np.percentile(paths, 50, axis=1)
        p95 = np.percentile(paths, 95, axis=1)

        band_df = pd.DataFrame(
            {
                "Day": days,
                "p5": p5,
                "p50": p50,
                "p95": p95,
            }
        )

        # Scenario A bands
        band_lower_a = (
            alt.Chart(band_df)
            .mark_area(opacity=0.35, color="#00d4ff")
            .encode(
                x=alt.X("Day:Q", title="Day"),
                y=alt.Y("p5:Q", title="Price"),
                y2="p50:Q",
            )
        )

        band_upper_a = (
            alt.Chart(band_df)
            .mark_area(opacity=0.55, color="#00d4ff")
            .encode(
                x="Day:Q",
                y="p50:Q",
                y2="p95:Q",
            )
        )

        median_line_a = (
            alt.Chart(band_df)
            .mark_line(color="#0ea5e9", strokeWidth=2)
            .encode(
                x="Day:Q",
                y="p50:Q",
            )
        )

        layered_bands = band_lower_a + band_upper_a + median_line_a

        # Optional Scenario B overlay (bands + median)
        if result_b is not None:
            paths_b = result_b["paths"]
            days_b = np.arange(paths_b.shape[0])
            p5_b = np.percentile(paths_b, 5, axis=1)
            p50_b = np.percentile(paths_b, 50, axis=1)
            p95_b = np.percentile(paths_b, 95, axis=1)

            band_df_b = pd.DataFrame(
                {
                    "Day": days_b,
                    "p5": p5_b,
                    "p50": p50_b,
                    "p95": p95_b,
                }
            )

            band_lower_b = (
                alt.Chart(band_df_b)
                .mark_area(opacity=0.25, color="#f97316")
                .encode(
                    x="Day:Q",
                    y="p5:Q",
                    y2="p50:Q",
                )
            )

            band_upper_b = (
                alt.Chart(band_df_b)
                .mark_area(opacity=0.4, color="#f97316")
                .encode(
                    x="Day:Q",
                    y="p50:Q",
                    y2="p95:Q",
                )
            )

            median_line_b = (
                alt.Chart(band_df_b)
                .mark_line(color="#fb923c", strokeWidth=2)
                .encode(
                    x="Day:Q",
                    y="p50:Q",
                )
            )

            layered_bands = layered_bands + band_lower_b + band_upper_b + median_line_b

        # Horizontal starting price reference line (dashed white)
        start_ref = (
            alt.Chart(pd.DataFrame({"y": [stats["starting_price"]]}))
            .mark_rule(color="#e5e7eb", strokeDash=[4, 4], opacity=0.7)
            .encode(y="y:Q")
        )

        st.altair_chart(
            (layered_bands + start_ref).properties(height=320),
            use_container_width=True,
        )

    # Middle row: Max drawdown distribution (full width)
    st.subheader("Max Drawdown Distribution")

    # Scenario A max drawdowns
    running_max_a = np.maximum.accumulate(paths, axis=0)
    drawdowns_a = (running_max_a - paths) / running_max_a
    mdd_a = drawdowns_a.max(axis=0) * 100.0  # in %

    dd_data = pd.DataFrame(
        {
            "max_drawdown_pct": mdd_a,
            "scenario": "A",
        }
    )

    base_hist = (
        alt.Chart(dd_data)
        .mark_bar(opacity=0.7, color="#22c55e")
        .encode(
            x=alt.X(
                "max_drawdown_pct:Q",
                bin=alt.Bin(maxbins=40),
                title="Max Drawdown (%)",
            ),
            y=alt.Y("count():Q", title="Number of Paths"),
            tooltip=[
                alt.Tooltip("count():Q", title="Paths"),
            ],
        )
    )

    layered_dd = base_hist

    # Scenario B overlay as outline, if available
    if result_b is not None:
        paths_b = result_b["paths"]
        running_max_b = np.maximum.accumulate(paths_b, axis=0)
        drawdowns_b = (running_max_b - paths_b) / running_max_b
        mdd_b = drawdowns_b.max(axis=0) * 100.0

        dd_data_b = pd.DataFrame(
            {
                "max_drawdown_pct": mdd_b,
                "scenario": "B",
            }
        )

        outline_dd = (
            alt.Chart(dd_data_b)
            .mark_line(color="#f97316", strokeWidth=2, opacity=0.85)
            .encode(
                x=alt.X(
                    "max_drawdown_pct:Q",
                    title="Max Drawdown (%)",
                ),
                y=alt.Y("count():Q", title="Number of Paths"),
            )
        )

        layered_dd = layered_dd + outline_dd

    st.altair_chart(layered_dd.properties(height=260), use_container_width=True)

    # Bottom row: stats and AI summary side by side
    bottom_left, bottom_right = st.columns(2)

    with bottom_left:
        st.subheader("Statistics")
        stats_rows = [
            ("Starting Price", f"${stats['starting_price']:.2f}", ""),
            ("Median Ending Price", f"${stats['median_ending_price']:.2f}", ""),
            ("5th Percentile", f"${stats['p5']:.2f}", ""),
            ("95th Percentile", f"${stats['p95']:.2f}", ""),
            (
                "Probability of Profit",
                f"{stats['prob_profit_pct']:.1f}%",
                '<span style="color:#22c55e;">▲</span>',
            ),
            (
                "Value at Risk (95%)",
                f"${stats['var_95']:.2f}",
                '<span style="color:#FF4444;">▼</span>',
            ),
        ]

        table_html = [
            '<div class="stats-table-wrapper">',
            '<table style="width:100%; border-collapse:collapse;">',
            "<thead><tr>",
            '<th style="text-align:left; padding:4px 8px;">Metric</th>',
            '<th style="text-align:right; padding:4px 8px;">Value</th>',
            '<th style="text-align:center; padding:4px 8px; width:40px;"></th>',
            "</tr></thead><tbody>",
        ]
        for metric, value, indicator in stats_rows:
            table_html.append(
                "<tr>"
                f'<td style="padding:4px 8px;">{metric}</td>'
                f'<td style="padding:4px 8px; text-align:right;">{value}</td>'
                f'<td style="padding:4px 8px; text-align:center;">{indicator}</td>'
                "</tr>"
            )
        table_html.append("</tbody></table></div>")

        st.markdown("".join(table_html), unsafe_allow_html=True)

    with bottom_right:
        st.subheader("AI Summary")
        with st.container():
            if st.button("Explain in simple terms", key="gemini_explain"):
                with st.spinner("Asking Gemini to summarize..."):
                    summary_text = summarize_with_gemini(
                        stats=stats,
                        ticker=params.get("ticker"),
                        num_days=params.get("num_days", num_days),
                        num_simulations=params.get(
                            "num_simulations", int(num_simulations)
                        ),
                    )
                st.markdown(
                    f'<div class="summary-card">{summary_text}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption(
                    "Click the button above to ask Gemini for a plain-English explanation of these results."
                )

else:
    st.info("Set your inputs in the left panel and click **Run Simulation**.")

