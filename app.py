# ============================================================
# NIFTY 50 QUANTITATIVE TRADING ENGINE
# YAHOO FINANCE RESEARCH EDITION
# INDIA STANDARD TIME (IST)
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from plotly.subplots import make_subplots
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime
from zoneinfo import ZoneInfo


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIFTY 50 Quantitative Trading Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

IST = ZoneInfo("Asia/Kolkata")

NIFTY_TICKER = "^NSEI"

CRORE = 10000000

st.title("📈 NIFTY 50 Quantitative Trading Engine")

st.caption(
    "Yahoo Finance Research Edition | "
    "Quantitative Market Analysis | "
    "Options Analytics"
)


# ============================================================
# 2. IST TIME FUNCTIONS
# ============================================================

def current_ist():

    return datetime.now(IST)


def format_market_date(timestamp):

    timestamp = pd.Timestamp(timestamp)

    if timestamp.tzinfo is not None:

        timestamp = timestamp.tz_convert(IST)

    return timestamp.strftime(
        "%d %B %Y"
    )


def format_ist_datetime(timestamp):

    timestamp = pd.Timestamp(timestamp)

    if timestamp.tzinfo is None:

        timestamp = timestamp.tz_localize(IST)

    else:

        timestamp = timestamp.tz_convert(IST)

    return timestamp.strftime(
        "%d %b %Y, %I:%M:%S %p IST"
    )


# ============================================================
# 3. FETCH NIFTY DATA
# ============================================================

@st.cache_data(ttl=300)
def fetch_nifty_data(period, interval):

    ticker = yf.Ticker(NIFTY_TICKER)

    df = ticker.history(
        period=period,
        interval=interval,
        auto_adjust=False
    )

    if df is None or df.empty:

        raise ValueError(
            "Yahoo Finance returned no NIFTY data."
        )

    df = df.copy().sort_index()

    required = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    for col in required:

        if col not in df.columns:

            raise ValueError(
                f"Missing market-data column: {col}"
            )

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=required
    )

    if df.empty:

        raise ValueError(
            "No valid NIFTY price records available."
        )

    return df


# ============================================================
# 4. TECHNICAL INDICATORS
# ============================================================

def calculate_indicators(df, interval):

    result = df.copy()

    close = result["Close"]

    result["SMA20"] = (
        close.rolling(20).mean()
    )

    result["SMA50"] = (
        close.rolling(50).mean()
    )

    result["SMA200"] = (
        close.rolling(200).mean()
    )

    result["EMA12"] = (
        close.ewm(
            span=12,
            adjust=False
        ).mean()
    )

    result["EMA26"] = (
        close.ewm(
            span=26,
            adjust=False
        ).mean()
    )

    result["MACD"] = (
        result["EMA12"]
        - result["EMA26"]
    )

    result["MACD_SIGNAL"] = (
        result["MACD"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    result["MACD_HIST"] = (
        result["MACD"]
        - result["MACD_SIGNAL"]
    )

    delta = close.diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = (
        avg_gain
        / avg_loss.replace(0, np.nan)
    )

    result["RSI"] = (
        100 - 100 / (1 + rs)
    )

    result.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    result.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "RSI"
    ] = 50

    result["LOG_RETURN"] = np.log(
        close / close.shift(1)
    )

    periods_per_year = (
        52 if interval == "1wk" else 252
    )

    result["HV20"] = (
        result["LOG_RETURN"]
        .rolling(20)
        .std()
        * np.sqrt(periods_per_year)
        * 100
    )

    rolling_std = (
        close.rolling(20).std()
    )

    result["BB_UPPER"] = (
        result["SMA20"]
        + 2 * rolling_std
    )

    result["BB_LOWER"] = (
        result["SMA20"]
        - 2 * rolling_std
    )

    return result


# ============================================================
# 5. BLACK-SCHOLES-MERTON
# ============================================================

def bsm_metrics(
    S,
    K,
    T,
    sigma,
    r,
    option_type
):

    if min(S, K, T, sigma) <= 0:

        raise ValueError(
            "Invalid Black-Scholes inputs."
        )

    sqrt_T = np.sqrt(T)

    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * sqrt_T)

    d2 = d1 - sigma * sqrt_T

    pdf = norm.pdf(d1)

    gamma = (
        pdf / (S * sigma * sqrt_T)
    )

    vega = (
        S * pdf * sqrt_T / 100
    )

    vanna = (
        -pdf * d2 / sigma
    )

    dd1_dT = (
        (r + 0.5 * sigma**2)
        / (2 * sigma * sqrt_T)
        -
        np.log(S / K)
        / (2 * sigma * T**1.5)
    )

    charm = (
        -pdf * dd1_dT / 365
    )

    if option_type == "CE":

        price = (
            S * norm.cdf(d1)
            -
            K
            * np.exp(-r * T)
            * norm.cdf(d2)
        )

        delta = norm.cdf(d1)

        theta = (
            -S * pdf * sigma
            / (2 * sqrt_T)
            -
            r
            * K
            * np.exp(-r * T)
            * norm.cdf(d2)
        )

    else:

        price = (
            K
            * np.exp(-r * T)
            * norm.cdf(-d2)
            -
            S * norm.cdf(-d1)
        )

        delta = (
            norm.cdf(d1) - 1
        )

        theta = (
            -S * pdf * sigma
            / (2 * sqrt_T)
            +
            r
            * K
            * np.exp(-r * T)
            * norm.cdf(-d2)
        )

    return {
        "PRICE": price,
        "DELTA": delta,
        "GAMMA": gamma,
        "VEGA": vega,
        "THETA": theta / 365,
        "VANNA": vanna,
        "CHARM": charm
    }


# ============================================================
# 6. IMPLIED VOLATILITY SOLVER
# ============================================================

def solve_iv(
    market_price,
    S,
    K,
    T,
    r,
    option_type
):

    if market_price <= 0:
        return np.nan

    def objective(vol):

        return (
            bsm_metrics(
                S,
                K,
                T,
                vol,
                r,
                option_type
            )["PRICE"]
            - market_price
        )

    try:

        return brentq(
            objective,
            0.001,
            3.0
        )

    except ValueError:

        return np.nan


# ============================================================
# 7. HYPOTHETICAL OPTION CHAIN
# ============================================================

def build_scenario_chain(
    spot,
    strike_window,
    strike_step,
    days_to_expiry,
    volatility,
    risk_free_rate,
    call_oi,
    put_oi,
    lot_size
):

    atm = (
        round(spot / strike_step)
        * strike_step
    )

    strikes = np.arange(
        atm - strike_window,
        atm + strike_window + strike_step,
        strike_step
    )

    T = days_to_expiry / 365

    rows = []

    for strike in strikes:

        for option_type in ["CE", "PE"]:

            metrics = bsm_metrics(
                spot,
                strike,
                T,
                volatility,
                risk_free_rate,
                option_type
            )

            oi = (
                call_oi
                if option_type == "CE"
                else put_oi
            )

            row = {
                "STRIKE": float(strike),
                "TYPE": option_type,
                "OI": float(oi),
                "LOT_SIZE": int(lot_size),
                "IV": volatility,
                "LTP": metrics["PRICE"]
            }

            row.update(metrics)

            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 8. DEALER EXPOSURE SCENARIO
# ============================================================

def calculate_exposures(
    chain,
    spot
):

    result = chain.copy()

    result["DEALER_SIGN"] = np.where(
        result["TYPE"] == "CE",
        1,
        -1
    )

    result["GEX_CR"] = (
        result["DEALER_SIGN"]
        * result["OI"]
        * result["LOT_SIZE"]
        * result["GAMMA"]
        * spot**2
        * 0.01
        / CRORE
    )

    result["DEX_CR"] = (
        result["DEALER_SIGN"]
        * result["OI"]
        * result["LOT_SIZE"]
        * result["DELTA"]
        * spot
        / CRORE
    )

    return result


# ============================================================
# 9. GAMMA FLIP
# ============================================================

def calculate_gamma_flip(
    chain,
    spot,
    T,
    r
):

    def total_gex(test_spot):

        total = 0.0

        for _, row in chain.iterrows():

            gamma = bsm_metrics(
                test_spot,
                row["STRIKE"],
                T,
                row["IV"],
                r,
                row["TYPE"]
            )["GAMMA"]

            total += (
                row["DEALER_SIGN"]
                * row["OI"]
                * row["LOT_SIZE"]
                * gamma
                * test_spot**2
                * 0.01
                / CRORE
            )

        return total

    levels = np.linspace(
        spot * 0.85,
        spot * 1.15,
        101
    )

    values = [
        total_gex(level)
        for level in levels
    ]

    roots = []

    for i in range(len(levels) - 1):

        left = levels[i]
        right = levels[i + 1]

        if values[i] == 0:

            roots.append(left)

        elif values[i] * values[i + 1] < 0:

            roots.append(
                brentq(
                    total_gex,
                    left,
                    right
                )
            )

    if not roots:
        return np.nan

    return min(
        roots,
        key=lambda x: abs(x - spot)
    )


# ============================================================
# 10. SIDEBAR
# ============================================================

st.sidebar.header(
    "⚙️ Engine Controls"
)

period = st.sidebar.selectbox(
    "Historical Data Period",
    [
        "1mo",
        "3mo",
        "6mo",
        "1y",
        "2y",
        "5y"
    ],
    index=3
)

interval = st.sidebar.selectbox(
    "Chart Interval",
    ["1d", "1wk"],
    index=0
)

if st.sidebar.button(
    "🔄 Refresh Market Data"
):

    fetch_nifty_data.clear()

    st.rerun()

st.sidebar.divider()

st.sidebar.header(
    "Options Scenario Controls"
)

strike_window = st.sidebar.slider(
    "Strike Window (± Points)",
    500,
    2000,
    1000,
    100
)

strike_step = st.sidebar.selectbox(
    "Strike Interval",
    [50, 100],
    index=0
)

days_to_expiry = st.sidebar.number_input(
    "Days to Expiry",
    min_value=1,
    max_value=365,
    value=7
)

assumed_iv = st.sidebar.number_input(
    "Assumed Implied Volatility (%)",
    min_value=1.0,
    max_value=200.0,
    value=15.0,
    step=0.5
) / 100

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (%)",
    min_value=0.0,
    max_value=30.0,
    value=6.5,
    step=0.1
) / 100

call_oi = st.sidebar.number_input(
    "Hypothetical Call OI",
    min_value=0,
    value=10000,
    step=1000
)

put_oi = st.sidebar.number_input(
    "Hypothetical Put OI",
    min_value=0,
    value=10000,
    step=1000
)

lot_size = st.sidebar.number_input(
    "Assumed Lot Size",
    min_value=1,
    value=65,
    step=1
)


# ============================================================
# 11. FETCH MARKET DATA
# ============================================================

try:

    market = fetch_nifty_data(
        period,
        interval
    )

    market = calculate_indicators(
        market,
        interval
    )

except Exception as error:

    st.error(
        f"Market Data Error: {error}"
    )

    st.stop()


# ============================================================
# 12. IST MARKET INFORMATION
# ============================================================

latest_market_bar = (
    market.index[-1]
)

latest_trading_date = format_market_date(
    latest_market_bar
)

dashboard_refresh_time = format_ist_datetime(
    current_ist()
)

st.caption(
    f"📅 Latest Available Trading Session: "
    f"{latest_trading_date} (IST)"
)

st.caption(
    f"🕒 Dashboard Refreshed: "
    f"{dashboard_refresh_time}"
)

st.caption(
    "Daily and weekly candles represent trading "
    "periods, not exact last-trade timestamps."
)


# ============================================================
# 13. MARKET SUMMARY
# ============================================================

spot = float(
    market["Close"].iloc[-1]
)

previous_close = (
    float(market["Close"].iloc[-2])
    if len(market) > 1
    else np.nan
)

change = (
    spot - previous_close
    if np.isfinite(previous_close)
    else np.nan
)

change_pct = (
    change / previous_close * 100
    if np.isfinite(previous_close)
    and previous_close != 0
    else np.nan
)

rsi = market["RSI"].iloc[-1]

hv = market["HV20"].iloc[-1]

sma20 = market["SMA20"].iloc[-1]

sma50 = market["SMA50"].iloc[-1]

a, b, c, d = st.columns(4)

a.metric(
    "NIFTY 50",
    f"{spot:,.2f}",
    (
        f"{change:+,.2f} ({change_pct:+.2f}%)"
        if np.isfinite(change_pct)
        else None
    )
)

b.metric(
    "RSI (14)",
    (
        f"{rsi:.2f}"
        if np.isfinite(rsi)
        else "N/A"
    )
)

c.metric(
    "Historical Volatility",
    (
        f"{hv:.2f}%"
        if np.isfinite(hv)
        else "N/A"
    )
)

d.metric(
    "20-Period Moving Average",
    (
        f"{sma20:,.2f}"
        if np.isfinite(sma20)
        else "N/A"
    )
)


# ============================================================
# 14. BUILD OPTIONS SCENARIO
# ============================================================

try:

    chain = build_scenario_chain(
        spot,
        strike_window,
        strike_step,
        days_to_expiry,
        assumed_iv,
        risk_free_rate,
        call_oi,
        put_oi,
        lot_size
    )

    chain = calculate_exposures(
        chain,
        spot
    )

    T = days_to_expiry / 365

    gamma_flip = calculate_gamma_flip(
        chain,
        spot,
        T,
        risk_free_rate
    )

    net_gex = float(
        chain["GEX_CR"].sum()
    )

    net_dex = float(
        chain["DEX_CR"].sum()
    )

except Exception as error:

    st.error(
        f"Options Scenario Error: {error}"
    )

    st.stop()


# ============================================================
# 15. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 NIFTY Dashboard",
    "📊 Technical Analysis",
    "🧮 Option Greeks",
    "⚡ Gamma Exposure",
    "🔄 Gamma Flip & Walls",
    "📝 Market Commentary"
])


# ============================================================
# TAB 1: NIFTY DASHBOARD
# ============================================================

with tab1:

    st.subheader(
        "NIFTY 50 Historical Price Chart"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=market.index,
            open=market["Open"],
            high=market["High"],
            low=market["Low"],
            close=market["Close"],
            name="NIFTY"
        )
    )

    for col, colour in [
        ("SMA20", "#38bdf8"),
        ("SMA50", "#f59e0b"),
        ("SMA200", "#a78bfa")
    ]:

        fig.add_trace(
            go.Scatter(
                x=market.index,
                y=market[col],
                name=col,
                line=dict(
                    color=colour
                )
            )
        )

    fig.update_layout(
        template="plotly_dark",
        height=600,
        title="NIFTY 50 Price and Moving Averages",
        xaxis_rangeslider_visible=False,
        yaxis_title="Index Points"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        "Historical Market Data"
    )

    st.dataframe(
        market.tail(100).sort_index(
            ascending=False
        ),
        use_container_width=True
    )


# ============================================================
# TAB 2: TECHNICAL ANALYSIS
# ============================================================

with tab2:

    st.subheader(
        "Technical Indicators"
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "RSI",
            "MACD",
            "Historical Volatility"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=market.index,
            y=market["RSI"],
            name="RSI"
        ),
        row=1,
        col=1
    )

    fig.add_hline(
        y=70,
        line_dash="dot",
        row=1,
        col=1
    )

    fig.add_hline(
        y=30,
        line_dash="dot",
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=market.index,
            y=market["MACD"],
            name="MACD"
        ),
        row=2,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=market.index,
            y=market["MACD_SIGNAL"],
            name="Signal"
        ),
        row=2,
        col=1
    )

    fig.add_trace(
        go.Bar(
            x=market.index,
            y=market["MACD_HIST"],
            name="MACD Histogram"
        ),
        row=2,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=market.index,
            y=market["HV20"],
            name="Historical Volatility"
        ),
        row=3,
        col=1
    )

    fig.update_layout(
        template="plotly_dark",
        height=800
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# TAB 3: OPTION GREEKS
# ============================================================

with tab3:

    st.subheader(
        "Black-Scholes Option Greeks"
    )

    st.info(
        "These are theoretical option values "
        "using the assumptions in the sidebar. "
        "They are not live NSE option quotes."
    )

    columns = [
        "STRIKE",
        "TYPE",
        "LTP",
        "IV",
        "DELTA",
        "GAMMA",
        "VEGA",
        "THETA",
        "VANNA",
        "CHARM"
    ]

    st.dataframe(
        chain[columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Vega is per one volatility-percentage-point "
        "change. Theta and Charm are expressed "
        "per calendar day."
    )


# ============================================================
# TAB 4: GAMMA EXPOSURE
# ============================================================

with tab4:

    st.subheader(
        "Hypothetical Dealer Gamma Exposure"
    )

    st.warning(
        "GEX and DEX are scenario calculations. "
        "They use assumed open interest and "
        "assumed dealer positions."
    )

    a, b = st.columns(2)

    a.metric(
        "Scenario Net GEX",
        f"{net_gex:,.2f} Cr"
    )

    b.metric(
        "Scenario Net DEX",
        f"{net_dex:,.2f} Cr"
    )

    grouped = (
        chain.groupby("STRIKE")["GEX_CR"]
        .sum()
        .sort_index()
    )

    colours = np.where(
        grouped.values >= 0,
        "#00E676",
        "#FF5252"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=grouped.index,
            y=grouped.values,
            marker_color=colours,
            name="Scenario GEX"
        )
    )

    fig.add_vline(
        x=spot,
        line_dash="dash",
        line_color="#38bdf8"
    )

    fig.update_layout(
        template="plotly_dark",
        title="Scenario Gamma Exposure by Strike",
        xaxis_title="Strike",
        yaxis_title="GEX (₹ Crores per 1% Move)",
        height=550
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# TAB 5: GAMMA FLIP AND WALLS
# ============================================================

with tab5:

    st.subheader(
        "Gamma Flip and Options Market Structure"
    )

    st.warning(
        "These values are hypothetical. "
        "Actual Call Walls, Put Walls and "
        "dealer Gamma Flip require genuine "
        "options open interest and market data."
    )

    if np.isfinite(gamma_flip):

        st.metric(
            "Scenario Gamma Flip",
            f"{gamma_flip:,.2f}"
        )

    else:

        st.metric(
            "Scenario Gamma Flip",
            "Not found"
        )

    st.write(
        "A gamma flip is a modelled underlying "
        "price at which aggregate signed gamma "
        "exposure changes sign."
    )

    st.info(
        "Live Call Wall and Put Wall detection "
        "is paused until an authorised "
        "NIFTY options-data source is available."
    )


# ============================================================
# TAB 6: MARKET COMMENTARY
# ============================================================

with tab6:

    st.subheader(
        "NIFTY 50 Quantitative Market Commentary"
    )

    st.write(
        f"Latest available NIFTY 50 close: "
        f"{spot:,.2f}"
    )

    st.write(
        f"Trading session: "
        f"{latest_trading_date} (IST)"
    )

    if np.isfinite(change_pct):

        st.write(
            f"Change from previous available bar: "
            f"{change_pct:+.2f}%."
        )

    if np.isfinite(rsi):

        if rsi > 70:

            st.warning(
                "RSI is above 70, indicating "
                "strong recent upward momentum "
                "and a conventionally overbought "
                "reading."
            )

        elif rsi < 30:

            st.info(
                "RSI is below 30, indicating "
                "weak recent momentum and a "
                "conventionally oversold reading."
            )

        else:

            st.info(
                "RSI is between 30 and 70."
            )

    if (
        np.isfinite(sma20)
        and np.isfinite(sma50)
    ):

        if spot > sma20 and spot > sma50:

            st.success(
                "NIFTY is above both its "
                "20-period and 50-period "
                "moving averages."
            )

        elif spot < sma20 and spot < sma50:

            st.warning(
                "NIFTY is below both its "
                "20-period and 50-period "
                "moving averages."
            )

        else:

            st.info(
                "NIFTY is trading between its "
                "20-period and 50-period "
                "moving averages."
            )

    macd = market["MACD"].iloc[-1]

    signal = market["MACD_SIGNAL"].iloc[-1]

    if macd > signal:

        st.write(
            "MACD is above its signal line."
        )

    else:

        st.write(
            "MACD is below its signal line."
        )

    if np.isfinite(hv):

        st.write(
            f"Annualised historical volatility "
            f"over the last 20 bars is "
            f"{hv:.2f}%."
        )

    st.divider()

    st.subheader(
        "Options Research Notes"
    )

    st.write(
        "The Black-Scholes-Merton model provides "
        "theoretical option values and Greeks "
        "under the selected assumptions."
    )

    st.write(
        "Gamma Exposure, Delta Exposure, "
        "Vanna, Charm and Gamma Flip can be "
        "examined as scenario sensitivities."
    )

    st.warning(
        "These indicators do not establish "
        "actual dealer inventories, directional "
        "forecasts or trading recommendations."
    )


# ============================================================
# 16. DOWNLOAD DATA
# ============================================================

st.divider()

st.download_button(
    "⬇️ Download NIFTY Historical Data",
    data=market.to_csv().encode("utf-8"),
    file_name="nifty50_historical_data.csv",
    mime="text/csv"
)

st.download_button(
    "⬇️ Download Hypothetical Option Scenario",
    data=chain.to_csv(index=False).encode("utf-8"),
    file_name="nifty50_hypothetical_options.csv",
    mime="text/csv"
)


# ============================================================
# 17. FOOTER
# ============================================================

st.caption(
    "NIFTY 50 Quantitative Trading Engine | "
    "Yahoo Finance via yfinance | "
    "Research Prototype | "
    "All displayed refresh times use IST | "
    "Not Investment Advice"
)
