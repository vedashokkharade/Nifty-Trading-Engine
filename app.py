import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIFTY 50 Trading Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

plt.style.use("dark_background")

IST = ZoneInfo("Asia/Kolkata")
CRORE = 1e7
DEFAULT_RATE = 0.065


# ============================================================
# 2. CUSTOM DASHBOARD STYLE
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #f0f2f6;
    }

    [data-testid="stSidebar"] {
        background-color: #171717;
    }

    [data-testid="stMetric"] {
        background-color: #171b24;
        border: 1px solid #303642;
        border-radius: 10px;
        padding: 12px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }

    div[data-testid="stTabs"] button {
        font-weight: 600;
    }

    h1, h2, h3 {
        color: #f0f2f6;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. MARKET DATA
# ============================================================

@st.cache_data(ttl=60)
def fetch_nifty_spot():

    try:
        data = yf.download(
            "^NSEI",
            period="5d",
            interval="1m",
            progress=False,
            auto_adjust=True
        )

        if data.empty:
            return None

        close = data["Close"]

        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        value = float(close.dropna().iloc[-1])

        if np.isfinite(value) and value > 0:
            return value

    except Exception:
        pass

    return None


@st.cache_data(ttl=3600)
def fetch_historical_nifty():

    try:
        data = yf.download(
            "^NSEI",
            period="5y",
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            return pd.DataFrame()

        close = data["Close"]

        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        return pd.DataFrame({
            "DATE": close.index,
            "CLOSE": close.values
        }).dropna()

    except Exception:
        return pd.DataFrame()


# ============================================================
# 4. BLACK-SCHOLES-MERTON ENGINE
# ============================================================

def bsm_full_metrics(
    S,
    K,
    T,
    sigma,
    option_type="CE",
    r=DEFAULT_RATE
):

    option_type = option_type.upper()

    if S <= 0 or K <= 0:
        raise ValueError("Spot and strike must be positive.")

    if T <= 0 or sigma <= 0:

        intrinsic = (
            max(S - K, 0)
            if option_type == "CE"
            else max(K - S, 0)
        )

        if option_type == "CE":
            delta = float(S > K)
        else:
            delta = -float(S < K)

        return (
            intrinsic,
            delta,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
        )

    sqrt_T = np.sqrt(T)

    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * sqrt_T)

    d2 = d1 - sigma * sqrt_T

    pdf = norm.pdf(d1)

    gamma = pdf / (S * sigma * sqrt_T)

    vega = S * pdf * sqrt_T / 100

    vanna = -pdf * d2 / sigma

    dd1_dT = (
        (r + sigma**2 / 2)
        / (2 * sigma * sqrt_T)
        -
        np.log(S / K)
        / (2 * sigma * T**1.5)
    )

    charm_calendar = -pdf * dd1_dT

    if option_type == "CE":

        price = (
            S * norm.cdf(d1)
            -
            K * np.exp(-r * T) * norm.cdf(d2)
        )

        delta = norm.cdf(d1)

        theta_annual = (
            -S * pdf * sigma / (2 * sqrt_T)
            -
            r * K * np.exp(-r * T) * norm.cdf(d2)
        )

    else:

        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            -
            S * norm.cdf(-d1)
        )

        delta = norm.cdf(d1) - 1

        theta_annual = (
            -S * pdf * sigma / (2 * sqrt_T)
            +
            r * K * np.exp(-r * T) * norm.cdf(-d2)
        )

    theta_daily = theta_annual / 365

    charm_daily = charm_calendar / 365

    return (
        price,
        delta,
        gamma,
        vega,
        theta_daily,
        vanna,
        charm_daily
    )


def bsm_price(
    S,
    K,
    T,
    sigma,
    option_type,
    r
):

    return bsm_full_metrics(
        S, K, T, sigma, option_type, r
    )[0]


# ============================================================
# 5. OPTION CHAIN PROCESSING
# ============================================================

def load_option_chain(uploaded_file):

    uploaded_file.seek(0)

    df = pd.read_csv(uploaded_file)

    df.columns = [
        str(c).strip().upper()
        for c in df.columns
    ]

    required = [
        "STRIKE",
        "CALL_OI",
        "PUT_OI",
        "CALL_IV",
        "PUT_IV"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    optional = [
        "CALL_LTP",
        "PUT_LTP",
        "CALL_CHG_OI",
        "PUT_CHG_OI"
    ]

    for col in required + [
        c for c in optional
        if c in df.columns
    ]:

        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(
                ",", "", regex=False
            ),
            errors="coerce"
        )

    df = df.dropna(subset=required)

    df = df[
        (df["STRIKE"] > 0)
        & (df["CALL_OI"] >= 0)
        & (df["PUT_OI"] >= 0)
        & (df["CALL_IV"] > 0)
        & (df["PUT_IV"] > 0)
    ].copy()

    if df.empty:
        raise ValueError("No valid option-chain rows.")

    if df["STRIKE"].duplicated().any():
        raise ValueError(
            "Duplicate strikes detected. "
            "Upload one expiry at a time."
        )

    for col in optional:

        if col not in df.columns:
            df[col] = 0.0

    return df.sort_values("STRIKE").reset_index(drop=True)


# ============================================================
# 6. SYNTHETIC DEMONSTRATION CHAIN
# ============================================================

def generate_demo_chain(spot, T, r):

    rng = np.random.default_rng(42)

    atm = round(spot / 50) * 50

    strikes = np.arange(
        atm - 1000,
        atm + 1050,
        50
    )

    n = len(strikes)

    call_oi = np.where(
        strikes >= atm,
        rng.integers(40000, 180000, n),
        rng.integers(5000, 35000, n)
    )

    put_oi = np.where(
        strikes <= atm,
        rng.integers(40000, 190000, n),
        rng.integers(5000, 35000, n)
    )

    m = (strikes - spot) / spot

    call_iv = np.clip(
        14.5 - 25 * m + 80 * m**2,
        9,
        45
    )

    put_iv = np.clip(
        14.8 - 30 * m + 90 * m**2,
        9,
        48
    )

    call_ltp = [
        bsm_price(
            spot, k, T, iv / 100, "CE", r
        )
        for k, iv in zip(strikes, call_iv)
    ]

    put_ltp = [
        bsm_price(
            spot, k, T, iv / 100, "PE", r
        )
        for k, iv in zip(strikes, put_iv)
    ]

    return pd.DataFrame({

        "STRIKE": strikes,

        "CALL_OI": call_oi,

        "PUT_OI": put_oi,

        "CALL_CHG_OI": rng.integers(
            -15000, 35000, n
        ),

        "PUT_CHG_OI": rng.integers(
            -15000, 35000, n
        ),

        "CALL_IV": call_iv,

        "PUT_IV": put_iv,

        "CALL_LTP": call_ltp,

        "PUT_LTP": put_ltp

    })


# ============================================================
# 7. DEALER EXPOSURE CALCULATIONS
# ============================================================

def calculate_exposures(
    chain,
    spot,
    T,
    r,
    lot_size
):

    df = chain.copy()

    for side, sign in [
        ("CALL", 1),
        ("PUT", -1)
    ]:

        metrics = []

        for _, row in df.iterrows():

            result = bsm_full_metrics(
                spot,
                float(row["STRIKE"]),
                T,
                float(row[f"{side}_IV"]) / 100,
                "CE" if side == "CALL" else "PE",
                r
            )

            metrics.append(result)

        df[f"{side}_DELTA"] = [
            x[1] for x in metrics
        ]

        df[f"{side}_GAMMA"] = [
            x[2] for x in metrics
        ]

        df[f"{side}_VEGA"] = [
            x[3] for x in metrics
        ]

        df[f"{side}_THETA"] = [
            x[4] for x in metrics
        ]

        df[f"{side}_VANNA"] = [
            x[5] for x in metrics
        ]

        df[f"{side}_CHARM"] = [
            x[6] for x in metrics
        ]

        df[f"{side}_GEX_CR"] = (
            sign
            * df[f"{side}_OI"]
            * df[f"{side}_GAMMA"]
            * spot**2
            * 0.01
            * lot_size
            / CRORE
        )

        df[f"{side}_DEX_CR"] = (
            sign
            * df[f"{side}_OI"]
            * df[f"{side}_DELTA"]
            * spot
            * lot_size
            / CRORE
        )

    df["NET_GEX_CR"] = (
        df["CALL_GEX_CR"]
        + df["PUT_GEX_CR"]
    )

    df["NET_DEX_CR"] = (
        df["CALL_DEX_CR"]
        + df["PUT_DEX_CR"]
    )

    return df


# ============================================================
# 8. VANNA AND CHARM HEDGE ADJUSTMENTS
# ============================================================

def calculate_hedge_adjustment(
    chain,
    spot,
    T,
    r,
    lot_size,
    iv_change_pp=0,
    elapsed_days=0
):

    new_T = max(
        T - elapsed_days / 365.25,
        1e-8
    )

    hedge_change = 0.0

    for _, row in chain.iterrows():

        for side, sign in [
            ("CALL", 1),
            ("PUT", -1)
        ]:

            old_iv = (
                float(row[f"{side}_IV"]) / 100
            )

            new_iv = max(
                0.0001,
                old_iv + iv_change_pp / 100
            )

            option_type = (
                "CE" if side == "CALL" else "PE"
            )

            old_delta = bsm_full_metrics(
                spot,
                row["STRIKE"],
                T,
                old_iv,
                option_type,
                r
            )[1]

            new_delta = bsm_full_metrics(
                spot,
                row["STRIKE"],
                new_T,
                new_iv,
                option_type,
                r
            )[1]

            option_delta_change = (
                sign
                * row[f"{side}_OI"]
                * lot_size
                * (new_delta - old_delta)
            )

            hedge_change -= option_delta_change

    return hedge_change * spot / CRORE


# ============================================================
# 9. AGGREGATE GAMMA FLIP
# ============================================================

def calculate_gamma_flip(
    chain,
    spot,
    T,
    r,
    lot_size
):

    test_spots = np.linspace(
        spot * 0.85,
        spot * 1.15,
        121
    )

    def total_gex(test_spot):

        result = calculate_exposures(
            chain,
            test_spot,
            T,
            r,
            lot_size
        )

        return result["NET_GEX_CR"].sum()

    values = [
        total_gex(s)
        for s in test_spots
    ]

    roots = []

    for i in range(len(test_spots) - 1):

        if values[i] * values[i + 1] < 0:

            root = brentq(
                total_gex,
                test_spots[i],
                test_spots[i + 1]
            )

            roots.append(root)

    if not roots:
        return np.nan

    return min(
        roots,
        key=lambda x: abs(x - spot)
    )


# ============================================================
# 10. SIDEBAR CONTROLS
# ============================================================

st.sidebar.header("⚙️ Engine Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload Cleaned NSE Option Chain CSV",
    type=["csv"]
)

demo_mode = st.sidebar.checkbox(
    "Use Synthetic Demonstration Chain",
    value=False
)

market_spot = fetch_nifty_spot()

if market_spot is None:

    st.sidebar.warning(
        "Yahoo Finance spot unavailable. "
        "Enter and verify the underlying spot manually."
    )

spot = st.sidebar.number_input(
    "NIFTY Spot",
    min_value=1.0,
    value=float(
        market_spot
        if market_spot is not None
        else 25250.0
    ),
    step=10.0
)

strike_window = st.sidebar.slider(
    "Strike Window (± Points)",
    500,
    2000,
    1000,
    step=100
)

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (%)",
    value=6.5,
    step=0.1
) / 100

lot_size = st.sidebar.number_input(
    "Contract Lot Size",
    min_value=1,
    value=65,
    step=1
)

days_to_expiry = st.sidebar.number_input(
    "Calendar Days to Expiry",
    min_value=0.01,
    value=3.0,
    step=0.5
)

T = days_to_expiry / 365.25


# ============================================================
# 11. LOAD OPTION CHAIN
# ============================================================

if uploaded_file is not None:

    try:

        chain = load_option_chain(
            uploaded_file
        )

        data_source = "Uploaded NSE Option Chain"

    except Exception as error:

        st.error(str(error))
        st.stop()

elif demo_mode:

    chain = generate_demo_chain(
        spot,
        T,
        risk_free_rate
    )

    data_source = "SYNTHETIC DEMONSTRATION DATA"

else:

    st.info(
        "Upload a cleaned option-chain CSV or "
        "enable synthetic demonstration mode."
    )

    st.stop()


# ============================================================
# 12. CALCULATE METRICS
# ============================================================

chain = calculate_exposures(
    chain,
    spot,
    T,
    risk_free_rate,
    lot_size
)

net_gex = float(
    chain["NET_GEX_CR"].sum()
)

net_dex = float(
    chain["NET_DEX_CR"].sum()
)

pcr = (
    chain["PUT_OI"].sum()
    / max(chain["CALL_OI"].sum(), 1)
)

atm_index = (
    chain["STRIKE"] - spot
).abs().idxmin()

atm_row = chain.loc[atm_index]

atm_strike = float(
    atm_row["STRIKE"]
)

atm_iv = (
    atm_row["CALL_IV"]
    + atm_row["PUT_IV"]
) / 2

call_wall = float(
    chain.loc[
        chain["CALL_GEX_CR"].abs().idxmax(),
        "STRIKE"
    ]
)

put_wall = float(
    chain.loc[
        chain["PUT_GEX_CR"].abs().idxmax(),
        "STRIKE"
    ]
)

gamma_flip = calculate_gamma_flip(
    chain,
    spot,
    T,
    risk_free_rate,
    lot_size
)

vanna_flow = calculate_hedge_adjustment(
    chain,
    spot,
    T,
    risk_free_rate,
    lot_size,
    iv_change_pp=-1
)

charm_flow = calculate_hedge_adjustment(
    chain,
    spot,
    T,
    risk_free_rate,
    lot_size,
    elapsed_days=min(
        1,
        days_to_expiry * 0.99
    )
)


# ============================================================
# 13. MAIN DASHBOARD
# ============================================================

st.title("📈 NIFTY 50 Trading Engine")

st.caption(
    f"Data Source: {data_source} | "
    f"Spot: ₹{spot:,.2f} | "
    f"DTE: {days_to_expiry:.2f} | "
    f"Updated: {datetime.now(IST):%H:%M:%S} IST"
)

if demo_mode and uploaded_file is None:

    st.error(
        "DEMONSTRATION MODE: Open interest, "
        "implied volatility and option prices are "
        "synthetic. Results are not current "
        "market observations."
    )

st.warning(
    "Dealer exposures assume long-call and short-put "
    "dealer positions. Actual dealer inventories "
    "are not observable from open interest alone."
)

c1, c2, c3, c4, c5, c6 = st.columns(6)

c1.metric(
    "NIFTY Spot",
    f"₹{spot:,.2f}",
    f"ATM: {atm_strike:.0f}"
)

c2.metric(
    "Net Dealer GEX",
    f"₹{net_gex:,.2f} Cr",
    "Positive Gamma"
    if net_gex > 0
    else "Negative Gamma"
)

c3.metric(
    "Dealer DEX",
    f"₹{net_dex:,.2f} Cr",
    f"PCR: {pcr:.2f}"
)

c4.metric(
    "Vanna: IV -1pp",
    f"₹{vanna_flow:+,.2f} Cr",
    "Hedge Adjustment"
)

c5.metric(
    "Charm: 1D",
    f"₹{charm_flow:+,.2f} Cr",
    "Hedge Adjustment"
)

c6.metric(
    "Call / Put Walls",
    f"{call_wall:.0f} / {put_wall:.0f}",
    (
        f"Flip: {gamma_flip:.0f}"
        if np.isfinite(gamma_flip)
        else "Flip: N/A"
    )
)

st.divider()


# ============================================================
# 14. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "Dealer Gamma Exposure (GEX)",

    "Theta Erosion & Expiry Simulator",

    "Theta vs. IV-Crush Crossover",

    "Vanna & Charm Dealer Flows",

    "Volatility Cone & OI Heatmap"

])

window = chain[
    (chain["STRIKE"] >= spot - strike_window)
    &
    (chain["STRIKE"] <= spot + strike_window)
].copy()

strike_list = sorted(
    chain["STRIKE"].unique().tolist()
)

default_index = int(
    np.argmin(
        np.abs(
            np.array(strike_list) - spot
        )
    )
)


# ============================================================
# TAB 1: GAMMA EXPOSURE
# ============================================================

with tab1:

    st.subheader(
        "Dealer Gamma Exposure by Strike"
    )

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True
    )

    fig.patch.set_facecolor("#0e1117")

    width = 20

    ax1.bar(
        window["STRIKE"] - 10,
        window["CALL_GEX_CR"],
        width=width,
        color="#00E676",
        label="Call Gamma"
    )

    ax1.bar(
        window["STRIKE"] + 10,
        window["PUT_GEX_CR"],
        width=width,
        color="#FF5252",
        label="Put Gamma"
    )

    ax1.axvline(
        spot,
        color="#40C4FF",
        linestyle="--",
        label="Spot"
    )

    ax1.axvline(
        call_wall,
        color="#00E676",
        linestyle=":",
        label="Call Wall"
    )

    ax1.axvline(
        put_wall,
        color="#FF4081",
        linestyle=":",
        label="Put Wall"
    )

    ax1.set_ylabel(
        "GEX (₹ Cr / 1% Move)"
    )

    ax1.legend()

    ax1.grid(alpha=0.2)

    ax2.plot(
        window["STRIKE"],
        window["NET_GEX_CR"],
        color="#82B1FF",
        marker="o",
        label="Net GEX"
    )

    ax2.axhline(
        0,
        color="grey"
    )

    ax2.axvline(
        spot,
        color="#40C4FF",
        linestyle="--"
    )

    ax2.fill_between(
        window["STRIKE"],
        window["NET_GEX_CR"],
        0,
        where=window["NET_GEX_CR"] >= 0,
        color="#00E676",
        alpha=0.2
    )

    ax2.fill_between(
        window["STRIKE"],
        window["NET_GEX_CR"],
        0,
        where=window["NET_GEX_CR"] < 0,
        color="#FF5252",
        alpha=0.2
    )

    ax2.set_xlabel("Strike Price")

    ax2.set_ylabel("Net GEX (₹ Cr)")

    ax2.grid(alpha=0.2)

    ax2.legend()

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown(
        "### Option Chain & Dealer Exposure"
    )

    display_columns = [
        "STRIKE",
        "CALL_LTP",
        "PUT_LTP",
        "CALL_IV",
        "PUT_IV",
        "CALL_OI",
        "PUT_OI",
        "CALL_DELTA",
        "PUT_DELTA",
        "CALL_GAMMA",
        "PUT_GAMMA",
        "NET_GEX_CR",
        "NET_DEX_CR"
    ]

    st.dataframe(
        window[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Analysed Option Chain",
        data=chain.to_csv(index=False),
        file_name="nifty_analysed_chain.csv",
        mime="text/csv"
    )


# ============================================================
# TAB 2: THETA EROSION & EXPIRY SIMULATOR
# ============================================================

with tab2:

    st.subheader(
        "Theta Erosion & Expiry Payoff Simulator"
    )

    a, b, c, d = st.columns(4)

    selected_strike = a.selectbox(
        "Strike",
        strike_list,
        index=default_index,
        key="theta_strike"
    )

    option_type = b.selectbox(
        "Option Type",
        ["CE", "PE"],
        key="theta_type"
    )

    row = chain[
        chain["STRIKE"] == selected_strike
    ].iloc[0]

    default_iv = float(
        row["CALL_IV"]
        if option_type == "CE"
        else row["PUT_IV"]
    )

    default_premium = float(
        row["CALL_LTP"]
        if option_type == "CE"
        else row["PUT_LTP"]
    )

    if default_premium <= 0:

        default_premium = bsm_price(
            spot,
            selected_strike,
            T,
            default_iv / 100,
            option_type,
            risk_free_rate
        )

    premium = c.number_input(
        "Entry Premium (₹)",
        min_value=0.01,
        value=max(0.01, default_premium),
        key="theta_premium"
    )

    sim_iv = d.number_input(
        "IV (%)",
        min_value=0.1,
        value=max(0.1, default_iv),
        key="theta_iv"
    )

    metrics = bsm_full_metrics(
        spot,
        selected_strike,
        T,
        sim_iv / 100,
        option_type,
        risk_free_rate
    )

    fair_value = metrics[0]
    delta = metrics[1]
    gamma = metrics[2]
    theta = metrics[4]

    intrinsic = (
        max(spot - selected_strike, 0)
        if option_type == "CE"
        else max(selected_strike - spot, 0)
    )

    extrinsic = max(
        premium - intrinsic,
        0
    )

    breakeven = (
        selected_strike + premium
        if option_type == "CE"
        else selected_strike - premium
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Extrinsic Value",
        f"₹{extrinsic:.2f}"
    )

    m2.metric(
        "Daily Theta",
        f"₹{theta:.2f}"
    )

    m3.metric(
        "Delta / Gamma",
        f"{delta:.3f}",
        f"Gamma: {gamma:.5f}"
    )

    m4.metric(
        "Expiry Breakeven",
        f"{breakeven:,.2f}"
    )

    fractions = np.linspace(
        0,
        0.99,
        30
    )

    remaining_prices = []

    for frac in fractions:

        remaining_T = max(
            T * (1 - frac),
            1e-8
        )

        price = bsm_price(
            spot,
            selected_strike,
            remaining_T,
            sim_iv / 100,
            option_type,
            risk_free_rate
        )

        remaining_prices.append(price)

    expiry_spots = np.linspace(
        spot - 500,
        spot + 500,
        100
    )

    if option_type == "CE":

        payoff = np.maximum(
            expiry_spots - selected_strike,
            0
        ) - premium

    else:

        payoff = np.maximum(
            selected_strike - expiry_spots,
            0
        ) - premium

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    ax1.plot(
        fractions * 100,
        remaining_prices,
        color="#40C4FF",
        linewidth=2
    )

    ax1.set_title(
        "BSM Premium Decay"
    )

    ax1.set_xlabel(
        "Time Elapsed (%)"
    )

    ax1.set_ylabel(
        "Option Premium (₹)"
    )

    ax1.grid(alpha=0.2)

    ax2.plot(
        expiry_spots,
        payoff,
        color="#82B1FF",
        linewidth=2
    )

    ax2.axhline(
        0,
        color="grey"
    )

    ax2.axvline(
        spot,
        color="#40C4FF",
        linestyle="--"
    )

    ax2.set_title(
        "Expiry Payoff"
    )

    ax2.set_xlabel(
        "NIFTY at Expiry"
    )

    ax2.set_ylabel(
        "PnL per Index Unit (₹)"
    )

    ax2.grid(alpha=0.2)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "The simulator holds spot and implied "
        "volatility constant for the time-decay "
        "trajectory. Actual option prices may differ."
    )


# ============================================================
# TAB 3: THETA VS IV-CRUSH
# ============================================================

with tab3:

    st.subheader(
        "Theta vs. IV-Crush Crossover"
    )

    a, b, c, d = st.columns(4)

    xo_strike = a.selectbox(
        "Strike",
        strike_list,
        index=default_index,
        key="xo_strike"
    )

    xo_type = b.selectbox(
        "Option Type",
        ["CE", "PE"],
        key="xo_type"
    )

    xo_row = chain[
        chain["STRIKE"] == xo_strike
    ].iloc[0]

    initial_iv = c.number_input(
        "Initial IV (%)",
        min_value=1.0,
        value=float(
            xo_row["CALL_IV"]
            if xo_type == "CE"
            else xo_row["PUT_IV"]
        ),
        key="xo_iv"
    )

    max_crush = d.slider(
        "Maximum IV Crush (pp)",
        1.0,
        12.0,
        6.0,
        0.5
    )

    initial_sigma = initial_iv / 100

    initial_price = bsm_price(
        spot,
        xo_strike,
        T,
        initial_sigma,
        xo_type,
        risk_free_rate
    )

    time_fractions = np.linspace(
        0.01,
        0.92,
        60
    )

    iv_drops = np.linspace(
        0,
        min(max_crush, initial_iv * 0.85),
        60
    )

    theta_loss = np.zeros(
        (len(iv_drops), len(time_fractions))
    )

    iv_loss = np.zeros_like(theta_loss)

    combined_prices = np.zeros_like(theta_loss)

    for i, iv_drop in enumerate(iv_drops):

        for j, frac in enumerate(time_fractions):

            remaining_T = max(
                T * (1 - frac),
                1e-8
            )

            time_only_price = bsm_price(
                spot,
                xo_strike,
                remaining_T,
                initial_sigma,
                xo_type,
                risk_free_rate
            )

            shocked_sigma = max(
                0.0001,
                initial_sigma - iv_drop / 100
            )

            combined_price = bsm_price(
                spot,
                xo_strike,
                remaining_T,
                shocked_sigma,
                xo_type,
                risk_free_rate
            )

            theta_loss[i, j] = (
                initial_price - time_only_price
            )

            iv_loss[i, j] = (
                time_only_price - combined_price
            )

            combined_prices[i, j] = combined_price

    dominance = iv_loss - theta_loss

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15, 5)
    )

    X, Y = np.meshgrid(
        time_fractions * 100,
        iv_drops
    )

    contour = ax1.contourf(
        X,
        Y,
        dominance,
        levels=30,
        cmap="RdBu_r"
    )

    fig.colorbar(
        contour,
        ax=ax1,
        label="IV Loss - Theta Loss (₹)"
    )

    if dominance.min() <= 0 <= dominance.max():

        ax1.contour(
            X,
            Y,
            dominance,
            levels=[0],
            colors=["yellow"],
            linewidths=2
        )

    ax1.set_title(
        "Theta vs IV-Crush Dominance"
    )

    ax1.set_xlabel(
        "Time Elapsed (%)"
    )

    ax1.set_ylabel(
        "IV Decline (Percentage Points)"
    )

    selected_indices = [
        0,
        len(iv_drops) // 3,
        2 * len(iv_drops) // 3,
        -1
    ]

    for idx in selected_indices:

        ax2.plot(
            time_fractions * 100,
            combined_prices[idx],
            label=f"IV -{iv_drops[idx]:.1f}pp"
        )

    ax2.set_title(
        "Option Premium Under IV Scenarios"
    )

    ax2.set_xlabel(
        "Time Elapsed (%)"
    )

    ax2.set_ylabel(
        "Remaining Premium (₹)"
    )

    ax2.legend()

    ax2.grid(alpha=0.2)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "These are theoretical BSM scenarios, "
        "not forecasts of intraday implied volatility."
    )


# ============================================================
# TAB 4: VANNA & CHARM
# ============================================================

with tab4:

    st.subheader(
        "Vanna & Charm Dealer Hedge Scenarios"
    )

    st.markdown(
        "### Strike-Level Hedge Adjustments"
    )

    vanna_rows = []
    charm_rows = []

    for _, row in window.iterrows():

        single_row = pd.DataFrame([row])

        vanna_value = calculate_hedge_adjustment(
            single_row,
            spot,
            T,
            risk_free_rate,
            lot_size,
            iv_change_pp=-1
        )

        charm_value = calculate_hedge_adjustment(
            single_row,
            spot,
            T,
            risk_free_rate,
            lot_size,
            elapsed_days=min(
                1,
                days_to_expiry * 0.99
            )
        )

        vanna_rows.append(vanna_value)
        charm_rows.append(charm_value)

    vc_df = window.copy()

    vc_df["VANNA_HEDGE_CR"] = vanna_rows
    vc_df["CHARM_HEDGE_CR"] = charm_rows

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True
    )

    ax1.bar(
        vc_df["STRIKE"],
        vc_df["VANNA_HEDGE_CR"],
        width=30,
        color=np.where(
            vc_df["VANNA_HEDGE_CR"] >= 0,
            "#00E676",
            "#FF5252"
        )
    )

    ax1.axhline(
        0,
        color="grey"
    )

    ax1.axvline(
        spot,
        color="#40C4FF",
        linestyle="--"
    )

    ax1.set_title(
        "Estimated Hedge Adjustment: IV -1pp"
    )

    ax1.set_ylabel(
        "₹ Crore Notional"
    )

    ax1.grid(alpha=0.2)

    ax2.bar(
        vc_df["STRIKE"],
        vc_df["CHARM_HEDGE_CR"],
        width=30,
        color=np.where(
            vc_df["CHARM_HEDGE_CR"] >= 0,
            "#40C4FF",
            "#FFAB40"
        )
    )

    ax2.axhline(
        0,
        color="grey"
    )

    ax2.axvline(
        spot,
        color="#40C4FF",
        linestyle="--"
    )

    ax2.set_title(
        "Estimated Hedge Adjustment: Time Passage"
    )

    ax2.set_xlabel(
        "Strike Price"
    )

    ax2.set_ylabel(
        "₹ Crore Notional"
    )

    ax2.grid(alpha=0.2)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.dataframe(
        vc_df[
            [
                "STRIKE",
                "CALL_OI",
                "PUT_OI",
                "CALL_VANNA",
                "PUT_VANNA",
                "CALL_CHARM",
                "PUT_CHARM",
                "VANNA_HEDGE_CR",
                "CHARM_HEDGE_CR"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Vanna and Charm outputs represent changes "
        "in hypothetical hedge notional. They are "
        "not observed dealer purchases or sales."
    )


# ============================================================
# TAB 5: VOLATILITY CONE & OI HEATMAP
# ============================================================

with tab5:

    st.subheader(
        "NIFTY Volatility Cone & OI Heatmap"
    )

    hist = fetch_historical_nifty()

    left, right = st.columns([1.15, 1])

    with left:

        st.markdown(
            "### Five-Year Realised Volatility Cone"
        )

        if not hist.empty and len(hist) > 65:

            hist = hist.copy()

            hist["RET"] = np.log(
                hist["CLOSE"]
                / hist["CLOSE"].shift(1)
            )

            periods = [
                5, 10, 20, 30, 60
            ]

            cone_rows = []

            for p in periods:

                rv = (
                    hist["RET"]
                    .rolling(p)
                    .std()
                    * np.sqrt(252)
                    * 100
                ).dropna()

                cone_rows.append({

                    "Tenor": p,

                    "Min": rv.min(),

                    "Q25": rv.quantile(0.25),

                    "Median": rv.median(),

                    "Q75": rv.quantile(0.75),

                    "Max": rv.max()

                })

            cone = pd.DataFrame(cone_rows)

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            ax.fill_between(
                cone["Tenor"],
                cone["Min"],
                cone["Max"],
                color="#546E7A",
                alpha=0.2,
                label="Historical Min-Max"
            )

            ax.fill_between(
                cone["Tenor"],
                cone["Q25"],
                cone["Q75"],
                color="#40C4FF",
                alpha=0.35,
                label="25th-75th Percentile"
            )

            ax.plot(
                cone["Tenor"],
                cone["Median"],
                color="#00E676",
                marker="o",
                label="Median RV"
            )

            ax.axhline(
                atm_iv,
                color="#FF5252",
                linestyle="--",
                label=f"ATM IV: {atm_iv:.2f}%"
            )

            ax.set_xlabel(
                "Lookback (Trading Days)"
            )

            ax.set_ylabel(
                "Annualised Volatility (%)"
            )

            ax.legend()

            ax.grid(alpha=0.2)

            st.pyplot(fig)

            plt.close(fig)

            st.dataframe(
                cone,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Historical NIFTY data unavailable."
            )

    with right:

        st.markdown(
            "### Open Interest Change Heatmap"
        )

        heatmap_data = window[
            [
                "STRIKE",
                "CALL_CHG_OI",
                "PUT_CHG_OI"
            ]
        ].copy()

        heatmap_data["STRIKE"] = (
            heatmap_data["STRIKE"].astype(int)
        )

        heatmap_data = (
            heatmap_data
            .set_index("STRIKE")
            .sort_index(ascending=False)
        )

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        sns.heatmap(
            heatmap_data,
            cmap="RdYlGn",
            center=0,
            annot=True,
            fmt=",.0f",
            ax=ax
        )

        ax.set_title(
            "Call / Put OI Change by Strike"
        )

        st.pyplot(fig)

        plt.close(fig)

        a, b = st.columns(2)

        with a:

            st.markdown(
                "**Top Call OI Concentrations**"
            )

            st.dataframe(
                chain.nlargest(
                    5,
                    "CALL_OI"
                )[
                    ["STRIKE", "CALL_OI"]
                ],
                hide_index=True
            )

        with b:

            st.markdown(
                "**Top Put OI Concentrations**"
            )

            st.dataframe(
                chain.nlargest(
                    5,
                    "PUT_OI"
                )[
                    ["STRIKE", "PUT_OI"]
                ],
                hide_index=True
            )

st.divider()

st.caption(
    "NIFTY 50 Trading Engine | Quantitative Options "
    "Research Prototype | Model outputs depend on "
    "data quality and assumed dealer positioning. "
    "Not investment advice."
)
