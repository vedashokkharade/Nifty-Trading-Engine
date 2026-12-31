import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt

from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime
from zoneinfo import ZoneInfo


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIFTY 50 Trading Engine",
    page_icon="📈",
    layout="wide"
)

IST = ZoneInfo("Asia/Kolkata")

BASE_URL = "https://developer.hdfcsec.com/oapi/v1"

RISK_FREE_RATE = 0.065

CRORE = 1e7

plt.style.use("dark_background")


# ============================================================
# API CONFIGURATION
# ============================================================

API_KEY = st.secrets.get("HDFC_API_KEY", "")

ACCESS_TOKEN = st.secrets.get(
    "HDFC_ACCESS_TOKEN", ""
)

SECURITY_MASTER_URL = st.secrets.get(
    "HDFC_SECURITY_MASTER_URL", ""
)


# ============================================================
# INVESTRIGHT API REQUEST
# ============================================================

def fetch_ltp(tokens):

    if not API_KEY or not ACCESS_TOKEN:
        raise ValueError(
            "InvestRight API credentials are missing."
        )

    url = f"{BASE_URL}/fetch-ltp"

    headers = {
        "Authorization": ACCESS_TOKEN,
        "Content-Type": "application/json"
    }

    payload = {
        "data": [
            {
                "exchange": "NSE",
                "token": str(token)
            }
            for token in tokens
        ]
    }

    response = requests.put(
        url,
        params={"api_key": API_KEY},
        headers=headers,
        json=payload,
        timeout=15
    )

    response.raise_for_status()

    result = response.json()

    if not isinstance(result, dict):
        raise ValueError(
            "Unexpected InvestRight API response."
        )

    items = result.get("data", [])

    if not isinstance(items, list):
        raise ValueError(
            "Unexpected quote response structure."
        )

    return {
        str(item["token"]): item
        for item in items
        if isinstance(item, dict)
        and "token" in item
    }


# ============================================================
# SECURITY MASTER
# ============================================================

@st.cache_data(ttl=43200)
def load_security_master(url):

    if not url:
        raise ValueError(
            "HDFC_SECURITY_MASTER_URL is not configured."
        )

    df = pd.read_csv(url, low_memory=False)

    required = [
        "exchange",
        "symbol_name",
        "instrument_segment",
        "security_id",
        "expiry_date",
        "strike_price",
        "option_type",
        "lot_size"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "Security master missing: "
            + ", ".join(missing)
        )

    df = df[
        (df["exchange"] == "NSE")
        & (df["symbol_name"] == "NIFTY")
        & (df["instrument_segment"] == "OPTIDX")
    ].copy()

    df["security_id"] = (
        df["security_id"].astype(str).str.strip()
    )

    df["strike_price"] = pd.to_numeric(
        df["strike_price"],
        errors="coerce"
    )

    df["lot_size"] = pd.to_numeric(
        df["lot_size"],
        errors="coerce"
    )

    df["expiry_date"] = pd.to_datetime(
        df["expiry_date"],
        errors="coerce"
    )

    return df.dropna(
        subset=[
            "strike_price",
            "expiry_date",
            "lot_size"
        ]
    )


# ============================================================
# NIFTY SPOT
# ============================================================

def fetch_nifty_spot():

    # Token retained from your previous implementation.
    # Verify against the current security master.

    quotes = fetch_ltp(["26000"])

    item = quotes.get("26000")

    if not item:
        raise ValueError(
            "NIFTY spot token returned no quote."
        )

    spot = float(item.get("ltp", 0))

    if spot <= 0:
        raise ValueError(
            "Invalid NIFTY spot quote."
        )

    return spot


# ============================================================
# BLACK-SCHOLES-MERTON
# ============================================================

def bsm(S, K, T, sigma, r, option_type):

    if min(S, K, T, sigma) <= 0:
        raise ValueError(
            "Invalid BSM input."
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

    charm = -pdf * dd1_dT

    if option_type == "CE":

        price = (
            S * norm.cdf(d1)
            -
            K * np.exp(-r * T) * norm.cdf(d2)
        )

        delta = norm.cdf(d1)

    else:

        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            -
            S * norm.cdf(-d1)
        )

        delta = norm.cdf(d1) - 1

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "vanna": vanna,
        "charm": charm
    }


# ============================================================
# IMPLIED VOLATILITY SOLVER
# ============================================================

def solve_iv(price, S, K, T, r, option_type):

    if price <= 0:
        return np.nan

    intrinsic = (
        max(S - K, 0)
        if option_type == "CE"
        else max(K - S, 0)
    )

    if price < intrinsic:
        return np.nan

    def objective(vol):

        return (
            bsm(
                S, K, T, vol, r, option_type
            )["price"]
            - price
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
# BUILD LIVE OPTION CHAIN
# ============================================================

def build_option_chain(
    master,
    spot,
    expiry,
    strike_window,
    T,
    r
):

    expiry_rows = master[
        master["expiry_date"].dt.date == expiry.date()
    ].copy()

    atm = round(spot / 50) * 50

    expiry_rows = expiry_rows[
        expiry_rows["strike_price"].between(
            atm - strike_window,
            atm + strike_window
        )
    ]

    if expiry_rows.empty:
        raise ValueError(
            "No contracts found for selected expiry."
        )

    tokens = expiry_rows[
        "security_id"
    ].unique().tolist()

    # Request in batches to avoid oversized payloads.
    # Adjust batch size to your API entitlement.

    quotes = {}

    for start in range(0, len(tokens), 50):

        batch = tokens[start:start + 50]

        quotes.update(fetch_ltp(batch))

    records = []

    for _, contract in expiry_rows.iterrows():

        token = str(contract["security_id"])

        quote = quotes.get(token)

        if quote is None:
            continue

        ltp = pd.to_numeric(
            quote.get("ltp"),
            errors="coerce"
        )

        # OI is used only if the broker response
        # actually supplies it.

        oi = pd.to_numeric(
            quote.get("oi"),
            errors="coerce"
        )

        if not np.isfinite(ltp) or ltp <= 0:
            continue

        option_type = str(
            contract["option_type"]
        ).upper()

        if option_type not in ["CE", "PE"]:
            continue

        strike = float(
            contract["strike_price"]
        )

        iv = solve_iv(
            float(ltp),
            spot,
            strike,
            T,
            r,
            option_type
        )

        if not np.isfinite(iv):
            continue

        records.append({
            "STRIKE": strike,
            "TYPE": option_type,
            "LTP": float(ltp),
            "OI": (
                float(oi)
                if np.isfinite(oi)
                else np.nan
            ),
            "IV": iv,
            "LOT_SIZE": int(
                contract["lot_size"]
            )
        })

    if not records:
        raise ValueError(
            "No valid option quotes returned."
        )

    return pd.DataFrame(records)


# ============================================================
# CALCULATE GREEKS AND EXPOSURES
# ============================================================

def calculate_exposures(
    chain,
    spot,
    T,
    r
):

    result = chain.copy()

    greek_rows = []

    for _, row in result.iterrows():

        metrics = bsm(
            spot,
            row["STRIKE"],
            T,
            row["IV"],
            r,
            row["TYPE"]
        )

        greek_rows.append(metrics)

    for greek in [
        "delta",
        "gamma",
        "vega",
        "vanna",
        "charm"
    ]:

        result[greek.upper()] = [
            metrics[greek]
            for metrics in greek_rows
        ]

    # Hypothetical dealer book:
    # Long calls, short puts.

    result["DEALER_SIGN"] = np.where(
        result["TYPE"] == "CE",
        1,
        -1
    )

    result["GEX_CR"] = (
        result["DEALER_SIGN"]
        * result["OI"]
        * result["GAMMA"]
        * result["LOT_SIZE"]
        * spot**2
        * 0.01
        / CRORE
    )

    result["DEX_CR"] = (
        result["DEALER_SIGN"]
        * result["OI"]
        * result["DELTA"]
        * result["LOT_SIZE"]
        * spot
        / CRORE
    )

    return result


# ============================================================
# GAMMA FLIP
# ============================================================

def calculate_gamma_flip(
    chain,
    spot,
    T,
    r
):

    valid = chain.dropna(
        subset=["OI"]
    )

    if valid.empty:
        return np.nan

    def total_gex(test_spot):

        total = 0

        for _, row in valid.iterrows():

            gamma = bsm(
                test_spot,
                row["STRIKE"],
                T,
                row["IV"],
                r,
                row["TYPE"]
            )["gamma"]

            total += (
                row["DEALER_SIGN"]
                * row["OI"]
                * gamma
                * row["LOT_SIZE"]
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

    roots = []

    for left, right in zip(
        levels[:-1],
        levels[1:]
    ):

        if total_gex(left) * total_gex(right) < 0:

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
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Engine Controls")

strike_window = st.sidebar.slider(
    "Strike Window (± Points)",
    500,
    2000,
    1000,
    100
)

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (%)",
    value=6.5
) / 100

refresh = st.sidebar.button(
    "Refresh InvestRight Data"
)


# ============================================================
# LIVE DASHBOARD
# ============================================================

st.title("📈 NIFTY 50 Trading Engine")

st.caption(
    "Data Source: HDFC Securities InvestRight API"
)

if not API_KEY or not ACCESS_TOKEN:

    st.error(
        "Configure HDFC_API_KEY and "
        "HDFC_ACCESS_TOKEN in Streamlit secrets."
    )

    st.stop()

if not SECURITY_MASTER_URL:

    st.error(
        "Configure HDFC_SECURITY_MASTER_URL "
        "in Streamlit secrets."
    )

    st.stop()


try:

    now = datetime.now(IST)

    master = load_security_master(
        SECURITY_MASTER_URL
    )

    spot = fetch_nifty_spot()

    future_expiries = sorted(
        date
        for date in master["expiry_date"].unique()
        if pd.Timestamp(date).date() >= now.date()
    )

    if not future_expiries:
        raise ValueError(
            "No upcoming NIFTY expiries found."
        )

    expiry = pd.Timestamp(
        future_expiries[0]
    )

    expiry_dt = datetime(
        expiry.year,
        expiry.month,
        expiry.day,
        15,
        30,
        tzinfo=IST
    )

    if now >= expiry_dt:

        if len(future_expiries) < 2:
            raise ValueError(
                "No unexpired contracts available."
            )

        expiry = pd.Timestamp(
            future_expiries[1]
        )

        expiry_dt = datetime(
            expiry.year,
            expiry.month,
            expiry.day,
            15,
            30,
            tzinfo=IST
        )

    T = max(
        (expiry_dt - now).total_seconds()
        / (365.25 * 86400),
        1e-8
    )

    chain = build_option_chain(
        master,
        spot,
        expiry,
        strike_window,
        T,
        risk_free_rate
    )

    chain = calculate_exposures(
        chain,
        spot,
        T,
        risk_free_rate
    )

except Exception as error:

    st.error(
        f"InvestRight data error: {error}"
    )

    st.stop()


# ============================================================
# DISPLAY MARKET DATA
# ============================================================

st.caption(
    f"Expiry: {expiry:%d %b %Y} | "
    f"Updated: {now:%H:%M:%S} IST"
)

a, b, c = st.columns(3)

a.metric(
    "NIFTY Spot",
    f"₹{spot:,.2f}"
)

b.metric(
    "Option Contracts",
    len(chain)
)

c.metric(
    "ATM Strike",
    round(spot / 50) * 50
)


# ============================================================
# OI VALIDATION
# ============================================================

complete_oi = (
    chain["OI"].notna().all()
    and (chain["OI"] >= 0).all()
)

if not complete_oi:

    st.warning(
        "InvestRight quotes did not provide complete "
        "open interest. Greeks and option prices are "
        "available, but aggregate GEX, DEX, walls "
        "and gamma flip cannot be calculated reliably."
    )

else:

    net_gex = chain["GEX_CR"].sum()

    net_dex = chain["DEX_CR"].sum()

    gamma_flip = calculate_gamma_flip(
        chain,
        spot,
        T,
        risk_free_rate
    )

    call_chain = chain[
        chain["TYPE"] == "CE"
    ]

    put_chain = chain[
        chain["TYPE"] == "PE"
    ]

    call_wall = (
        call_chain.loc[
            call_chain["GEX_CR"].abs().idxmax(),
            "STRIKE"
        ]
        if not call_chain.empty
        else np.nan
    )

    put_wall = (
        put_chain.loc[
            put_chain["GEX_CR"].abs().idxmax(),
            "STRIKE"
        ]
        if not put_chain.empty
        else np.nan
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Estimated Net GEX",
        f"₹{net_gex:,.2f} Cr"
    )

    k2.metric(
        "Dealer-Book DEX",
        f"₹{net_dex:,.2f} Cr"
    )

    k3.metric(
        "Call / Put Walls",
        f"{call_wall:.0f} / {put_wall:.0f}"
    )

    k4.metric(
        "Gamma Flip",
        (
            f"{gamma_flip:,.0f}"
            if np.isfinite(gamma_flip)
            else "N/A"
        )
    )


# ============================================================
# LIVE GAMMA CHART
# ============================================================

st.subheader(
    "Dealer Gamma Exposure by Strike"
)

if complete_oi:

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    colors = np.where(
        chain["GEX_CR"] >= 0,
        "#00E676",
        "#FF5252"
    )

    ax.bar(
        chain["STRIKE"],
        chain["GEX_CR"],
        width=20,
        color=colors
    )

    ax.axvline(
        spot,
        color="#40C4FF",
        linestyle="--",
        label="NIFTY Spot"
    )

    ax.set_xlabel(
        "Strike Price"
    )

    ax.set_ylabel(
        "GEX (₹ Crores per 1% Move)"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)

else:

    st.info(
        "Gamma exposure chart requires genuine "
        "open-interest data."
    )


# ============================================================
# LIVE OPTION CHAIN
# ============================================================

st.subheader(
    "InvestRight NIFTY Option Chain"
)

display_columns = [
    "STRIKE",
    "TYPE",
    "LTP",
    "OI",
    "IV",
    "DELTA",
    "GAMMA",
    "VEGA",
    "VANNA",
    "CHARM"
]

st.dataframe(
    chain[display_columns],
    use_container_width=True,
    hide_index=True
)


# ============================================================
# MODEL LIMITATIONS
# ============================================================

st.divider()

st.warning(
    "Dealer positioning is estimated under an assumed "
    "long-call/short-put dealer book. Public option-chain "
    "data does not establish actual dealer inventories. "
    "This application is for quantitative research, "
    "not investment advice."
)
