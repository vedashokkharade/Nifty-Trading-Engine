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
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIFTY 50 Trading Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

IST = ZoneInfo("Asia/Kolkata")

BASE_URL = "https://developer.hdfcsec.com/oapi/v1"

CRORE = 1e7

plt.style.use("dark_background")


# ============================================================
# 2. STREAMLIT SECRETS
# ============================================================

API_KEY = str(
    st.secrets.get("HDFC_API_KEY", "")
).strip()

ACCESS_TOKEN = str(
    st.secrets.get("HDFC_ACCESS_TOKEN", "")
).strip()

API_SECRET = str(
    st.secrets.get("HDFC_API_SECRET", "")
).strip()

NIFTY_SPOT_TOKEN = str(
    st.secrets.get("HDFC_NIFTY_SPOT_TOKEN", "")
).strip()


# ============================================================
# 3. SECURITY MASTER
# ============================================================

@st.cache_data(ttl=43200)
def load_security_master():

    df = pd.read_csv(
        "ir-security-master.csv",
        low_memory=False,
        dtype={"security_id": str}
    )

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
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Security Master missing columns: "
            + ", ".join(missing)
        )

    for col in [
        "exchange",
        "symbol_name",
        "instrument_segment",
        "option_type"
    ]:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.upper()
        )

    df = df[
        (df["exchange"] == "NSE")
        & (df["symbol_name"] == "NIFTY")
        & (df["instrument_segment"] == "OPTIDX")
    ].copy()

    df["security_id"] = (
        df["security_id"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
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
        format="%d/%m/%y",
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "strike_price",
            "expiry_date",
            "lot_size"
        ]
    )

    if df.empty:
        raise ValueError(
            "No NIFTY OPTIDX contracts found "
            "in the security master."
        )

    return df


# ============================================================
# 4. INVESTRIGHT ERROR HANDLING
# ============================================================

def extract_api_error(response):

    try:
        result = response.json()
    except ValueError:
        return "InvestRight returned a non-JSON error."

    if not isinstance(result, dict):
        return "Unexpected InvestRight error response."

    meta = result.get("meta", {})

    if not isinstance(meta, dict):
        meta = {}

    message = (
        meta.get("statusMsg")
        or result.get("displayMessage")
        or result.get("message")
        or result.get("error")
    )

    if message:
        return str(message)

    return "No additional error details provided."


# ============================================================
# 5. INVESTRIGHT API CONNECTION
# ============================================================

def fetch_ltp(tokens, exchange="NSE"):

    if not API_KEY or not ACCESS_TOKEN:
        raise ValueError(
            "HDFC_API_KEY or HDFC_ACCESS_TOKEN "
            "is missing from Streamlit Secrets."
        )

    url = f"{BASE_URL}/fetch-ltp"

    headers = {
        "Authorization": ACCESS_TOKEN,
        "Content-Type": "application/json",
        "User-Agent": (
            "Mozilla/5.0 "
            "(Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 "
            "(KHTML, like Gecko) "
            "Chrome/123.0.0.0 Safari/537.36"
        )
    }

    payload = {
        "data": [
            {
                "exchange": exchange,
                "token": str(token)
            }
            for token in tokens
        ]
    }

    try:

        response = requests.put(
            url,
            params={"api_key": API_KEY},
            headers=headers,
            json=payload,
            timeout=20
        )

    except requests.exceptions.RequestException:

        raise ValueError(
            "Could not connect to InvestRight. "
            "Check the network connection "
            "and try again."
        )

    if not response.ok:

        error_message = extract_api_error(response)

        raise ValueError(
            f"InvestRight HTTP {response.status_code}: "
            f"{error_message}"
        )

    try:

        result = response.json()

    except ValueError:

        raise ValueError(
            "InvestRight returned invalid JSON."
        )

    if not isinstance(result, dict):

        raise ValueError(
            "Unexpected InvestRight response structure."
        )

    meta = result.get("meta", {})

    if not isinstance(meta, dict):
        meta = {}

    status_code = meta.get("statusCode")

    if status_code is not None and status_code != "OK":

        raise ValueError(
            "InvestRight API status: "
            + str(status_code)
            + " | Message: "
            + str(meta.get("statusMsg", "Unknown"))
        )

    items = result.get("data", [])

    if not isinstance(items, list):

        raise ValueError(
            "Unexpected market-data format."
        )

    if not items:

        raise ValueError(
            "InvestRight returned an empty market-data list. "
            f"Exchange: {exchange}. "
            f"Requested token count: {len(tokens)}."
        )

    quotes = {}

    for item in items:

        if not isinstance(item, dict):
            continue

        token = item.get("token")

        if token is None:
            continue

        quotes[str(token)] = item

    return quotes


# ============================================================
# 6. NIFTY SPOT
# ============================================================

def fetch_nifty_spot():

    if not NIFTY_SPOT_TOKEN:

        raise ValueError(
            "HDFC_NIFTY_SPOT_TOKEN is missing "
            "from Streamlit Secrets."
        )

    quotes = fetch_ltp(
        [NIFTY_SPOT_TOKEN],
        exchange="NSE"
    )

    item = quotes.get(NIFTY_SPOT_TOKEN)

    if item is None:

        raise ValueError(
            "NIFTY spot quote unavailable. "
            f"Requested token: {NIFTY_SPOT_TOKEN}. "
            f"Returned tokens: {list(quotes.keys())}"
        )

    spot = pd.to_numeric(
        item.get("ltp"),
        errors="coerce"
    )

    if not np.isfinite(spot) or spot <= 0:

        raise ValueError(
            "Invalid NIFTY spot price returned."
        )

    return float(spot)


# ============================================================
# 7. BLACK-SCHOLES-MERTON ENGINE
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

    gamma = pdf / (
        S * sigma * sqrt_T
    )

    vega = (
        S * pdf * sqrt_T / 100
    )

    vanna = (
        -pdf * d2 / sigma
    )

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

        theta = (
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

        theta = (
            -S * pdf * sigma / (2 * sqrt_T)
            +
            r * K * np.exp(-r * T) * norm.cdf(-d2)
        )

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta / 365,
        "vanna": vanna,
        "charm": charm / 365
    }


# ============================================================
# 8. IMPLIED VOLATILITY SOLVER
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

    intrinsic = (
        max(S - K, 0)
        if option_type == "CE"
        else max(K - S, 0)
    )

    if market_price < intrinsic:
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
            )["price"]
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
# 9. BUILD LIVE OPTION CHAIN
# ============================================================

def build_option_chain(
    master,
    spot,
    expiry,
    strike_window,
    T,
    r
):

    contracts = master[
        master["expiry_date"].dt.date
        == expiry.date()
    ].copy()

    atm = round(spot / 50) * 50

    contracts = contracts[
        contracts["strike_price"].between(
            atm - strike_window,
            atm + strike_window
        )
    ]

    contracts = contracts[
        contracts["option_type"].isin(
            ["CE", "PE"]
        )
    ]

    if contracts.empty:

        raise ValueError(
            "No NIFTY option contracts found "
            "for the selected expiry."
        )

    tokens = (
        contracts["security_id"]
        .unique()
        .tolist()
    )

    quotes = {}

    for start in range(
        0,
        len(tokens),
        50
    ):

        batch = tokens[
            start:start + 50
        ]

        quotes.update(
            fetch_ltp(batch)
        )

    rows = []

    for _, contract in contracts.iterrows():

        token = str(
            contract["security_id"]
        )

        quote = quotes.get(token)

        if quote is None:
            continue

        ltp = pd.to_numeric(
            quote.get("ltp"),
            errors="coerce"
        )

        oi = pd.to_numeric(
            quote.get("oi"),
            errors="coerce"
        )

        if not np.isfinite(ltp) or ltp <= 0:
            continue

        option_type = str(
            contract["option_type"]
        ).upper()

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

        rows.append({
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

    if not rows:

        raise ValueError(
            "No valid option quotes returned."
        )

    return pd.DataFrame(rows)


# ============================================================
# 10. CALCULATE GREEKS
# ============================================================

def calculate_greeks(
    chain,
    spot,
    T,
    r
):

    result = chain.copy()

    greek_rows = []

    for _, row in valid.iterrows():
