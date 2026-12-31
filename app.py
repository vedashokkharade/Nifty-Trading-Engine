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

API_KEY = st.secrets.get(
    "HDFC_API_KEY", ""
)

API_SECRET = st.secrets.get(
    "HDFC_API_SECRET", ""
)

ACCESS_TOKEN = st.secrets.get(
    "HDFC_ACCESS_TOKEN", ""
)


# ============================================================
# 3. SECURITY MASTER
# ============================================================

@st.cache_data(ttl=43200)
def load_security_master():

    file_path = "ir-security-master.csv"

    df = pd.read_csv(
        file_path,
        low_memory=False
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
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "strike_price",
            "expiry_date",
            "lot_size",
            "security_id"
        ]
    )

    return df


# ============================================================
# 4. INVESTRIGHT API CONNECTION
# ============================================================

def fetch_ltp(tokens, exchange="NSE"):

    if not API_KEY or not ACCESS_TOKEN:
        raise ValueError(
            "Configure HDFC_API_KEY and "
            "HDFC_ACCESS_TOKEN in Streamlit Secrets."
        )

    url = f"{BASE_URL}/fetch-ltp"

    headers = {
        "Authorization": ACCESS_TOKEN.strip(),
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

        response.raise_for_status()

    except requests.exceptions.HTTPError:

        raise ValueError(
            "InvestRight HTTP error: "
            f"{response.status_code}. "
            "Check API authorisation and "
            "market-data permissions."
        )

    except requests.exceptions.RequestException as error:

        raise ValueError(
            "InvestRight connection failed: "
            + str(error)
        )

    try:

        result = response.json()

    except ValueError:

        raise ValueError(
            "InvestRight returned an invalid JSON response."
        )

    if not isinstance(result, dict):
        raise ValueError(
            "Unexpected InvestRight response structure."
        )

    meta = result.get("meta", {})

    if not isinstance(meta, dict):
        meta = {}

    status_code = meta.get("statusCode")
    status_message = meta.get("statusMsg")

    if status_code is not None and status_code != "OK":

        raise ValueError(
            "InvestRight API status: "
            f"{status_code} | "
            f"Message: {status_message}"
        )

    items = result.get("data", [])

    if not isinstance(items, list):
        raise ValueError(
            "InvestRight returned an unexpected data format."
        )

    if not items:
        raise ValueError(
            "InvestRight returned an empty market-data list "
            f"for exchange {exchange}. "
            "Check the instrument token and API entitlement."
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
# 5. NIFTY SPOT
# ============================================================

def fetch_nifty_spot():

    # IMPORTANT:
    # Token 26000 is not yet verified for InvestRight.
    # Configure the correct token in Streamlit Secrets
    # once confirmed from InvestRight documentation.

    spot_token = str(
        st.secrets.get("HDFC_NIFTY_SPOT_TOKEN", "")
    ).strip()

    if not spot_token:

        raise ValueError(
            "NIFTY spot token is not configured. "
            "Confirm the NIFTY 50 index token with "
            "InvestRight and add "
            "HDFC_NIFTY_SPOT_TOKEN to Streamlit Secrets."
        )

    quotes = fetch_ltp(
        [spot_token],
        exchange="NSE"
    )

    item = quotes.get(spot_token)

    if item is None:

        raise ValueError(
            "NIFTY spot quote unavailable. "
            f"Requested token: {spot_token}. "
            f"Returned tokens: {list(quotes.keys())}"
        )

    spot = pd.to_numeric(
        item.get("ltp"),
        errors="coerce"
    )

    if not np.isfinite(spot) or spot <= 0:

        raise ValueError(
            "InvestRight returned an invalid NIFTY spot price."
        )

    return float(spot)


# ============================================================
# 6. BLACK-SCHOLES-MERTON ENGINE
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
# 7. IMPLIED VOLATILITY SOLVER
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
                S, K, T, vol, r, option_type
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
# 8. BUILD LIVE NIFTY OPTION CHAIN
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
        contracts["option_type"].isin(["CE", "PE"])
    ]

    if contracts.empty:
        raise ValueError(
            "No NIFTY option contracts found "
            "for the selected expiry and strike range."
        )

    tokens = (
        contracts["security_id"]
        .unique()
        .tolist()
    )

    quotes = {}

    for start in range(0, len(tokens), 50):

        batch = tokens[start:start + 50]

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
            "No valid NIFTY option quotes were returned."
        )

    return pd.DataFrame(rows)


# ============================================================
# 9. CALCULATE OPTION GREEKS
# ============================================================

def calculate_greeks(
    chain,
    spot,
    T,
    r
):

    result = chain.copy()

    greek_rows = []

    for _, row in result.iterrows():

        metrics = bsm_metrics(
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
        "theta",
        "vanna",
        "charm"
    ]:

        result[greek.upper()] = [
            metrics[greek]
            for metrics in greek_rows
        ]

    # Illustrative dealer positioning assumption:
    # Long calls and short puts.
    # This is not actual dealer inventory.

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
# 10. GAMMA FLIP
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

        total = 0.0

        for _, row in valid.iterrows():

            gamma = bsm_metrics(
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

    values = [
        total_gex(level)
        for level in levels
    ]

    roots = []

    for i in range(len(levels) - 1):

        left = levels[i]
        right = levels[i + 1]

        left_value = values[i]
        right_value = values[i + 1]

        if left_value == 0:

            roots.append(left)

        elif left_value * right_value < 0:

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
# 11. SIDEBAR CONTROLS
# ============================================================

st.sidebar.header("⚙️ Engine Controls")

strike_window = st.sidebar.slider(
    "Strike Window (± Points)",
    min_value=500,
    max_value=2000,
    value=1000,
    step=100
)

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (%)",
    value=6.5,
    step=0.1
) / 100

st.sidebar.button(
    "Refresh InvestRight Data"
)


# ============================================================
# 12. MAIN DASHBOARD
# ============================================================

st.title("📈 NIFTY 50 Trading Engine")

st.caption(
    "Data Source: HDFC Securities InvestRight API"
)

if not API_KEY or not ACCESS_TOKEN:

    st.error(
        "Configure HDFC_API_KEY and "
        "HDFC_ACCESS_TOKEN in Streamlit Secrets."
    )

    st.stop()


# ============================================================
# 13. FETCH MARKET DATA
# ============================================================

try:

    now = datetime.now(IST)

    master = load_security_master()

    if master.empty:
        raise ValueError(
            "No NIFTY OPTIDX contracts found "
            "in the security master."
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

    chain = calculate_greeks(
        chain,
        spot,
        T,
        risk_free_rate
    )

except Exception as error:

    st.error(
        f"InvestRight Data Error: {error}"
    )

    st.stop()


# ============================================================
# 14. MARKET SUMMARY
# ============================================================

st.caption(
    f"Active Expiry: {expiry:%d %b %Y} | "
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
# 15. OPEN INTEREST VALIDATION
# ============================================================

complete_oi = (
    chain["OI"].notna().all()
    and (chain["OI"] >= 0).all()
)

if complete_oi:

    net_gex = float(
        chain["GEX_CR"].sum()
    )

    net_dex = float(
        chain["DEX_CR"].sum()
    )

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
        float(
            call_chain.loc[
                call_chain["GEX_CR"].abs().idxmax(),
                "STRIKE"
            ]
        )
        if not call_chain.empty
        else np.nan
    )

    put_wall = (
        float(
            put_chain.loc[
                put_chain["GEX_CR"].abs().idxmax(),
                "STRIKE"
            ]
        )
        if not put_chain.empty
        else np.nan
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Net Dealer GEX",
        f"₹{net_gex:,.2f} Cr"
    )

    k2.metric(
        "Dealer DEX",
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

else:

    st.warning(
        "The InvestRight LTP response does not "
        "contain complete open-interest data. "
        "GEX, DEX and gamma-flip estimates are "
        "unavailable until genuine OI is supplied "
        "by an authorised market-data endpoint."
    )


# ============================================================
# 16. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "Dealer Gamma Exposure",
    "Live Option Chain & Greeks",
    "Market Commentary"
])


# ============================================================
# TAB 1: GAMMA EXPOSURE
# ============================================================

with tab1:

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

        ax.set_title(
            "Estimated Dealer Gamma Exposure"
        )

        ax.legend()

        ax.grid(alpha=0.2)

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.info(
            "Gamma exposure chart requires "
            "genuine open-interest data."
        )


# ============================================================
# TAB 2: LIVE OPTION CHAIN
# ============================================================

with tab2:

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
        "THETA",
        "VANNA",
        "CHARM"
    ]

    st.dataframe(
        chain[display_columns],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TAB 3: MARKET COMMENTARY
# ============================================================

with tab3:

    st.subheader(
        "NIFTY 50 Market Structure Commentary"
    )

    st.write(
        f"NIFTY 50 is quoted at ₹{spot:,.2f} "
        f"using the InvestRight market-data response."
    )

    st.write(
        f"The selected option expiry is "
        f"{expiry:%d %B %Y}."
    )

    if complete_oi:

        if net_gex > 0:

            st.info(
                "The hypothetical dealer book has "
                "positive net gamma exposure. "
                "Under delta-neutral hedging "
                "assumptions, this could create "
                "countercyclical hedging pressure."
            )

        elif net_gex < 0:

            st.warning(
                "The hypothetical dealer book has "
                "negative net gamma exposure. "
                "Under delta-neutral hedging "
                "assumptions, this could reinforce "
                "underlying price movements."
            )

        else:

            st.info(
                "Estimated aggregate dealer gamma "
                "exposure is approximately neutral."
            )

        st.write(
            f"Call gamma concentration: "
            f"{call_wall:,.0f}"
        )

        st.write(
            f"Put gamma concentration: "
            f"{put_wall:,.0f}"
        )

    else:

        st.write(
            "Dealer-positioning commentary is "
            "unavailable because complete open "
            "interest was not returned."
        )

    st.warning(
        "Dealer positioning is estimated under "
        "assumed long-call and short-put positions. "
        "Actual dealer inventories are not "
        "observable from public option-chain data."
    )


# ============================================================
# END OF APPLICATION
# ============================================================

st.divider()

st.caption(
    "NIFTY 50 Trading Engine | "
    "HDFC Securities InvestRight API | "
    "Quantitative Research Prototype | "
    "Not Investment Advice"
)
