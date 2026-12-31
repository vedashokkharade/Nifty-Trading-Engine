# ============================================================
# NIFTY 50 TRADING ENGINE
# HDFC SECURITIES INVESTRIGHT API
# ============================================================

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
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIFTY 50 Trading Engine",
    page_icon="📈",
    layout="wide"
)

IST = ZoneInfo("Asia/Kolkata")

BASE_URL = "https://developer.hdfcsec.com/oapi/v1"

CRORE = 10000000

plt.style.use("dark_background")


# ============================================================
# 2. STREAMLIT SECRETS
# ============================================================

API_KEY = str(
    st.secrets.get("HDFC_API_KEY", "")
).strip()

API_SECRET = str(
    st.secrets.get("HDFC_API_SECRET", "")
).strip()

ACCESS_TOKEN = str(
    st.secrets.get("HDFC_ACCESS_TOKEN", "")
).strip()

NIFTY_SPOT_TOKEN = str(
    st.secrets.get(
        "HDFC_NIFTY_SPOT_TOKEN",
        "NIFTYEQEQNR"
    )
).strip()


# ============================================================
# 3. SECURITY MASTER
# ============================================================

# ============================================================
# 3. SECURITY MASTER
# ============================================================

@st.cache_data(ttl=43200)
def load_security_master():

    file_path = "ir-security-master.csv"

    df = pd.read_csv(
        file_path,
        low_memory=False,
        dtype=str
    )

    # Diagnostic 1: Total rows
    total_rows = len(df)

    # Clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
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

    # Clean text fields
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

    # Diagnostic 2: NSE rows
    nse_rows = (
        df["exchange"] == "NSE"
    ).sum()

    # Diagnostic 3: NIFTY rows
    nifty_rows = (
        df["symbol_name"] == "NIFTY"
    ).sum()

    # Diagnostic 4: NIFTY options
    filtered = df[
        (df["exchange"] == "NSE")
        & (df["symbol_name"] == "NIFTY")
        & (df["instrument_segment"] == "OPTIDX")
    ].copy()

    filtered_rows = len(filtered)

    # Convert numerical columns
    filtered["strike_price"] = pd.to_numeric(
        filtered["strike_price"],
        errors="coerce"
    )

    filtered["lot_size"] = pd.to_numeric(
        filtered["lot_size"],
        errors="coerce"
    )

    # Parse expiry dates
    filtered["expiry_date"] = pd.to_datetime(
        filtered["expiry_date"],
        format="%d/%m/%y",
        errors="coerce"
    )

    filtered["security_id"] = (
        filtered["security_id"]
        .astype(str)
        .str.strip()
    )

    filtered = filtered.dropna(
        subset=[
            "strike_price",
            "expiry_date",
            "lot_size"
        ]
    )

    valid_rows = len(filtered)

    diagnostics = {
        "Total Security Master Rows": total_rows,
        "NSE Rows": int(nse_rows),
        "NIFTY Symbol Rows": int(nifty_rows),
        "NIFTY OPTIDX Rows": filtered_rows,
        "Valid NIFTY Option Rows": valid_rows
    }

    return filtered, diagnostics

# ============================================================
# 4. INVESTRIGHT ERROR HANDLING
# ============================================================

def extract_api_error(response):

    try:
        result = response.json()
    except ValueError:
        return "Non-JSON API error response"

    if not isinstance(result, dict):
        return "Unexpected API error format"

    meta = result.get("meta", {})

    if not isinstance(meta, dict):
        meta = {}

    # Return only recognised diagnostic fields.
    # Do not expose the complete API response.

    status = meta.get("statusCode", "Unknown")

    message = (
        meta.get("statusMsg")
        or result.get("displayMessage")
        or result.get("message")
        or "No additional error details"
    )

    return (
        f"Status: {str(status)[:100]} | "
        f"Message: {str(message)[:300]}"
    )


# ============================================================
# 5. INVESTRIGHT FETCH LTP
# ============================================================

def fetch_ltp(tokens, exchange="NSE"):

    if not API_KEY or not ACCESS_TOKEN:

        raise ValueError(
            "API Key or Access Token missing "
            "from Streamlit Secrets."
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
            "Could not connect to InvestRight."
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
            "Unexpected InvestRight response."
        )

    meta = result.get("meta", {})

    if not isinstance(meta, dict):
        meta = {}

    status = meta.get("statusCode")

    if status is not None and status != "OK":

        raise ValueError(
            "InvestRight API status: "
            + str(status)
        )

    items = result.get("data", [])

    if not isinstance(items, list):
        raise ValueError(
            "Unexpected market-data format."
        )

    if not items:

        raise ValueError(
            "InvestRight returned no market data "
            "for the requested instrument."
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

    quotes = fetch_ltp(
        [NIFTY_SPOT_TOKEN],
        exchange="NSE"
    )

    item = quotes.get(NIFTY_SPOT_TOKEN)

    if item is None:

        raise ValueError(
            "NIFTY spot quote unavailable. "
            "The requested identifier was not "
            "returned by InvestRight."
        )

    spot = pd.to_numeric(
        item.get("ltp"),
        errors="coerce"
    )

    if not np.isfinite(spot) or spot <= 0:

        raise ValueError(
            "Invalid NIFTY spot price."
        )

    return float(spot)


# ============================================================
# 7. BLACK-SCHOLES-MERTON
# ============================================================

def bsm_metrics(S, K, T, sigma, r, option_type):

    if min(S, K, T, sigma) <= 0:
        raise ValueError("Invalid BSM inputs.")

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
# 8. IMPLIED VOLATILITY
# ============================================================

def solve_iv(price, S, K, T, r, option_type):

    if price <= 0:
        return np.nan

    def objective(vol):

        return (
            bsm_metrics(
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
# 9. BUILD OPTION CHAIN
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
            "No option contracts found."
        )

    tokens = (
        contracts["security_id"]
        .unique()
        .tolist()
    )

    quotes = {}

    for start in range(0, len(tokens), 50):

        batch = tokens[start:start + 50]

        quotes.update(fetch_ltp(batch))

    rows = []

    for _, contract in contracts.iterrows():

        token = str(contract["security_id"])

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

        option_type = contract["option_type"]

        strike = float(contract["strike_price"])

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

        metrics = bsm_metrics(
            spot,
            strike,
            T,
            iv,
            r,
            option_type
        )

        row = {
            "STRIKE": strike,
            "TYPE": option_type,
            "LTP": float(ltp),
            "OI": (
                float(oi)
                if np.isfinite(oi)
                else np.nan
            ),
            "IV": iv,
            "LOT_SIZE": int(contract["lot_size"])
        }

        for greek in [
            "delta",
            "gamma",
            "vega",
            "theta",
            "vanna",
            "charm"
        ]:

            row[greek.upper()] = metrics[greek]

        rows.append(row)

    if not rows:
        raise ValueError(
            "No valid option quotes returned."
        )

    return pd.DataFrame(rows)


# ============================================================
# 10. DEALER EXPOSURE
# ============================================================

def calculate_exposure(chain, spot):

    result = chain.copy()

    # Illustrative positioning assumption only.
    # Actual dealer positions are not observable.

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
# 11. GAMMA FLIP
# ============================================================

def calculate_gamma_flip(chain, spot, T, r):

    valid = chain.dropna(subset=["OI"])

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
# 12. SIDEBAR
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
    value=6.5,
    step=0.1
) / 100

st.sidebar.button("Refresh InvestRight Data")


# ============================================================
# 13. MAIN DASHBOARD
# ============================================================

st.title("📈 NIFTY 50 Trading Engine")

st.caption(
    "HDFC Securities InvestRight API | "
    "Quantitative Options Analytics"
)

if not API_KEY or not ACCESS_TOKEN:

    st.error(
        "Configure HDFC_API_KEY and "
        "HDFC_ACCESS_TOKEN in Streamlit Secrets."
    )

    st.stop()


# ============================================================
# 14. FETCH MARKET DATA
# ============================================================

try:

    now = datetime.now(IST)

    master, diagnostics = load_security_master()

    st.subheader("🔍 Security Master Diagnostics")
    st.json(diagnostics)

    if master.empty:
        st.error("No valid NIFTY option contracts found.")
        st.stop()

    spot = fetch_nifty_spot()

    expiries = sorted(
        pd.Timestamp(date)
        for date in master["expiry_date"].unique()
        if pd.Timestamp(date).date() >= now.date()
    )

    valid_expiries = []

    for expiry in expiries:

        expiry_dt = datetime(
            expiry.year,
            expiry.month,
            expiry.day,
            15,
            30,
            tzinfo=IST
        )

        if expiry_dt > now:
            valid_expiries.append(
                (expiry, expiry_dt)
            )

    if not valid_expiries:
        raise ValueError(
            "No unexpired NIFTY contracts found."
        )

    expiry, expiry_dt = valid_expiries[0]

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

    chain = calculate_exposure(
        chain,
        spot
    )

except Exception as error:

    st.error(
        f"InvestRight Data Error: {error}"
    )

    st.stop()


# ============================================================
# 15. MARKET SUMMARY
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
    f"{round(spot / 50) * 50:,.0f}"
)


# ============================================================
# 16. OPEN INTEREST VALIDATION
# ============================================================

complete_oi = (
    chain["OI"].notna().all()
    and (chain["OI"] >= 0).all()
)

if complete_oi:

    net_gex = float(chain["GEX_CR"].sum())

    net_dex = float(chain["DEX_CR"].sum())

    gamma_flip = calculate_gamma_flip(
        chain,
        spot,
        T,
        risk_free_rate
    )

    calls = chain[chain["TYPE"] == "CE"]
    puts = chain[chain["TYPE"] == "PE"]

    call_wall = (
        float(
            calls.loc[
                calls["GEX_CR"].abs().idxmax(),
                "STRIKE"
            ]
        )
        if not calls.empty
        else np.nan
    )

    put_wall = (
        float(
            puts.loc[
                puts["GEX_CR"].abs().idxmax(),
                "STRIKE"
            ]
        )
        if not puts.empty
        else np.nan
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Net GEX",
        f"₹{net_gex:,.2f} Cr"
    )

    k2.metric(
        "Net DEX",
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
        "InvestRight LTP data does not contain "
        "complete open interest. "
        "Dealer exposure estimates are unavailable."
    )


# ============================================================
# 17. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "Gamma Exposure",
    "Option Chain & Greeks",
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

        grouped = (
            chain.groupby("STRIKE")["GEX_CR"]
            .sum()
            .sort_index()
        )

        fig, ax = plt.subplots(
            figsize=(14, 6)
        )

        colors = np.where(
            grouped.values >= 0,
            "#00E676",
            "#FF5252"
        )

        ax.bar(
            grouped.index,
            grouped.values,
            width=20,
            color=colors
        )

        ax.axvline(
            spot,
            color="#40C4FF",
            linestyle="--",
            label="NIFTY Spot"
        )

        ax.set_xlabel("Strike Price")

        ax.set_ylabel(
            "GEX (₹ Crores per 1% Move)"
        )

        ax.legend()

        ax.grid(alpha=0.2)

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.info(
            "Gamma exposure requires genuine "
            "open-interest data."
        )


# ============================================================
# TAB 2: OPTION CHAIN
# ============================================================

with tab2:

    st.subheader(
        "Live NIFTY Option Chain"
    )

    columns = [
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
        chain[columns],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TAB 3: MARKET COMMENTARY
# ============================================================

with tab3:

    st.subheader(
        "NIFTY 50 Market Structure"
    )

    st.write(
        f"NIFTY Spot: ₹{spot:,.2f}"
    )

    st.write(
        f"Selected Expiry: {expiry:%d %B %Y}"
    )

    if complete_oi:

        if net_gex > 0:

            st.info(
                "The illustrative dealer-positioning "
                "model indicates positive gamma exposure."
            )

        elif net_gex < 0:

            st.warning(
                "The illustrative dealer-positioning "
                "model indicates negative gamma exposure."
            )

        else:

            st.info(
                "Estimated net gamma exposure "
                "is approximately neutral."
            )

        st.write(
            f"Call Gamma Concentration: "
            f"{call_wall:,.0f}"
        )

        st.write(
            f"Put Gamma Concentration: "
            f"{put_wall:,.0f}"
        )

    else:

        st.info(
            "Dealer positioning cannot be estimated "
            "without open-interest data."
        )

    st.warning(
        "Dealer exposure calculations use hypothetical "
        "positioning assumptions. Actual dealer "
        "inventories are not observable."
    )


# ============================================================
# END
# ============================================================

st.divider()

st.caption(
    "NIFTY 50 Trading Engine | "
    "HDFC InvestRight API | "
    "Quantitative Research Prototype | "
    "Not Investment Advice"
)
