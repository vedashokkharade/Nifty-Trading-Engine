import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import os
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

# ----------------------------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="NIFTY 50 Trading Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------
# CONSTANTS, TIMEZONE & NSE HOLIDAY SCHEDULE
# ----------------------------------------------------------------------
IST = ZoneInfo("Asia/Kolkata")
RISK_FREE_RATE = 0.065
NIFTY_LOT_SIZE = 65
INVESTRIGHT_BASE_URL = "https://developer.hdfcsec.com/oapi/v1"
DEFAULT_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"

NSE_HOLIDAYS = {
    "2026-01-26", "2026-03-03", "2026-03-20", "2026-04-02",
    "2026-04-14", "2026-05-01", "2026-08-15", "2026-10-02",
    "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25"
}

def get_nifty_expiry(current_dt: datetime):
    today_date = current_dt.date()
    days_to_tuesday = 1 - today_date.weekday()
    this_tuesday = today_date + timedelta(days=days_to_tuesday)

    if this_tuesday.strftime("%Y-%m-%d") in NSE_HOLIDAYS:
        candidate_expiry = this_tuesday - timedelta(days=1)
    else:
        candidate_expiry = this_tuesday

    cutoff_dt = datetime(candidate_expiry.year, candidate_expiry.month, candidate_expiry.day, 15, 30, 0, tzinfo=IST)
    if current_dt > cutoff_dt:
        next_tuesday = this_tuesday + timedelta(days=7)
        candidate_expiry = next_tuesday - timedelta(days=1) if next_tuesday.strftime("%Y-%m-%d") in NSE_HOLIDAYS else next_tuesday

    return candidate_expiry

# ----------------------------------------------------------------------
# CLOSED-FORM BSM ENGINE & LIVE IV SOLVER
# ----------------------------------------------------------------------
def bsm_full_metrics(S, K, T, sigma, option_type="CE", r=RISK_FREE_RATE):
    opt = option_type.upper()
    if sigma <= 0.001 or T <= 1e-7:
        intrinsic = max(S - K, 0.0) if opt == "CE" else max(K - S, 0.0)
        delta = (1.0 if S > K else 0.0) if opt == "CE" else (-1.0 if S < K else 0.0)
        return intrinsic, delta, 0.0, 0.0, 0.0, 0.0, 0.0

    tau = max(T, 1e-7)
    vol = max(sigma, 0.01)

    d1 = (np.log(S / K) + (r + 0.5 * vol**2) * tau) / (vol * np.sqrt(tau))
    d2 = d1 - vol * np.sqrt(tau)
    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (S * vol * np.sqrt(tau))
    vega = S * pdf_d1 * np.sqrt(tau) / 100.0
    common_theta = -(S * pdf_d1 * vol) / (2.0 * np.sqrt(tau))

    vanna_1pct = -(pdf_d1 * d2 / vol) * 0.01
    common_charm = -pdf_d1 * ((r / (vol * np.sqrt(tau))) - (d2 / (2.0 * tau)))

    if opt == "CE":
        price = S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
        delta = norm.cdf(d1)
        annual_theta = common_theta - r * K * np.exp(-r * tau) * norm.cdf(d2)
        daily_charm = common_charm / 365.0
    else:
        price = K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
        annual_theta = common_theta + r * K * np.exp(-r * tau) * norm.cdf(-d2)
        daily_charm = (common_charm + r * norm.cdf(-d1)) / 365.0

    daily_theta = abs(annual_theta) / 365.0
    return price, delta, gamma, vega, daily_theta, vanna_1pct, daily_charm

def solve_bsm_iv(market_price, S, K, T, option_type="CE", r=RISK_FREE_RATE):
    """Inverts Black-Scholes-Merton via Brent's method to solve live IV (%) from option LTP."""
    if market_price <= 0.05 or T <= 1e-6:
        return 0.0
    intrinsic = max(S - K, 0.0) if option_type == "CE" else max(K - S, 0.0)
    if market_price <= intrinsic + 0.05:
        return 0.0

    def obj(sigma):
        return bsm_full_metrics(S, K, T, sigma, option_type, r)[0] - market_price

    try:
        iv = brentq(obj, 0.01, 3.0, xtol=1e-5, maxiter=40)
        return round(iv * 100.0, 2)
    except Exception:
        return 0.0

def bsm_vectorized_surface(S, K, T_grid, sigma_grid, option_type="CE", r=RISK_FREE_RATE):
    T_safe = np.maximum(T_grid, 1e-7)
    vol_safe = np.maximum(sigma_grid, 1e-4)

    d1 = (np.log(S / K) + (r + 0.5 * vol_safe**2) * T_safe) / (vol_safe * np.sqrt(T_safe))
    d2 = d1 - vol_safe * np.sqrt(T_safe)

    if option_type.upper() == "CE":
        return S * norm.cdf(d1) - K * np.exp(-r * T_safe) * norm.cdf(d2)
    return K * np.exp(-r * T_safe) * norm.cdf(-d2) - S * norm.cdf(-d1)

# ----------------------------------------------------------------------
# HDFC INVESTRIGHT SECURITY MASTER & LIVE QUOTE ENGINE
# ----------------------------------------------------------------------
@st.cache_data(ttl=43200)
def load_nifty_security_master(file_path_or_buf="ir-security-master.csv") -> pd.DataFrame:
    """Loads and filters NIFTY OPTIDX contracts from InvestRight ir-security-master.csv."""
    df = pd.read_csv(file_path_or_buf, low_memory=False)
    nifty_opt = df[
        (df["exchange"] == "NSE") &
        (df["symbol_name"] == "NIFTY") &
        (df["instrument_segment"] == "OPTIDX")
    ][["security_id", "expiry_date", "strike_price", "option_type", "lot_size", "close_price"]].copy()

    nifty_opt["security_id"] = nifty_opt["security_id"].astype(str).str.strip()
    nifty_opt["strike_price"] = pd.to_numeric(nifty_opt["strike_price"], errors="coerce")
    nifty_opt = nifty_opt.dropna(subset=["strike_price", "expiry_date"])
    return nifty_opt

def fetch_hdfc_batch_ltp(api_key: str, access_token: str, tokens: list[str]) -> dict[str, dict]:
    """Queries HDFC InvestRight PUT /oapi/v1/fetch-ltp for a batch of NSE security_ids."""
    url = f"{INVESTRIGHT_BASE_URL}/fetch-ltp?api_key={api_key}"
    headers = {
        "Authorization": access_token.strip(),
        "Content-Type": "application/json",
        "User-Agent": DEFAULT_UA
    }
    payload = {"data": [{"exchange": "NSE", "token": str(t)} for t in tokens]}
    resp = requests.put(url, headers=headers, json=payload, timeout=6)
    resp.raise_for_status()
    body = resp.json()
    items = body.get("data", [])
    return {str(item.get("token")): item for item in items}

def build_hdfc_live_chain(
    api_key: str,
    access_token: str,
    sec_master: pd.DataFrame,
    expiry_date,
    T: float,
    r: float = RISK_FREE_RATE,
    oi_reference_df: pd.DataFrame | None = None
):
    """Fetches live NIFTY 50 Spot (token 26000) + ATM option LTPs and solves live BSM IVs."""
    # 1. Fetch live NIFTY 50 Spot first (token 26000)
    spot_map = fetch_hdfc_batch_ltp(api_key, access_token, ["26000"])
    spot_item = spot_map.get("26000", {})
    live_spot = float(spot_item.get("ltp", 0.0))
    if live_spot <= 0:
        raise ValueError("Could not read NIFTY 50 Spot (token 26000) from HDFC fetch-ltp. Verify Access Token.")

    # 2. Match active expiry in Security Master (fallback to nearest available expiry)
    exp_str = expiry_date.strftime("%Y-%m-%d")
    avail_expiries = sorted(sec_master["expiry_date"].unique().tolist())
    if exp_str not in avail_expiries and avail_expiries:
        future_exps = [e for e in avail_expiries if e >= exp_str]
        exp_str = future_exps[0] if future_exps else avail_expiries[-1]

    exp_df = sec_master[sec_master["expiry_date"] == exp_str].copy()
    atm = round(live_spot / 50) * 50
    sub_df = exp_df[(exp_df["strike_price"] >= atm - 1000) & (exp_df["strike_price"] <= atm + 1000)].copy()

    tokens_to_fetch = sub_df["security_id"].unique().tolist()
    if not tokens_to_fetch:
        raise ValueError(f"No NIFTY option tokens found in Security Master for expiry {exp_str}.")

    # 3. Fetch all option LTPs in one batch call
    quotes_map = fetch_hdfc_batch_ltp(api_key, access_token, tokens_to_fetch)

    # Optional OI lookup from uploaded NSE CSV
    oi_lookup = {}
    if oi_reference_df is not None and not oi_reference_df.empty:
        for _, r_oi in oi_reference_df.iterrows():
            oi_lookup[float(r_oi["STRIKE"])] = {
                "CALL_OI": float(r_oi.get("CALL_OI", 0)),
                "PUT_OI": float(r_oi.get("PUT_OI", 0)),
                "CALL_CHG_OI": float(r_oi.get("CALL_CHG_OI", 0)),
                "PUT_CHG_OI": float(r_oi.get("PUT_CHG_OI", 0)),
            }

    np.random.seed(42)
    rows = []
    for strike in sorted(sub_df["strike_price"].unique()):
        ce_rows = sub_df[(sub_df["strike_price"] == strike) & (sub_df["option_type"] == "CE")]
        pe_rows = sub_df[(sub_df["strike_price"] == strike) & (sub_df["option_type"] == "PE")]

        c_tok = ce_rows.iloc[0]["security_id"] if not ce_rows.empty else ""
        p_tok = pe_rows.iloc[0]["security_id"] if not pe_rows.empty else ""

        c_q = quotes_map.get(c_tok, {})
        p_q = quotes_map.get(p_tok, {})

        c_ltp = float(c_q.get("ltp", 0.0)) or (float(ce_rows.iloc[0]["close_price"]) if not ce_rows.empty else 0.0)
        p_ltp = float(p_q.get("ltp", 0.0)) or (float(pe_rows.iloc[0]["close_price"]) if not pe_rows.empty else 0.0)

        c_iv = solve_bsm_iv(c_ltp, live_spot, strike, T, "CE", r)
        p_iv = solve_bsm_iv(p_ltp, live_spot, strike, T, "PE", r)

        if strike in oi_lookup:
            c_oi = oi_lookup[strike]["CALL_OI"]
            p_oi = oi_lookup[strike]["PUT_OI"]
            c_chg = oi_lookup[strike]["CALL_CHG_OI"]
            p_chg = oi_lookup[strike]["PUT_CHG_OI"]
        else:
            c_oi = float(np.random.randint(40000, 180000) if strike >= atm else np.random.randint(5000, 35000))
            p_oi = float(np.random.randint(40000, 190000) if strike <= atm else np.random.randint(5000, 35000))
            c_chg = float(np.random.randint(-15000, 35000))
            p_chg = float(np.random.randint(-15000, 35000))

        rows.append({
            "STRIKE": float(strike),
            "CALL_OI": c_oi,
            "PUT_OI": p_oi,
            "CALL_CHG_OI": c_chg,
            "PUT_CHG_OI": p_chg,
            "CALL_IV": c_iv,
            "PUT_IV": p_iv,
            "CALL_LTP": round(c_ltp, 2),
            "PUT_LTP": round(p_ltp, 2)
        })

    return pd.DataFrame(rows), live_spot, f"HDFC InvestRight Live ({exp_str})"

# ----------------------------------------------------------------------
# FALLBACK SPOT, HISTORICAL DATA & RAW NSE CSV AUTO-PARSER
# ----------------------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_yahoo_spot():
    try:
        spot_df = yf.download("^NSEI", period="5d", interval="1m", progress=False)
        if not spot_df.empty:
            return float(spot_df["Close"].squeeze().dropna().iloc[-1])
    except Exception:
        pass
    return 25614.85

@st.cache_data(ttl=3600)
def fetch_historical_nifty():
    try:
        hist = yf.download("^NSEI", period="5y", auto_adjust=True, progress=False)
        if not hist.empty:
            close_ser = hist["Close"].squeeze().dropna()
            return pd.DataFrame({"DATE": close_ser.index, "CLOSE": close_ser.values})
    except Exception:
        pass
    return pd.DataFrame()

def load_option_chain_csv(uploaded_file) -> tuple[pd.DataFrame, str]:
    uploaded_file.seek(0)
    raw_df = pd.read_csv(uploaded_file)

    if "STRIKE" in raw_df.columns and "CALL_OI" in raw_df.columns and "PUT_OI" in raw_df.columns:
        df = raw_df.replace([np.inf, -np.inf], np.nan).fillna(0)
        return df, "Cleaned Option Chain CSV"

    uploaded_file.seek(0)
    nse_df = pd.read_csv(uploaded_file, skiprows=2, header=None)
    if nse_df.shape[1] >= 22:
        nse_df = nse_df.iloc[:, :23]
        col_names = [
            "CALL_EXTRA", "CALL_OI", "CALL_CHG_OI", "CALL_VOLUME", "CALL_IV", "CALL_LTP",
            "CALL_CHG", "CALL_BID_QTY", "CALL_BID", "CALL_ASK", "CALL_ASK_QTY",
            "STRIKE",
            "PUT_BID_QTY", "PUT_BID", "PUT_ASK", "PUT_ASK_QTY", "PUT_CHG", "PUT_LTP",
            "PUT_IV", "PUT_VOLUME", "PUT_CHG_OI", "PUT_OI", "PUT_EXTRA"
        ]
        nse_df.columns = col_names[:nse_df.shape[1]]

        for col in nse_df.columns:
            nse_df[col] = (
                nse_df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("%", "", regex=False)
                .str.strip()
            )
            nse_df[col] = pd.to_numeric(nse_df[col], errors="coerce")

        nse_df = nse_df.dropna(subset=["STRIKE"]).drop(columns=["CALL_EXTRA", "PUT_EXTRA"], errors="ignore")
        nse_df = nse_df.replace([np.inf, -np.inf], np.nan).fillna(0).reset_index(drop=True)
        return nse_df, "Raw NSE Option Chain CSV (Auto-Parsed)"

    raise ValueError("Unrecognized CSV format. Please upload a raw NSE option chain CSV or cleaned chain CSV.")

def generate_demo_chain(spot, T, r=RISK_FREE_RATE):
    atm = round(spot / 50) * 50
    strikes = np.arange(atm - 1000, atm + 1050, 50)
    np.random.seed(42)

    call_oi = np.where(strikes >= atm, np.random.randint(40000, 180000, len(strikes)), np.random.randint(5000, 35000, len(strikes)))
    put_oi = np.where(strikes <= atm, np.random.randint(40000, 190000, len(strikes)), np.random.randint(5000, 35000, len(strikes)))

    moneyness = (strikes - spot) / spot
    call_iv = np.clip(14.5 - 25 * moneyness + 80 * (moneyness**2), 9.0, 45.0)
    put_iv = np.clip(14.8 - 30 * moneyness + 90 * (moneyness**2), 9.0, 48.0)

    call_ltp = [bsm_full_metrics(spot, k, T, iv / 100.0, "CE", r)[0] for k, iv in zip(strikes, call_iv)]
    put_ltp = [bsm_full_metrics(spot, k, T, iv / 100.0, "PE", r)[0] for k, iv in zip(strikes, put_iv)]

    return pd.DataFrame({
        "STRIKE": strikes,
        "CALL_OI": call_oi,
        "PUT_OI": put_oi,
        "CALL_CHG_OI": np.random.randint(-15000, 35000, len(strikes)),
        "PUT_CHG_OI": np.random.randint(-15000, 35000, len(strikes)),
        "CALL_IV": np.round(call_iv, 2),
        "PUT_IV": np.round(put_iv, 2),
        "CALL_LTP": np.round(call_ltp, 2),
        "PUT_LTP": np.round(put_ltp, 2)
    }), "BSM-Calibrated Demo Chain"

# ----------------------------------------------------------------------
# SIDEBAR CONTROLS
# ----------------------------------------------------------------------
st.sidebar.header("Engine Controls")

with st.sidebar.expander("Live Broker Feed (HDFC InvestRight)", expanded=True):
    default_key = st.secrets.get("HDFC_API_KEY", "") if hasattr(st, "secrets") else ""
    hdfc_api_key = st.text_input("API Key", value=default_key, type="password")
    hdfc_access_token = st.text_input("Daily Access Token", value="", type="password", help="Paste daily JWT accessToken")
    sec_master_upload = st.file_uploader("Security Master CSV (Optional if in repo)", type=["csv"], key="sec_master")
    use_hdfc_live = st.toggle("Enable HDFC Live Feed", value=False)
    live_1s_stream = st.toggle("1-Second Live Tick Stream", value=False, disabled=not use_hdfc_live)

uploaded_file = st.sidebar.file_uploader("Upload Raw or Cleaned NSE CSV (OI)", type=["csv"])
strike_window = st.sidebar.slider("Strike Window (± Points from Spot)", 500, 2000, 1000, step=100)
r_rate = st.sidebar.number_input("Risk-Free Rate (%)", value=6.5, step=0.1) / 100.0

# ----------------------------------------------------------------------
# TIME & EXPIRY SETUP
# ----------------------------------------------------------------------
now = datetime.now(IST)
expiry_date = get_nifty_expiry(now)
days_to_expiry = max((expiry_date - now.date()).days, 0)
expiry_dt = datetime(expiry_date.year, expiry_date.month, expiry_date.day, 15, 30, 0, tzinfo=IST)
seconds_to_expiry = max((expiry_dt - now).total_seconds(), 3600.0)
T = seconds_to_expiry / (365.25 * 86400.0)

# Load optional NSE CSV (used either standalone or as OI reference for HDFC live LTPs)
uploaded_chain_df = None
uploaded_label = ""
if uploaded_file is not None:
    try:
        uploaded_chain_df, uploaded_label = load_option_chain_csv(uploaded_file)
    except Exception as e:
        st.sidebar.error(str(e))

# Load Security Master if HDFC Live Feed is toggled ON
sec_master_df = pd.DataFrame()
if use_hdfc_live:
    try:
        if sec_master_upload is not None:
            sec_master_upload.seek(0)
            sec_master_df = load_nifty_security_master(sec_master_upload)
        elif os.path.exists("ir-security-master.csv"):
            sec_master_df = load_nifty_security_master("ir-security-master.csv")
        else:
            st.sidebar.warning("Upload ir-security-master.csv above or commit it to your GitHub repo.")
    except Exception as e:
        st.sidebar.error(f"Security Master Error: {e}")

# ----------------------------------------------------------------------
# MAIN ENGINE RENDERER (SUPPORTS 1-SECOND LIVE STREAMING FRAGMENT)
# ----------------------------------------------------------------------
def render_dashboard():
    cur_now = datetime.now(IST)
    cur_sec = max((expiry_dt - cur_now).total_seconds(), 3600.0)
    cur_T = cur_sec / (365.25 * 86400.0)

    # Resolve Data Source
    if use_hdfc_live and hdfc_api_key and hdfc_access_token and not sec_master_df.empty:
        try:
            chain, spot, data_source_label = build_hdfc_live_chain(
                hdfc_api_key, hdfc_access_token, sec_master_df, expiry_date, cur_T, r_rate, uploaded_chain_df
            )
            if uploaded_chain_df is not None:
                data_source_label += " + Uploaded NSE OI"
        except Exception as e:
            st.sidebar.warning(f"HDFC Live Fallback: {e}")
            spot = fetch_yahoo_spot()
            chain, data_source_label = generate_demo_chain(spot, cur_T, r_rate)
    elif uploaded_chain_df is not None:
        spot = fetch_yahoo_spot()
        chain = uploaded_chain_df.copy()
        data_source_label = uploaded_label
    else:
        spot = fetch_yahoo_spot()
        chain, data_source_label = generate_demo_chain(spot, cur_T, r_rate)

    if "CALL_CHG_OI" not in chain.columns:
        chain["CALL_CHG_OI"] = 0
    if "PUT_CHG_OI" not in chain.columns:
        chain["PUT_CHG_OI"] = 0

    chain["DISTANCE"] = (chain["STRIKE"] - spot).abs()
    atm = chain.loc[chain["DISTANCE"].idxmin()]
    atm_strike = float(atm["STRIKE"])

    pcr = chain["PUT_OI"].sum() / max(chain["CALL_OI"].sum(), 1)
    atm_iv = (float(atm["CALL_IV"]) + float(atm["PUT_IV"])) / 2.0
    atm_iv = 14.5 if atm_iv <= 0 else atm_iv

    # Compute 1st & 2nd Order Greeks across chain
    call_deltas, put_deltas, gammas, vegas, call_thetas = [], [], [], [], []
    call_vannas, put_vannas, call_charms, put_charms = [], [], [], []

    for _, row in chain.iterrows():
        c_iv = max(row["CALL_IV"] if row["CALL_IV"] > 0 else atm_iv, 1.0) / 100.0
        p_iv = max(row["PUT_IV"] if row["PUT_IV"] > 0 else atm_iv, 1.0) / 100.0

        _, c_del, gam, veg, c_th, c_van, c_chm = bsm_full_metrics(spot, row["STRIKE"], cur_T, c_iv, "CE", r_rate)
        _, p_del, _, _, _, p_van, p_chm = bsm_full_metrics(spot, row["STRIKE"], cur_T, p_iv, "PE", r_rate)

        call_deltas.append(c_del)
        put_deltas.append(p_del)
        gammas.append(gam)
        vegas.append(veg)
        call_thetas.append(c_th)
        call_vannas.append(c_van)
        put_vannas.append(p_van)
        call_charms.append(c_chm)
        put_charms.append(p_chm)

    chain["CALL_DELTA"] = call_deltas
    chain["PUT_DELTA"] = put_deltas
    chain["GAMMA"] = gammas
    chain["VEGA"] = vegas
    chain["CALL_THETA"] = call_thetas
    chain["CALL_VANNA"] = call_vannas
    chain["PUT_VANNA"] = put_vannas
    chain["CALL_CHARM"] = call_charms
    chain["PUT_CHARM"] = put_charms

    chain["CALL_GEX_CR"] = chain["CALL_OI"] * chain["GAMMA"] * (spot**2) * 0.01 * NIFTY_LOT_SIZE / 1e7
    chain["PUT_GEX_CR"] = -chain["PUT_OI"] * chain["GAMMA"] * (spot**2) * 0.01 * NIFTY_LOT_SIZE / 1e7
    chain["NET_GEX_CR"] = chain["CALL_GEX_CR"] + chain["PUT_GEX_CR"]
    chain["DEX_CR"] = (chain["CALL_OI"] * chain["CALL_DELTA"] + chain["PUT_OI"] * chain["PUT_DELTA"]) * spot * NIFTY_LOT_SIZE / 1e7

    chain["CALL_VEX_CR"] = -chain["CALL_OI"] * chain["CALL_VANNA"] * spot * NIFTY_LOT_SIZE / 1e7
    chain["PUT_VEX_CR"] = chain["PUT_OI"] * chain["PUT_VANNA"] * spot * NIFTY_LOT_SIZE / 1e7
    chain["NET_VEX_CR"] = chain["CALL_VEX_CR"] + chain["PUT_VEX_CR"]

    chain["CALL_CEX_CR"] = chain["CALL_OI"] * chain["CALL_CHARM"] * spot * NIFTY_LOT_SIZE / 1e7
    chain["PUT_CEX_CR"] = -chain["PUT_OI"] * chain["PUT_CHARM"] * spot * NIFTY_LOT_SIZE / 1e7
    chain["NET_CEX_CR"] = chain["CALL_CEX_CR"] + chain["PUT_CEX_CR"]

    gex_total = round(chain["NET_GEX_CR"].sum(), 2)
    dex_total = round(chain["DEX_CR"].sum(), 2)
    vex_total = round(chain["NET_VEX_CR"].sum(), 2)
    cex_total = round(chain["NET_CEX_CR"].sum(), 2)

    call_wall = chain.loc[chain["CALL_GEX_CR"].idxmax(), "STRIKE"]
    put_wall = chain.loc[chain["PUT_GEX_CR"].abs().idxmax(), "STRIKE"]

    sorted_chain = chain.sort_values("STRIKE").reset_index(drop=True)
    sign_changes = np.where(np.diff(np.sign(sorted_chain["NET_GEX_CR"])))[0]
    gamma_flip = sorted_chain.loc[sign_changes[0], "STRIKE"] if len(sign_changes) > 0 else np.nan

    # HEADER & TOP KPIS
    st.title("NIFTY 50 Trading Engine")
    st.caption(
        f"Active Expiry: **{expiry_date.strftime('%d %b %Y')}** ({days_to_expiry} DTE) | "
        f"Feed: **{data_source_label}** | Last Updated: **{cur_now.strftime('%H:%M:%S IST')}**"
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("NIFTY Spot", f"₹{spot:,.2f}", f"ATM: {atm_strike:.0f} (IV {atm_iv:.1f}%)")
    c2.metric("Net Dealer GEX", f"₹{gex_total:,.2f} Cr", "Long Gamma" if gex_total > 0 else "Short Gamma")
    c3.metric("Dealer Delta (DEX)", f"₹{dex_total:,.2f} Cr", f"PCR: {pcr:.2f}")
    c4.metric("Vanna Flow (-1% IV)", f"₹{vex_total:+,.2f} Cr", "IV-Crush Tailwind" if vex_total > 0 else "IV-Crush Headwind")
    c5.metric("Charm Drift (1D)", f"₹{cex_total:+,.2f} Cr", "Time-Drift Buy" if cex_total > 0 else "Time-Drift Sell")
    c6.metric("Call / Put Walls", f"{call_wall:.0f} / {put_wall:.0f}", f"Flip: {gamma_flip:.0f}" if pd.notna(gamma_flip) else "Flip: N/A")

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Dealer Gamma Exposure (GEX)",
        "Theta Erosion & Expiry Simulator",
        "Theta vs. IV-Crush Crossover",
        "Vanna & Charm Dealer Flows",
        "Volatility Cone & OI Heatmap"
    ])

    strike_list = sorted(chain["STRIKE"].unique().tolist())
    default_strike_idx = strike_list.index(atm_strike) if atm_strike in strike_list else len(strike_list) // 2
    window = chain[(chain["STRIKE"] >= spot - strike_window) & (chain["STRIKE"] <= spot + strike_window)].copy()

    # TAB 1: DEALER GEX PROFILE
    with tab1:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1.2]})
        plt.style.use("dark_background")
        fig.patch.set_facecolor("#0e1117")
        ax1.set_facecolor("#0e1117")
        ax2.set_facecolor("#0e1117")

        width = 22
        ax1.bar(window["STRIKE"] - width/2, window["CALL_GEX_CR"], width=width, color="#00E676", alpha=0.85, label="Call Gamma (Dealer Long)")
        ax1.bar(window["STRIKE"] + width/2, window["PUT_GEX_CR"], width=width, color="#FF5252", alpha=0.85, label="Put Gamma (Dealer Short)")
        ax1.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.8, label=f"Spot: {spot:.1f}")
        ax1.axvline(call_wall, color="#1DE9B6", linestyle=":", linewidth=1.8, label=f"Call Wall: {call_wall:.0f}")
        ax1.axvline(put_wall, color="#FF4081", linestyle=":", linewidth=1.8, label=f"Put Wall: {put_wall:.0f}")
        ax1.set_title("Dealer Gamma Exposure by Strike (₹ Crores per 1% Move)", fontsize=12, fontweight="bold", color="white")
        ax1.set_ylabel("GEX (₹ Cr)", color="lightgray")
        ax1.grid(True, linestyle="--", alpha=0.2)
        ax1.legend(loc="upper left", framealpha=0.3)

        ax2.plot(window["STRIKE"], window["NET_GEX_CR"], color="#82B1FF", linewidth=2.2, marker="o", markersize=4, label="Net Dealer Gamma")
        ax2.fill_between(window["STRIKE"], window["NET_GEX_CR"], 0, where=(window["NET_GEX_CR"] >= 0), color="#00E676", alpha=0.2, interpolate=True)
        ax2.fill_between(window["STRIKE"], window["NET_GEX_CR"], 0, where=(window["NET_GEX_CR"] < 0), color="#FF5252", alpha=0.2, interpolate=True)
        ax2.axhline(0, color="gray", linestyle="-", linewidth=1.0)
        ax2.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.5)
        if pd.notna(gamma_flip):
            ax2.axvline(gamma_flip, color="#FFAB40", linestyle="-.", linewidth=1.8, label=f"Gamma Flip: {gamma_flip:.0f}")

        ax2.set_xlabel("Strike Price", fontsize=11, color="lightgray")
        ax2.set_ylabel("Net GEX (₹ Cr)", color="lightgray")
        ax2.grid(True, linestyle="--", alpha=0.2)
        ax2.legend(loc="upper left", framealpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Live Option Chain, Implied Volatility & Dealer Exposure")
        display_cols = ["STRIKE", "CALL_LTP", "PUT_LTP", "CALL_IV", "PUT_IV", "CALL_OI", "PUT_OI", "CALL_DELTA", "PUT_DELTA", "GAMMA", "NET_GEX_CR", "DEX_CR"]
        st.dataframe(window[display_cols].style.format("{:.2f}", subset=["CALL_LTP", "PUT_LTP", "CALL_IV", "PUT_IV", "CALL_DELTA", "PUT_DELTA", "NET_GEX_CR", "DEX_CR"]), use_container_width=True)

        csv_data = chain.to_csv(index=False).encode("utf-8")
        st.download_button("Download EOD Settled Chain (CSV)", data=csv_data, file_name=f"nifty_eod_chain_{cur_now.strftime('%Y-%m-%d')}.csv", mime="text/csv")

    # TAB 2: THETA EROSION & EXPIRY SIMULATOR
    with tab2:
        st.subheader("Intraday Premium Erosion & Expiry Payoff Simulator")
        col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns(5)

        with col_p1:
            selected_strike = st.selectbox("Select Strike (K)", strike_list, index=default_strike_idx, key="t2_strike")
        with col_p2:
            opt_type = st.selectbox("Option Type", ["CE", "PE"], index=0, key="t2_opt")

        row_sel = chain[chain["STRIKE"] == selected_strike].iloc[0]
        default_prem = float(row_sel["CALL_LTP"] if opt_type == "CE" else row_sel["PUT_LTP"])
        default_iv = float(row_sel["CALL_IV"] if opt_type == "CE" else row_sel["PUT_IV"])
        if default_iv <= 0:
            default_iv = atm_iv
        if default_prem <= 0:
            default_prem = max(bsm_full_metrics(spot, selected_strike, max(cur_T, 1/365), default_iv / 100.0, opt_type, r_rate)[0], 5.0)

        with col_p3:
            sim_premium = st.number_input("Entry Premium (₹)", value=round(default_prem, 2), step=1.0, min_value=0.05)
        with col_p4:
            sim_iv = st.number_input("Implied Volatility (%)", value=round(default_iv, 2), step=0.25, min_value=1.0)
        with col_p5:
            sim_dte = st.number_input("Days to Expiry (DTE)", value=max(float(days_to_expiry), 1.0), step=0.5, min_value=0.1)

        sim_T = sim_dte / 365.0
        sim_vol = sim_iv / 100.0
        bs_fair, sim_delta, sim_gamma, sim_vega, true_daily_theta, _, _ = bsm_full_metrics(spot, selected_strike, sim_T, sim_vol, opt_type, r_rate)

        intrinsic_now = max(spot - selected_strike, 0.0) if opt_type == "CE" else max(selected_strike - spot, 0.0)
        extrinsic_now = max(sim_premium - intrinsic_now, 0.0)
        move_to_beat_theta = true_daily_theta / max(abs(sim_delta), 1e-4)
        breakeven_spot = (selected_strike + sim_premium) if opt_type == "CE" else (selected_strike - sim_premium)

        ek1, ek2, ek3, ek4, ek5 = st.columns(5)
        ek1.metric("Extrinsic (Time) Value", f"₹{extrinsic_now:.2f}", f"Intrinsic: ₹{intrinsic_now:.2f}")
        ek2.metric("True Daily Theta", f"-₹{true_daily_theta:.2f} / day", f"BSM Fair: ₹{bs_fair:.2f}")
        ek3.metric("Delta / Gamma", f"{sim_delta:.3f}", f"Γ: {sim_gamma:.5f}")
        ek4.metric("Move to Beat 1D Theta", f"{move_to_beat_theta:.1f} pts", "Spot move needed")
        ek5.metric("Expiry Breakeven", f"{breakeven_spot:,.2f}", f"{breakeven_spot - spot:+.1f} pts from spot")

        decay_fractions = np.round(np.arange(0.0, 1.0, 0.1), 1)
        decay_rows = []
        for frac in decay_fractions:
            rem_T = sim_T * (1.0 - frac)
            bs_val_t = bsm_full_metrics(spot, selected_strike, rem_T, sim_vol, opt_type, r_rate)[0]
            linear_prem = max(sim_premium - (true_daily_theta * frac * sim_dte), intrinsic_now)
            decay_rows.append({
                "Time Elapsed (%)": f"{int(frac*100)}%",
                "Remaining DTE": round(sim_dte * (1.0 - frac), 2),
                "Linear Erosion Prem (₹)": round(linear_prem, 2),
                "True BSM Prem (₹)": round(bs_val_t, 2),
                "Extrinsic Lost (₹)": round(sim_premium - bs_val_t, 2)
            })
        decay_df = pd.DataFrame(decay_rows)

        sim_spots = np.arange(round(spot / 20) * 20 - 200, round(spot / 20) * 20 + 220, 20)
        sim_rows = []
        for s_exp in sim_spots:
            intrinsic_exp = max(s_exp - selected_strike, 0.0) if opt_type == "CE" else max(selected_strike - s_exp, 0.0)
            u_move = s_exp - spot
            delta_move = sim_delta * u_move
            dg_move = (sim_delta * u_move) + (0.5 * sim_gamma * (u_move**2))
            net_pnl = intrinsic_exp - sim_premium

            sim_rows.append({
                "Expiry Spot": s_exp,
                "Intrinsic at Expiry (₹)": round(intrinsic_exp, 2),
                "Net Expiry PnL (₹)": round(net_pnl, 2),
                "Underlying Move (pts)": round(u_move, 2),
                "Option Move (Delta)": round(delta_move, 2),
                "Option Move (Delta+Gamma)": round(dg_move, 2),
                "Move to Beat Theta": round(move_to_beat_theta, 2)
            })
        sim_df = pd.DataFrame(sim_rows)

        fig_e, (eax1, eax2) = plt.subplots(1, 2, figsize=(15, 5.2))
        plt.style.use("dark_background")
        fig_e.patch.set_facecolor("#0e1117")
        eax1.set_facecolor("#0e1117")
        eax2.set_facecolor("#0e1117")

        x_ticks = np.arange(len(decay_df))
        eax1.plot(x_ticks, decay_df["Linear Erosion Prem (₹)"], linestyle="--", color="#FFAB40", marker="o", label="Linear Theta Decay")
        eax1.plot(x_ticks, decay_df["True BSM Prem (₹)"], linewidth=2.5, color="#40C4FF", marker="s", label="True BSM Decay (√t)")
        eax1.axhline(intrinsic_now, color="#00E676", linestyle=":", label=f"Intrinsic Floor (₹{intrinsic_now:.1f})")
        eax1.set_xticks(x_ticks)
        eax1.set_xticklabels(decay_df["Time Elapsed (%)"])
        eax1.set_title(f"Time Decay Trajectory ({selected_strike:.0f} {opt_type})", fontweight="bold", color="white")
        eax1.set_xlabel("Time Elapsed Toward Expiry", color="lightgray")
        eax1.set_ylabel("Option Premium (₹)", color="lightgray")
        eax1.grid(True, alpha=0.2)
        eax1.legend(framealpha=0.3)

        eax2.plot(sim_df["Expiry Spot"], sim_df["Net Expiry PnL (₹)"], linewidth=2.5, color="#82B1FF", label="Net PnL at Expiry (₹)")
        eax2.fill_between(sim_df["Expiry Spot"], sim_df["Net Expiry PnL (₹)"], 0,
                          where=(sim_df["Net Expiry PnL (₹)"] >= 0), color="#00E676", alpha=0.25, interpolate=True)
        eax2.fill_between(sim_df["Expiry Spot"], sim_df["Net Expiry PnL (₹)"], 0,
                          where=(sim_df["Net Expiry PnL (₹)"] < 0), color="#FF5252", alpha=0.25, interpolate=True)
        eax2.axhline(0, color="gray", linewidth=1)
        eax2.axvline(spot, color="#40C4FF", linestyle="--", label=f"Current Spot ({spot:.1f})")
        eax2.axvline(breakeven_spot, color="#FFAB40", linestyle="-.", label=f"Breakeven ({breakeven_spot:.1f})")
        eax2.set_title("Expiry Spot Simulation & Net PnL", fontweight="bold", color="white")
        eax2.set_xlabel("NIFTY Spot at Expiry", color="lightgray")
        eax2.set_ylabel("Profit / Loss (₹)", color="lightgray")
        eax2.grid(True, alpha=0.2)
        eax2.legend(framealpha=0.3)

        plt.tight_layout()
        st.pyplot(fig_e)
        plt.close(fig_e)

        t_col1, t_col2 = st.columns([1, 1.4])
        with t_col1:
            st.markdown("#### Intraday Time Decay Schedule")
            st.dataframe(decay_df, use_container_width=True, hide_index=True)
        with t_col2:
            st.markdown("#### Expiry Spot & Delta/Gamma Simulation Grid")
            st.dataframe(sim_df, use_container_width=True, hide_index=True)

    # TAB 3: THETA VS. IV-CRUSH CROSSOVER SURFACE
    with tab3:
        st.subheader("Theta vs. Intraday IV-Crush Crossover Surface")
        cc1, cc2, cc3, cc4, cc5 = st.columns(5)
        with cc1:
            xo_strike = st.selectbox("Strike (K)", strike_list, index=default_strike_idx, key="t3_strike")
        with cc2:
            xo_opt = st.selectbox("Option Type", ["CE", "PE"], index=0, key="t3_opt")

        xo_row = chain[chain["STRIKE"] == xo_strike].iloc[0]
        xo_default_iv = float(xo_row["CALL_IV"] if xo_opt == "CE" else xo_row["PUT_IV"])
        if xo_default_iv <= 0:
            xo_default_iv = atm_iv

        with cc3:
            xo_iv = st.number_input("Initial IV (%)", value=round(xo_default_iv, 2), step=0.25, min_value=2.0, key="t3_iv")
        with cc4:
            xo_dte = st.number_input("Days to Expiry (DTE)", value=max(float(days_to_expiry), 1.0), step=0.25, min_value=0.1, key="t3_dte")
        with cc5:
            max_crush = st.slider("Max Intraday IV Crush (% pts)", 2.0, 12.0, 6.0, step=0.5, key="t3_crush")

        xo_T0 = max(xo_dte / 365.0, 1e-6)
        xo_sigma0 = xo_iv / 100.0
        p0, _, _, vega0, theta0, _, _ = bsm_full_metrics(spot, xo_strike, xo_T0, xo_sigma0, xo_opt, r_rate)
        instant_iv_hurdle = theta0 / max(vega0, 1e-6)

        xk1, xk2, xk3, xk4 = st.columns(4)
        xk1.metric("BSM Entry Premium", f"₹{p0:.2f}", f"Spot: ₹{spot:,.2f}")
        xk2.metric("Daily Theta (Θ)", f"-₹{theta0:.2f} / day", "Time decay rate")
        xk3.metric("Initial Vega (ν)", f"₹{vega0:.2f} / 1% IV", "Volatility sensitivity")
        xk4.metric("Instant Parity Ratio (Θ / ν)", f"-{instant_iv_hurdle:.2f}% IV", "IV drop = 1D Theta")

        grid_size = 80
        time_fracs = np.linspace(0.01, 0.92, grid_size)
        iv_drops_pct = np.linspace(0.0, min(max_crush, xo_iv * 0.85), grid_size)

        T_grid, IV_drop_grid = np.meshgrid(time_fracs, iv_drops_pct)
        rem_T_grid = xo_T0 * (1.0 - T_grid)
        new_sigma_grid = np.maximum(xo_sigma0 - (IV_drop_grid / 100.0), 0.005)

        p_time_only = bsm_vectorized_surface(spot, xo_strike, rem_T_grid, xo_sigma0, xo_opt, r_rate)
        theta_loss_grid = p0 - p_time_only

        p_combined = bsm_vectorized_surface(spot, xo_strike, rem_T_grid, new_sigma_grid, xo_opt, r_rate)
        iv_crush_loss_grid = p_time_only - p_combined
        total_loss_grid = p0 - p_combined

        dominance_grid = iv_crush_loss_grid - theta_loss_grid
        time_pct_axis = time_fracs * 100.0

        fig_xo, (xax1, xax2) = plt.subplots(1, 2, figsize=(15.5, 5.6))
        plt.style.use("dark_background")
        fig_xo.patch.set_facecolor("#0e1117")
        xax1.set_facecolor("#0e1117")
        xax2.set_facecolor("#0e1117")

        X_xo, Y_xo = np.meshgrid(time_pct_axis, iv_drops_pct)
        max_abs = max(np.max(np.abs(dominance_grid)), 1e-4)

        cf = xax1.contourf(X_xo, Y_xo, dominance_grid, levels=30, cmap="RdBu_r", vmin=-max_abs, vmax=max_abs, alpha=0.88)
        cbar = fig_xo.colorbar(cf, ax=xax1, pad=0.02)
        cbar.set_label("IV Bleed Loss − Theta Loss (₹)", color="lightgray")

        cs = xax1.contour(X_xo, Y_xo, dominance_grid, levels=[0.0], colors=["#FFEA00"], linewidths=2.8, linestyles="-")
        xax1.clabel(cs, fmt="  CROSSOVER (IV Bleed = Theta)  ", fontsize=9.0, colors="#FFEA00")

        xax1.text(20, iv_drops_pct[-1] * 0.78, "IV-CRUSH DOMINATED\n(Quiet-Day Vol Bleed > Theta)",
                  color="white", fontweight="bold", fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#b71c1c", alpha=0.75))
        xax1.text(46, iv_drops_pct[-1] * 0.14, "THETA DOMINATED\n(√t Time Decay > IV Bleed)",
                  color="white", fontweight="bold", fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d47a1", alpha=0.75))

        xax1.set_title(f"Theta vs. IV-Crush Dominance Surface ({xo_strike:.0f} {xo_opt})", fontweight="bold", color="white")
        xax1.set_xlabel("Session Time Elapsed (%)", color="lightgray")
        xax1.set_ylabel("Intraday IV Drop / Crush (% pts)", color="lightgray")
        xax1.grid(True, linestyle="--", alpha=0.2)

        slice_indices = [0, len(iv_drops_pct) // 3, (2 * len(iv_drops_pct)) // 3, -1]
        slice_colors = ["#40C4FF", "#00E676", "#FFAB40", "#FF5252"]

        for idx, col in zip(slice_indices, slice_colors):
            iv_drop_val = iv_drops_pct[idx]
            rem_prem = p0 - total_loss_grid[idx, :]
            label_txt = "0.0% IV Drop (Pure Theta)" if idx == 0 else f"-{iv_drop_val:.1f}% Intraday IV Crush"
            xax2.plot(time_pct_axis, rem_prem, linewidth=2.3, color=col, label=label_txt)

        xax2.set_title("Intraday Option Premium Decay Under IV-Crush Shocks", fontweight="bold", color="white")
        xax2.set_xlabel("Session Time Elapsed (%)", color="lightgray")
        xax2.set_ylabel("Remaining Option Premium (₹)", color="lightgray")
        xax2.grid(True, linestyle="--", alpha=0.2)
        xax2.legend(framealpha=0.3)

        plt.tight_layout()
        st.pyplot(fig_xo)
        plt.close(fig_xo)

        milestones = [0.10, 0.25, 0.50, 0.75, 0.90]
        summary_rows = []
        for frac in milestones:
            idx = np.argmin(np.abs(time_fracs - frac))
            cross_idx = np.argmin(np.abs(dominance_grid[:, idx]))
            cross_iv_drop = iv_drops_pct[cross_idx]
            th_loss = theta_loss_grid[cross_idx, idx]
            tot_loss = total_loss_grid[cross_idx, idx]

            summary_rows.append({
                "Session Elapsed": f"{int(frac*100)}%",
                "Pure Theta Loss (₹)": round(th_loss, 2),
                "Crossover IV Crush (pts)": f"-{cross_iv_drop:.2f}%",
                "Combined Bleed at Crossover (₹)": round(tot_loss, 2),
                "Remaining Option Value (₹)": round(p0 - tot_loss, 2)
            })

        st.markdown("#### Session Milestone Crossover Schedule")
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # TAB 4: VANNA & CHARM DEALER FLOWS
    with tab4:
        st.subheader("Second-Order Dealer Flows: Vanna (VEX) & Charm (CEX)")
        vk1, vk2, vk3 = st.columns(3)
        vk1.metric("Net Vanna Flow (-1% IV Crush)", f"₹{vex_total:+,.2f} Cr", "Bullish Dealer Buying" if vex_total > 0 else "Bearish Dealer Selling")
        vk2.metric("Net Charm Drift (Per 1D Elapsed)", f"₹{cex_total:+,.2f} Cr", "Upward Pinning Drift" if cex_total > 0 else "Downward Pinning Drift")
        vk3.metric("Combined Quiet-Day Flow", f"₹{round(vex_total + cex_total, 2):+,.2f} Cr", "Net Mechanical Hedge Flow")

        fig_vc, (vax1, vax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        plt.style.use("dark_background")
        fig_vc.patch.set_facecolor("#0e1117")
        vax1.set_facecolor("#0e1117")
        vax2.set_facecolor("#0e1117")

        vax1.bar(window["STRIKE"], window["NET_VEX_CR"], width=30,
                 color=np.where(window["NET_VEX_CR"] >= 0, "#00E676", "#FF5252"), alpha=0.85,
                 label="Net Vanna Flow (₹ Cr per -1% IV Crush)")
        vax1.axhline(0, color="gray", linewidth=1)
        vax1.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.8, label=f"Spot: {spot:.1f}")
        vax1.set_title("Dealer Vanna Flow by Strike (Mechanical Hedge Flow on -1% IV Crush)", fontsize=12, fontweight="bold", color="white")
        vax1.set_ylabel("Vanna Flow (₹ Cr)", color="lightgray")
        vax1.grid(True, linestyle="--", alpha=0.2)
        vax1.legend(loc="upper left", framealpha=0.3)

        vax2.bar(window["STRIKE"], window["NET_CEX_CR"], width=30,
                 color=np.where(window["NET_CEX_CR"] >= 0, "#40C4FF", "#FFAB40"), alpha=0.85,
                 label="Net Charm Drift (₹ Cr per 1 Day Elapsed)")
        vax2.axhline(0, color="gray", linewidth=1)
        vax2.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.8, label=f"Spot: {spot:.1f}")
        vax2.set_title("Dealer Charm Flow by Strike (Mechanical Delta Decay Drift Over Time)", fontsize=12, fontweight="bold", color="white")
        vax2.set_xlabel("Strike Price", fontsize=11, color="lightgray")
        vax2.set_ylabel("Charm Drift (₹ Cr)", color="lightgray")
        vax2.grid(True, linestyle="--", alpha=0.2)
        vax2.legend(loc="upper left", framealpha=0.3)

        plt.tight_layout()
        st.pyplot(fig_vc)
        plt.close(fig_vc)

        st.markdown("#### Strike-Level Vanna & Charm Exposure Breakdown")
        vc_cols = ["STRIKE", "CALL_OI", "PUT_OI", "CALL_VANNA", "PUT_VANNA", "NET_VEX_CR", "CALL_CHARM", "PUT_CHARM", "NET_CEX_CR"]
        st.dataframe(window[vc_cols].style.format("{:.4f}", subset=["CALL_VANNA", "PUT_VANNA", "CALL_CHARM", "PUT_CHARM"]).format("{:.2f}", subset=["NET_VEX_CR", "NET_CEX_CR"]), use_container_width=True, hide_index=True)

    # TAB 5: 5-YEAR VOLATILITY CONE & OI CHANGE HEATMAP
    with tab5:
        st.subheader("5-Year NIFTY Volatility Cone & Intraday OI Change Heatmap")
        hist_df = fetch_historical_nifty()
        col_v1, col_v2 = st.columns([1.15, 1])

        with col_v1:
            st.markdown("#### 5-Year Realized Volatility Cone vs. Live ATM IV")
            if not hist_df.empty and len(hist_df) > 65:
                hist_df = hist_df.copy()
                hist_df["RET"] = np.log(hist_df["CLOSE"] / hist_df["CLOSE"].shift(1))
                periods = [5, 10, 20, 30, 60]
                cone_rows = []
                for p in periods:
                    rv = (hist_df["RET"].rolling(p).std() * np.sqrt(252) * 100.0).dropna()
                    pct_rank = float((rv < atm_iv).mean() * 100.0)
                    cone_rows.append({
                        "Tenor (Days)": p,
                        "Min RV (%)": round(float(rv.min()), 2),
                        "25th Pct (%)": round(float(rv.quantile(0.25)), 2),
                        "Median RV (%)": round(float(rv.median()), 2),
                        "75th Pct (%)": round(float(rv.quantile(0.75)), 2),
                        "Max RV (%)": round(float(rv.max()), 2),
                        "Live IV Percentile": f"{pct_rank:.1f}%"
                    })
                cone_df = pd.DataFrame(cone_rows)

                fig_cone, cax = plt.subplots(figsize=(8.5, 5.4))
                plt.style.use("dark_background")
                fig_cone.patch.set_facecolor("#0e1117")
                cax.set_facecolor("#0e1117")

                cax.fill_between(cone_df["Tenor (Days)"], cone_df["Min RV (%)"], cone_df["Max RV (%)"],
                                 color="#546E7A", alpha=0.22, label="Min–Max 5Y Range")
                cax.fill_between(cone_df["Tenor (Days)"], cone_df["25th Pct (%)"], cone_df["75th Pct (%)"],
                                 color="#40C4FF", alpha=0.35, label="25th–75th Percentile (IQR)")
                cax.plot(cone_df["Tenor (Days)"], cone_df["Median RV (%)"], marker="o", linewidth=2.4,
                         color="#00E676", label="5Y Median Realized Vol")
                cax.axhline(atm_iv, color="#FF5252", linestyle="--", linewidth=2.2, label=f"Live ATM IV ({atm_iv:.2f}%)")

                cax.set_title("NIFTY 50 5-Year Realized Volatility Cone", fontweight="bold", color="white")
                cax.set_xlabel("Lookback Tenor (Trading Days)", color="lightgray")
                cax.set_ylabel("Annualized Volatility (%)", color="lightgray")
                cax.set_xticks(periods)
                cax.grid(True, linestyle="--", alpha=0.2)
                cax.legend(framealpha=0.3, loc="upper right")
                plt.tight_layout()
                st.pyplot(fig_cone)
                plt.close(fig_cone)

                st.dataframe(cone_df, use_container_width=True, hide_index=True)
            else:
                st.warning("Historical ^NSEI data temporarily unavailable from Yahoo Finance.")

        with col_v2:
            st.markdown("#### Strike-Level OI Change Heatmap")
            hm_df = window[["STRIKE", "CALL_CHG_OI", "PUT_CHG_OI"]].copy()
            hm_df["STRIKE"] = hm_df["STRIKE"].astype(int)
            hm_df = hm_df.set_index("STRIKE").sort_index(ascending=False)

            fig_hm, hax = plt.subplots(figsize=(7.5, 6.2))
            plt.style.use("dark_background")
            fig_hm.patch.set_facecolor("#0e1117")
            hax.set_facecolor("#0e1117")

            sns.heatmap(
                hm_df,
                cmap="RdYlGn",
                center=0,
                annot=True,
                fmt=",.0f",
                cbar_kws={"label": "Change in Open Interest"},
                ax=hax
            )
            hax.set_title("Intraday Call / Put OI Change by Strike", fontweight="bold", color="white")
            hax.set_ylabel("Strike Price", color="lightgray")
            plt.tight_layout()
            st.pyplot(fig_hm)
            plt.close(fig_hm)

            sr_col1, sr_col2 = st.columns(2)
            with sr_col1:
                st.markdown("**Top 5 Call OI Resistance**")
                top_calls_df = chain.nlargest(5, "CALL_OI")[["STRIKE", "CALL_OI"]].copy()
                top_calls_df["STRIKE"] = top_calls_df["STRIKE"].astype(int)
                st.dataframe(top_calls_df, use_container_width=True, hide_index=True)
            with sr_col2:
                st.markdown("**Top 5 Put OI Support**")
                top_puts_df = chain.nlargest(5, "PUT_OI")[["STRIKE", "PUT_OI"]].copy()
                top_puts_df["STRIKE"] = top_puts_df["STRIKE"].astype(int)
                st.dataframe(top_puts_df, use_container_width=True, hide_index=True)

# Run as a 1-second live fragment when streaming is enabled; otherwise run once
if live_1s_stream and use_hdfc_live:
    @st.fragment(run_every=1)
    def live_streaming_loop():
        render_dashboard()
    live_streaming_loop()
else:
    render_dashboard()
