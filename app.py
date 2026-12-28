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
CRORE = 1e7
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
    days_to_tuesday = (1 - today_date.weekday()) % 7
    candidate_expiry = today_date + timedelta(days=days_to_tuesday)

    if candidate_expiry.strftime("%Y-%m-%d") in NSE_HOLIDAYS:
        candidate_expiry -= timedelta(days=1)

    cutoff_dt = datetime(candidate_expiry.year, candidate_expiry.month, candidate_expiry.day, 15, 30, 0, tzinfo=IST)
    if current_dt > cutoff_dt:
        next_tuesday = candidate_expiry + timedelta(days=7)
        while next_tuesday.weekday() != 1:
            next_tuesday += timedelta(days=1)
        candidate_expiry = next_tuesday - timedelta(days=1) if next_tuesday.strftime("%Y-%m-%d") in NSE_HOLIDAYS else next_tuesday

    return candidate_expiry

# ----------------------------------------------------------------------
# CLOSED-FORM BSM ENGINE, LIVE IV SOLVER & SCENARIO REPRICING
# ----------------------------------------------------------------------
def bsm_full_metrics(S, K, T, sigma, option_type="CE", r=RISK_FREE_RATE):
    opt = option_type.upper()
    if S <= 0 or K <= 0 or sigma <= 0.001 or T <= 1e-7:
        intrinsic = max(S - K, 0.0) if opt == "CE" else max(K - S, 0.0)
        delta = (1.0 if S > K else 0.0) if opt == "CE" else (-1.0 if S < K else 0.0)
        return intrinsic, delta, 0.0, 0.0, 0.0, 0.0, 0.0

    tau = max(T, 1e-7)
    vol = max(sigma, 0.01)
    sqrt_t = np.sqrt(tau)

    d1 = (np.log(S / K) + (r + 0.5 * vol**2) * tau) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (S * vol * sqrt_t)
    vega = S * pdf_d1 * sqrt_t / 100.0
    common_theta = -(S * pdf_d1 * vol) / (2.0 * sqrt_t)

    vanna_1pct = -(pdf_d1 * d2 / vol) * 0.01
    dd1_dT = (r + 0.5 * vol**2) / (2.0 * vol * sqrt_t) - np.log(S / K) / (2.0 * vol * tau**1.5)
    daily_charm = (-pdf_d1 * dd1_dT) / 365.0

    if opt == "CE":
        price = S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
        delta = norm.cdf(d1)
        annual_theta = common_theta - r * K * np.exp(-r * tau) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
        annual_theta = common_theta + r * K * np.exp(-r * tau) * norm.cdf(-d2)

    daily_theta = abs(annual_theta) / 365.0
    return price, delta, gamma, vega, daily_theta, vanna_1pct, daily_charm

def solve_bsm_iv(market_price, S, K, T, option_type="CE", r=RISK_FREE_RATE):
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

def compute_hedge_shift(df, S, T, r, lot, atm_iv_fallback, vol_change_points=0.0, days_elapsed=0.0, spot_change=0.0):
    """Nonlinear BSM repricing for dealer hedge adjustment (₹ Cr notional)."""
    future_T = max(T - days_elapsed / 365.25, 1e-8)
    new_S = S + spot_change
    if new_S <= 0:
        return 0.0
    total = 0.0
    for _, row in df.iterrows():
        K = float(row["STRIKE"])
        for typ, sign in [("CALL", 1.0), ("PUT", -1.0)]:
            raw_iv = float(row[f"{typ}_IV"])
            v = max(raw_iv if raw_iv > 0 else atm_iv_fallback, 1.0) / 100.0
            new_v = max(v + vol_change_points / 100.0, 0.0001)
            opt_code = "CE" if typ == "CALL" else "PE"
            old_delta = bsm_full_metrics(S, K, T, v, opt_code, r)[1]
            new_delta = bsm_full_metrics(new_S, K, future_T, new_v, opt_code, r)[1]
            total -= sign * float(row[f"{typ}_OI"]) * lot * (new_delta - old_delta)
    return total * new_S / CRORE

def net_gex_at_spot(df, S, T, r, lot, atm_iv_fallback):
    total_gex = 0.0
    for _, row in df.iterrows():
        K = float(row["STRIKE"])
        c_iv = max(float(row["CALL_IV"]) if float(row["CALL_IV"]) > 0 else atm_iv_fallback, 1.0) / 100.0
        p_iv = max(float(row["PUT_IV"]) if float(row["PUT_IV"]) > 0 else atm_iv_fallback, 1.0) / 100.0
        c_gam = bsm_full_metrics(S, K, T, c_iv, "CE", r)[2]
        p_gam = bsm_full_metrics(S, K, T, p_iv, "PE", r)[2]
        total_gex += (float(row["CALL_OI"]) * c_gam - float(row["PUT_OI"]) * p_gam) * (S**2) * 0.01 * lot / CRORE
    return total_gex

def find_aggregate_gamma_flip(df, S, T, r, lot, atm_iv_fallback):
    """Finds nearest aggregate Net GEX zero crossing within ±15% of spot via Brent's method."""
    spots = np.linspace(max(1.0, S * 0.85), S * 1.15, 61)
    vals = np.array([net_gex_at_spot(df, s, T, r, lot, atm_iv_fallback) for s in spots])
    roots = []
    for i in range(len(spots) - 1):
        if vals[i] == 0:
            roots.append(float(spots[i]))
        elif vals[i] * vals[i + 1] < 0:
            try:
                root = brentq(lambda x: net_gex_at_spot(df, x, T, r, lot, atm_iv_fallback), spots[i], spots[i + 1])
                roots.append(float(root))
            except Exception:
                pass
    return min(roots, key=lambda x: abs(x - S)) if roots else None

# ----------------------------------------------------------------------
# HDFC INVESTRIGHT SECURITY MASTER & LIVE QUOTE ENGINE
# ----------------------------------------------------------------------
@st.cache_data(ttl=43200)
def load_nifty_security_master(file_path_or_buf="ir-security-master.csv") -> pd.DataFrame:
    df = pd.read_csv(file_path_or_buf, low_memory=False)
    nifty_opt = df[
        (df["exchange"] == "NSE") &
        (df["symbol_name"] == "NIFTY") &
        (df["instrument_segment"] == "OPTIDX")
    ][["security_id", "expiry_date", "strike_price", "option_type", "lot_size", "close_price"]].copy()

    nifty_opt["security_id"] = nifty_opt["security_id"].astype(str).str.strip()
    nifty_opt["strike_price"] = pd.to_numeric(nifty_opt["strike_price"], errors="coerce")
    return nifty_opt.dropna(subset=["strike_price", "expiry_date"])

def fetch_hdfc_batch_ltp(api_key: str, access_token: str, tokens: list[str]) -> dict[str, dict]:
    url = f"{INVESTRIGHT_BASE_URL}/fetch-ltp?api_key={api_key}"
    headers = {
        "Authorization": access_token.strip(),
        "Content-Type": "application/json",
        "User-Agent": DEFAULT_UA
    }
    payload = {"data": [{"exchange": "NSE", "token": str(t)} for t in tokens]}
    resp = requests.put(url, headers=headers, json=payload, timeout=6)
    resp.raise_for_status()
    return {str(item.get("token")): item for item in resp.json().get("data", [])}

def build_hdfc_live_chain(api_key, access_token, sec_master, expiry_date, T, r=RISK_FREE_RATE, oi_reference_df=None):
    spot_map = fetch_hdfc_batch_ltp(api_key, access_token, ["26000"])
    live_spot = float(spot_map.get("26000", {}).get("ltp", 0.0))
    if live_spot <= 0:
        raise ValueError("Could not read NIFTY 50 Spot (token 26000) from HDFC fetch-ltp. Verify Access Token.")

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

    quotes_map = fetch_hdfc_batch_ltp(api_key, access_token, tokens_to_fetch)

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

        c_ltp = float(quotes_map.get(c_tok, {}).get("ltp", 0.0)) or (float(ce_rows.iloc[0]["close_price"]) if not ce_rows.empty else 0.0)
        p_ltp = float(quotes_map.get(p_tok, {}).get("ltp", 0.0)) or (float(pe_rows.iloc[0]["close_price"]) if not pe_rows.empty else 0.0)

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
# FALLBACK SPOT, HISTORICAL DATA & RAW/CLEAN NSE CSV AUTO-PARSER
# ----------------------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_yahoo_spot():
    try:
        spot_df = yf.download("^NSEI", period="5d", interval="1m", progress=False)
        if not spot_df.empty:
            return float(spot_df["Close"].squeeze().dropna().iloc[-1])
    except Exception:
        pass
    return 25459.95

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
    raw_df.columns = [str(c).strip().upper() for c in raw_df.columns]

    if "STRIKE" in raw_df.columns and "CALL_OI" in raw_df.columns and "PUT_OI" in raw_df.columns:
        df = raw_df.copy()
        for col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False), errors="coerce")
        df = df.dropna(subset=["STRIKE"]).replace([np.inf, -np.inf], np.nan).fillna(0).sort_values("STRIKE").drop_duplicates("STRIKE").reset_index(drop=True)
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
            nse_df[col] = pd.to_numeric(
                nse_df[col].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip(),
                errors="coerce"
            )

        nse_df = nse_df.dropna(subset=["STRIKE"]).drop(columns=["CALL_EXTRA", "PUT_EXTRA"], errors="ignore")
        nse_df = nse_df.replace([np.inf, -np.inf], np.nan).fillna(0).sort_values("STRIKE").drop_duplicates("STRIKE").reset_index(drop=True)
        return nse_df, "Raw NSE Option Chain CSV (Auto-Parsed)"

    raise ValueError("Unrecognized CSV format. Please upload a raw 23-column NSE CSV or cleaned option chain CSV.")

def generate_demo_chain(spot, T, r=RISK_FREE_RATE):
    atm = round(spot / 50) * 50
    strikes = np.arange(atm - 1000, atm + 1050, 50)
    rng = np.random.default_rng(42)

    call_oi = np.where(strikes >= atm, rng.integers(40000, 180000, len(strikes)), rng.integers(5000, 35000, len(strikes)))
    put_oi = np.where(strikes <= atm, rng.integers(40000, 190000, len(strikes)), rng.integers(5000, 35000, len(strikes)))

    moneyness = (strikes - spot) / spot
    call_iv = np.clip(14.5 - 25 * moneyness + 80 * (moneyness**2), 9.0, 45.0)
    put_iv = np.clip(14.8 - 30 * moneyness + 90 * (moneyness**2), 9.0, 48.0)

    call_ltp = [bsm_full_metrics(spot, k, T, iv / 100.0, "CE", r)[0] for k, iv in zip(strikes, call_iv)]
    put_ltp = [bsm_full_metrics(spot, k, T, iv / 100.0, "PE", r)[0] for k, iv in zip(strikes, put_iv)]

    return pd.DataFrame({
        "STRIKE": strikes,
        "CALL_OI": call_oi,
        "PUT_OI": put_oi,
        "CALL_CHG_OI": rng.integers(-15000, 35000, len(strikes)),
        "PUT_CHG_OI": rng.integers(-15000, 35000, len(strikes)),
        "CALL_IV": np.round(call_iv, 2),
        "PUT_IV": np.round(put_iv, 2),
        "CALL_LTP": np.round(call_ltp, 2),
        "PUT_LTP": np.round(put_ltp, 2)
    }), "SYNTHETIC DEMONSTRATION CHAIN"

# ----------------------------------------------------------------------
# SIDEBAR CONTROLS (WITH PRIVATE ?admin=1 GATE)
# ----------------------------------------------------------------------
st.sidebar.header("Engine Controls")

is_admin_query = st.query_params.get("admin") == "1"
expected_pass = st.secrets.get("ADMIN_PASS", "ved2026") if hasattr(st, "secrets") else "ved2026"

hdfc_api_key = ""
hdfc_access_token = ""
sec_master_upload = None
use_hdfc_live = False
live_1s_stream = False

if is_admin_query:
    admin_pass_input = st.sidebar.text_input("Admin Passphrase", type="password", key="admin_pass_box")
    if admin_pass_input == expected_pass:
        with st.sidebar.expander("Live Broker Feed (HDFC InvestRight)", expanded=True):
            default_key = st.secrets.get("HDFC_API_KEY", "") if hasattr(st, "secrets") else ""
            hdfc_api_key = st.text_input("API Key", value=default_key, type="password")
            hdfc_access_token = st.text_input("Daily Access Token", value="", type="password", help="Paste daily JWT accessToken")
            sec_master_upload = st.file_uploader("Security Master CSV (Optional if in repo)", type=["csv"], key="sec_master")
            use_hdfc_live = st.toggle("Enable HDFC Live Feed", value=False)
            live_1s_stream = st.toggle("1-Second Live Tick Stream", value=False, disabled=not use_hdfc_live)

uploaded_file = st.sidebar.file_uploader("Upload Raw or Cleaned NSE CSV", type=["csv"])
use_manual_spot = st.sidebar.checkbox("Override Spot Manually (EOD Analysis)", value=False)
manual_spot_val = st.sidebar.number_input("Manual Spot Price (₹)", min_value=1.0, value=25459.95, step=10.0, disabled=not use_manual_spot)
strike_window = st.sidebar.slider("Strike Window (± Points from Spot)", 500, 3000, 1000, step=100)
lot_size = st.sidebar.number_input("Contract Multiplier (Lot Size)", min_value=1, value=NIFTY_LOT_SIZE, step=1)
r_rate = st.sidebar.number_input("Risk-Free Rate (%)", value=6.5, step=0.1) / 100.0

# ----------------------------------------------------------------------
# TIME & EXPIRY SETUP
# ----------------------------------------------------------------------
now = datetime.now(IST)
expiry_date = get_nifty_expiry(now)
days_to_expiry = max((expiry_date - now.date()).days, 0)
expiry_dt = datetime(expiry_date.year, expiry_date.month, expiry_date.day, 15, 30, 0, tzinfo=IST)

uploaded_chain_df = None
uploaded_label = ""
if uploaded_file is not None:
    try:
        uploaded_chain_df, uploaded_label = load_option_chain_csv(uploaded_file)
    except Exception as e:
        st.sidebar.error(str(e))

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
# MAIN ENGINE RENDERER
# ----------------------------------------------------------------------
def render_dashboard():
    cur_now = datetime.now(IST)
    cur_sec = max((expiry_dt - cur_now).total_seconds(), 3600.0)
    cur_T = cur_sec / (365.25 * 86400.0)

    is_demo = False
    if use_hdfc_live and hdfc_api_key and hdfc_access_token and not sec_master_df.empty:
        try:
            chain, spot, data_source_label = build_hdfc_live_chain(
                hdfc_api_key, hdfc_access_token, sec_master_df, expiry_date, cur_T, r_rate, uploaded_chain_df
            )
            if uploaded_chain_df is not None:
                data_source_label += " + Uploaded NSE OI"
        except Exception as e:
            st.sidebar.warning(f"HDFC Live Fallback: {e}")
            spot = manual_spot_val if use_manual_spot else fetch_yahoo_spot()
            chain, data_source_label = generate_demo_chain(spot, cur_T, r_rate)
            is_demo = True
    elif uploaded_chain_df is not None:
        spot = manual_spot_val if use_manual_spot else fetch_yahoo_spot()
        chain = uploaded_chain_df.copy()
        data_source_label = uploaded_label
    else:
        spot = manual_spot_val if use_manual_spot else fetch_yahoo_spot()
        chain, data_source_label = generate_demo_chain(spot, cur_T, r_rate)
        is_demo = True

    if use_manual_spot:
        spot = manual_spot_val

    for opt_col in ["CALL_CHG_OI", "PUT_CHG_OI", "CALL_LTP", "PUT_LTP"]:
        if opt_col not in chain.columns:
            chain[opt_col] = 0.0

    chain["DISTANCE"] = (chain["STRIKE"] - spot).abs()
    atm = chain.loc[chain["DISTANCE"].idxmin()]
    atm_strike = float(atm["STRIKE"])

    pcr = chain["PUT_OI"].sum() / max(chain["CALL_OI"].sum(), 1)
    atm_iv = (float(atm["CALL_IV"]) + float(atm["PUT_IV"])) / 2.0
    atm_iv = 14.5 if atm_iv <= 0 else atm_iv

    # Compute 1st & 2nd Order Greeks
    call_deltas, put_deltas, gammas, vegas, call_thetas = [], [], [], [], []
    call_vannas, put_vannas, call_charms, put_charms = [], [], [], []

    for _, row in chain.iterrows():
        c_iv = max(float(row["CALL_IV"]) if float(row["CALL_IV"]) > 0 else atm_iv, 1.0) / 100.0
        p_iv = max(float(row["PUT_IV"]) if float(row["PUT_IV"]) > 0 else atm_iv, 1.0) / 100.0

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

    chain["CALL_GEX_CR"] = chain["CALL_OI"] * chain["GAMMA"] * (spot**2) * 0.01 * lot_size / CRORE
    chain["PUT_GEX_CR"] = -chain["PUT_OI"] * chain["GAMMA"] * (spot**2) * 0.01 * lot_size / CRORE
    chain["NET_GEX_CR"] = chain["CALL_GEX_CR"] + chain["PUT_GEX_CR"]
    chain["DEX_CR"] = (chain["CALL_OI"] * chain["CALL_DELTA"] + chain["PUT_OI"] * chain["PUT_DELTA"]) * spot * lot_size / CRORE

    chain["CALL_VEX_CR"] = -chain["CALL_OI"] * chain["CALL_VANNA"] * spot * lot_size / CRORE
    chain["PUT_VEX_CR"] = chain["PUT_OI"] * chain["PUT_VANNA"] * spot * lot_size / CRORE
    chain["NET_VEX_CR"] = chain["CALL_VEX_CR"] + chain["PUT_VEX_CR"]

    chain["CALL_CEX_CR"] = chain["CALL_OI"] * chain["CALL_CHARM"] * spot * lot_size / CRORE
    chain["PUT_CEX_CR"] = -chain["PUT_OI"] * chain["PUT_CHARM"] * spot * lot_size / CRORE
    chain["NET_CEX_CR"] = chain["CALL_CEX_CR"] + chain["PUT_CEX_CR"]

    gex_total = round(chain["NET_GEX_CR"].sum(), 2)
    dex_total = round(chain["DEX_CR"].sum(), 2)
    vex_total = round(compute_hedge_shift(chain, spot, cur_T, r_rate, lot_size, atm_iv, vol_change_points=-1.0), 2)
    cex_total = round(compute_hedge_shift(chain, spot, cur_T, r_rate, lot_size, atm_iv, days_elapsed=min(1.0, cur_T * 365.25 * 0.99)), 2)

    call_wall = float(chain.loc[chain["CALL_GEX_CR"].abs().idxmax(), "STRIKE"])
    put_wall = float(chain.loc[chain["PUT_GEX_CR"].abs().idxmax(), "STRIKE"])
    gamma_flip = find_aggregate_gamma_flip(chain, spot, cur_T, r_rate, lot_size, atm_iv)

    # HEADER & TOP KPIS
    st.title("NIFTY 50 Trading Engine")
    st.caption(
        f"Active Expiry: **{expiry_date.strftime('%d %b %Y')}** ({days_to_expiry} DTE) | "
        f"Feed: **{data_source_label}** | Last Updated: **{cur_now.strftime('%H:%M:%S IST')}**"
    )
    st.warning("Research prototype: Open interest does not identify actual dealer inventories. All figures are modelled estimates under an assumed long-call / short-put dealer book — not trade recommendations.")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("NIFTY Spot", f"₹{spot:,.2f}", f"ATM: {atm_strike:.0f} (IV {atm_iv:.1f}%)")
    c2.metric("Net Dealer GEX", f"₹{gex_total:,.2f} Cr", "Long Gamma" if gex_total > 0 else "Short Gamma")
    c3.metric("Dealer Delta (DEX)", f"₹{dex_total:,.2f} Cr", f"PCR: {pcr:.2f}")
    c4.metric("IV -1 pp Hedge Shift", f"₹{vex_total:+,.2f} Cr", "Notional Reprice")
    c5.metric("1D Time Hedge Shift", f"₹{cex_total:+,.2f} Cr", "Notional Reprice")
    c6.metric("Call / Put Walls", f"{call_wall:.0f} / {put_wall:.0f}", f"Flip: {gamma_flip:,.0f}" if gamma_flip is not None else "Flip: N/A")

    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Dealer Gamma Exposure (GEX)",
        "Theta Erosion & Expiry Simulator",
        "Theta vs. IV-Crush Crossover",
        "Vanna & Charm Dealer Flows",
        "Volatility Cone & OI Heatmap",
        "Scenario & Market Commentary"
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
        ax1.bar(window["STRIKE"] - width/2, window["CALL_GEX_CR"], width=width, color="#00E676", alpha=0.85, label="Call Gamma (Assumed Long)")
        ax1.bar(window["STRIKE"] + width/2, window["PUT_GEX_CR"], width=width, color="#FF5252", alpha=0.85, label="Put Gamma (Assumed Short)")
        ax1.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.8, label=f"Spot: {spot:,.1f}")
        ax1.axvline(call_wall, color="#1DE9B6", linestyle=":", linewidth=1.8, label=f"Call Wall: {call_wall:.0f}")
        ax1.axvline(put_wall, color="#FF4081", linestyle=":", linewidth=1.8, label=f"Put Wall: {put_wall:.0f}")
        ax1.set_title("Modelled Dealer Gamma Exposure by Strike (₹ Crores per 1% Move)", fontsize=12, fontweight="bold", color="white")
        ax1.set_ylabel("GEX (₹ Cr)", color="lightgray")
        ax1.grid(True, linestyle="--", alpha=0.2)
        ax1.legend(loc="upper left", framealpha=0.3)

        ax2.plot(window["STRIKE"], window["NET_GEX_CR"], color="#82B1FF", linewidth=2.2, marker="o", markersize=4, label="Net Dealer Gamma")
        ax2.fill_between(window["STRIKE"], window["NET_GEX_CR"], 0, where=(window["NET_GEX_CR"] >= 0), color="#00E676", alpha=0.2, interpolate=True)
        ax2.fill_between(window["STRIKE"], window["NET_GEX_CR"], 0, where=(window["NET_GEX_CR"] < 0), color="#FF5252", alpha=0.2, interpolate=True)
        ax2.axhline(0, color="gray", linestyle="-", linewidth=1.0)
        ax2.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.5)
        if gamma_flip is not None:
            ax2.axvline(gamma_flip, color="#FFAB40", linestyle="-.", linewidth=1.8, label=f"Aggregate Flip: {gamma_flip:,.1f}")

        ax2.set_xlabel("Strike Price", fontsize=11, color="lightgray")
        ax2.set_ylabel("Net GEX (₹ Cr)", color="lightgray")
        ax2.grid(True, linestyle="--", alpha=0.2)
        ax2.legend(loc="upper left", framealpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Option Chain, Implied Volatility & Modelled Exposure")
        display_cols = ["STRIKE", "CALL_LTP", "PUT_LTP", "CALL_IV", "PUT_IV", "CALL_OI", "PUT_OI", "CALL_DELTA", "PUT_DELTA", "GAMMA", "NET_GEX_CR", "DEX_CR"]
        st.dataframe(window[display_cols].style.format("{:.2f}", subset=["CALL_LTP", "PUT_LTP", "CALL_IV", "PUT_IV", "CALL_DELTA", "PUT_DELTA", "NET_GEX_CR", "DEX_CR"]), use_container_width=True, hide_index=True)

        csv_data = chain.to_csv(index=False).encode("utf-8")
        st.download_button("Download Modelled Exposures (CSV)", data=csv_data, file_name=f"nifty_exposures_{cur_now.strftime('%Y-%m-%d')}.csv", mime="text/csv")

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
        decay_df = pd.DataFrame([{
            "Time Elapsed (%)": f"{int(frac*100)}%",
            "Remaining DTE": round(sim_dte * (1.0 - frac), 2),
            "Linear Erosion Prem (₹)": round(max(sim_premium - (true_daily_theta * frac * sim_dte), intrinsic_now), 2),
            "True BSM Prem (₹)": round(bsm_full_metrics(spot, selected_strike, sim_T * (1.0 - frac), sim_vol, opt_type, r_rate)[0], 2),
            "Extrinsic Lost (₹)": round(sim_premium - bsm_full_metrics(spot, selected_strike, sim_T * (1.0 - frac), sim_vol, opt_type, r_rate)[0], 2)
        } for frac in decay_fractions])

        sim_spots = np.arange(round(spot / 20) * 20 - 200, round(spot / 20) * 20 + 220, 20)
        sim_df = pd.DataFrame([{
            "Expiry Spot": s_exp,
            "Intrinsic at Expiry (₹)": round(max(s_exp - selected_strike, 0.0) if opt_type == "CE" else max(selected_strike - s_exp, 0.0), 2),
            "Net Expiry PnL (₹)": round((max(s_exp - selected_strike, 0.0) if opt_type == "CE" else max(selected_strike - s_exp, 0.0)) - sim_premium, 2),
            "Underlying Move (pts)": round(s_exp - spot, 2),
            "Option Move (Delta)": round(sim_delta * (s_exp - spot), 2),
            "Option Move (Delta+Gamma)": round(sim_delta * (s_exp - spot) + 0.5 * sim_gamma * ((s_exp - spot)**2), 2),
            "Move to Beat Theta": round(move_to_beat_theta, 2)
        } for s_exp in sim_spots])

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
        eax1.grid(True, alpha=0.2)
        eax1.legend(framealpha=0.3)

        eax2.plot(sim_df["Expiry Spot"], sim_df["Net Expiry PnL (₹)"], linewidth=2.5, color="#82B1FF", label="Net PnL at Expiry (₹)")
        eax2.fill_between(sim_df["Expiry Spot"], sim_df["Net Expiry PnL (₹)"], 0, where=(sim_df["Net Expiry PnL (₹)"] >= 0), color="#00E676", alpha=0.25, interpolate=True)
        eax2.fill_between(sim_df["Expiry Spot"], sim_df["Net Expiry PnL (₹)"], 0, where=(sim_df["Net Expiry PnL (₹)"] < 0), color="#FF5252", alpha=0.25, interpolate=True)
        eax2.axhline(0, color="gray", linewidth=1)
        eax2.axvline(spot, color="#40C4FF", linestyle="--", label=f"Spot ({spot:.1f})")
        eax2.axvline(breakeven_spot, color="#FFAB40", linestyle="-.", label=f"Breakeven ({breakeven_spot:.1f})")
        eax2.set_title("Expiry Spot Simulation & Net PnL", fontweight="bold", color="white")
        eax2.grid(True, alpha=0.2)
        eax2.legend(framealpha=0.3)

        plt.tight_layout()
        st.pyplot(fig_e)
        plt.close(fig_e)

        t_col1, t_col2 = st.columns([1, 1.4])
        with t_col1:
            st.dataframe(decay_df, use_container_width=True, hide_index=True)
        with t_col2:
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
        xo_default_iv = float(xo_row["CALL_IV"] if xo_opt == "CE" else xo_row["PUT_IV"]) or atm_iv
        with cc3:
            xo_iv = st.number_input("Initial IV (%)", value=round(xo_default_iv, 2), step=0.25, min_value=2.0, key="t3_iv")
        with cc4:
            xo_dte = st.number_input("Days to Expiry (DTE)", value=max(float(days_to_expiry), 1.0), step=0.25, min_value=0.1, key="t3_dte")
        with cc5:
            max_crush = st.slider("Max Intraday IV Crush (% pts)", 2.0, 12.0, 6.0, step=0.5, key="t3_crush")

        xo_T0 = max(xo_dte / 365.0, 1e-6)
        xo_sigma0 = xo_iv / 100.0
        p0, _, _, vega0, theta0, _, _ = bsm_full_metrics(spot, xo_strike, xo_T0, xo_sigma0, xo_opt, r_rate)
        grid_size = 80
        time_fracs = np.linspace(0.01, 0.92, grid_size)
        iv_drops_pct = np.linspace(0.0, min(max_crush, xo_iv * 0.85), grid_size)
        T_grid, IV_drop_grid = np.meshgrid(time_fracs, iv_drops_pct)
        rem_T_grid = xo_T0 * (1.0 - T_grid)
        new_sigma_grid = np.maximum(xo_sigma0 - (IV_drop_grid / 100.0), 0.005)
        p_time_only = bsm_vectorized_surface(spot, xo_strike, rem_T_grid, xo_sigma0, xo_opt, r_rate)
        theta_loss_grid = p0 - p_time_only
        p_combined = bsm_vectorized_surface(spot, xo_strike, rem_T_grid, new_sigma_grid, xo_opt, r_rate)
        dominance_grid = (p_time_only - p_combined) - theta_loss_grid
        total_loss_grid = p0 - p_combined

        fig_xo, (xax1, xax2) = plt.subplots(1, 2, figsize=(15.5, 5.6))
        plt.style.use("dark_background")
        fig_xo.patch.set_facecolor("#0e1117")
        xax1.set_facecolor("#0e1117")
        xax2.set_facecolor("#0e1117")
        X_xo, Y_xo = np.meshgrid(time_fracs * 100.0, iv_drops_pct)
        max_abs = max(np.max(np.abs(dominance_grid)), 1e-4)
        cf = xax1.contourf(X_xo, Y_xo, dominance_grid, levels=30, cmap="RdBu_r", vmin=-max_abs, vmax=max_abs, alpha=0.88)
        fig_xo.colorbar(cf, ax=xax1, pad=0.02, label="IV Bleed Loss − Theta Loss (₹)")
        cs = xax1.contour(X_xo, Y_xo, dominance_grid, levels=[0.0], colors=["#FFEA00"], linewidths=2.8)
        xax1.clabel(cs, fmt="  CROSSOVER  ", fontsize=9.0, colors="#FFEA00")
        xax1.set_title(f"Theta vs. IV-Crush Dominance ({xo_strike:.0f} {xo_opt})", fontweight="bold", color="white")
        xax1.set_xlabel("Session Time Elapsed (%)", color="lightgray")
        xax1.set_ylabel("Intraday IV Drop (% pts)", color="lightgray")

        for idx, col in zip([0, grid_size // 3, (2 * grid_size) // 3, -1], ["#40C4FF", "#00E676", "#FFAB40", "#FF5252"]):
            xax2.plot(time_fracs * 100.0, p0 - total_loss_grid[idx, :], linewidth=2.3, color=col, label=f"-{iv_drops_pct[idx]:.1f}% IV Drop")
        xax2.set_title("Premium Decay Under IV-Crush Shocks", fontweight="bold", color="white")
        xax2.set_xlabel("Session Time Elapsed (%)", color="lightgray")
        xax2.set_ylabel("Remaining Premium (₹)", color="lightgray")
        xax2.grid(True, alpha=0.2)
        xax2.legend(framealpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_xo)
        plt.close(fig_xo)

    # TAB 4: VANNA & CHARM DEALER FLOWS
    with tab4:
        st.subheader("Second-Order Dealer Flows: Vanna (VEX) & Charm (CEX)")
        vk1, vk2, vk3 = st.columns(3)
        vk1.metric("IV -1 pp Hedge Shift (Nonlinear)", f"₹{vex_total:+,.2f} Cr")
        vk2.metric("1D Time Hedge Shift (Nonlinear)", f"₹{cex_total:+,.2f} Cr")
        vk3.metric("Combined Quiet-Day Flow", f"₹{round(vex_total + cex_total, 2):+,.2f} Cr")

        fig_vc, (vax1, vax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        plt.style.use("dark_background")
        fig_vc.patch.set_facecolor("#0e1117")
        vax1.set_facecolor("#0e1117")
        vax2.set_facecolor("#0e1117")
        vax1.bar(window["STRIKE"], window["NET_VEX_CR"], width=30, color=np.where(window["NET_VEX_CR"] >= 0, "#00E676", "#FF5252"), alpha=0.85)
        vax1.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.8)
        vax1.set_title("Strike-Level Dealer Vanna Flow (-1% IV Crush, ₹ Cr)", fontweight="bold", color="white")
        vax1.grid(True, alpha=0.2)

        vax2.bar(window["STRIKE"], window["NET_CEX_CR"], width=30, color=np.where(window["NET_CEX_CR"] >= 0, "#40C4FF", "#FFAB40"), alpha=0.85)
        vax2.axvline(spot, color="#40C4FF", linestyle="--", linewidth=1.8)
        vax2.set_title("Strike-Level Dealer Charm Drift (1 Day Elapsed, ₹ Cr)", fontweight="bold", color="white")
        vax2.grid(True, alpha=0.2)
        plt.tight_layout()
        st.pyplot(fig_vc)
        plt.close(fig_vc)

    # TAB 5: VOLATILITY CONE & OI CHANGE HEATMAP
    with tab5:
        st.subheader("5-Year NIFTY Volatility Cone & Intraday OI Change Heatmap")
        hist_df = fetch_historical_nifty()
        col_v1, col_v2 = st.columns([1.15, 1])
        with col_v1:
            if not hist_df.empty and len(hist_df) > 65:
                hist_df = hist_df.copy()
                hist_df["RET"] = np.log(hist_df["CLOSE"] / hist_df["CLOSE"].shift(1))
                periods = [5, 10, 20, 30, 60]
                cone_df = pd.DataFrame([{
                    "Tenor (Days)": p,
                    "Min RV (%)": round(float((hist_df["RET"].rolling(p).std() * np.sqrt(252) * 100.0).dropna().min()), 2),
                    "25th Pct (%)": round(float((hist_df["RET"].rolling(p).std() * np.sqrt(252) * 100.0).dropna().quantile(0.25)), 2),
                    "Median RV (%)": round(float((hist_df["RET"].rolling(p).std() * np.sqrt(252) * 100.0).dropna().median()), 2),
                    "75th Pct (%)": round(float((hist_df["RET"].rolling(p).std() * np.sqrt(252) * 100.0).dropna().quantile(0.75)), 2),
                    "Max RV (%)": round(float((hist_df["RET"].rolling(p).std() * np.sqrt(252) * 100.0).dropna().max()), 2),
                } for p in periods])

                fig_cone, cax = plt.subplots(figsize=(8.5, 5.4))
                plt.style.use("dark_background")
                fig_cone.patch.set_facecolor("#0e1117")
                cax.set_facecolor("#0e1117")
                cax.fill_between(cone_df["Tenor (Days)"], cone_df["Min RV (%)"], cone_df["Max RV (%)"], color="#546E7A", alpha=0.22, label="Min–Max 5Y")
                cax.fill_between(cone_df["Tenor (Days)"], cone_df["25th Pct (%)"], cone_df["75th Pct (%)"], color="#40C4FF", alpha=0.35, label="IQR (25th–75th)")
                cax.plot(cone_df["Tenor (Days)"], cone_df["Median RV (%)"], marker="o", linewidth=2.4, color="#00E676", label="5Y Median RV")
                cax.axhline(atm_iv, color="#FF5252", linestyle="--", linewidth=2.2, label=f"Live ATM IV ({atm_iv:.2f}%)")
                cax.set_title("5-Year Realized Volatility Cone", fontweight="bold", color="white")
                cax.legend(framealpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_cone)
                plt.close(fig_cone)
                st.dataframe(cone_df, use_container_width=True, hide_index=True)

        with col_v2:
            hm_df = window[["STRIKE", "CALL_CHG_OI", "PUT_CHG_OI"]].copy()
            hm_df["STRIKE"] = hm_df["STRIKE"].astype(int)
            hm_df = hm_df.set_index("STRIKE").sort_index(ascending=False)
            fig_hm, hax = plt.subplots(figsize=(7.5, 6.2))
            plt.style.use("dark_background")
            fig_hm.patch.set_facecolor("#0e1117")
            hax.set_facecolor("#0e1117")
            sns.heatmap(hm_df, cmap="RdYlGn", center=0, annot=True, fmt=",.0f", ax=hax)
            hax.set_title("Intraday OI Change by Strike", fontweight="bold", color="white")
            plt.tight_layout()
            st.pyplot(fig_hm)
            plt.close(fig_hm)

    # TAB 6: NONLINEAR SCENARIO ANALYSIS & MARKET COMMENTARY
    with tab6:
        st.subheader("Nonlinear Scenario Hedge Repricing")
        s1, s2, s3 = st.columns(3)
        shock = s1.slider("Spot Change (points)", -500, 500, 0, 50)
        iv_shock = s2.slider("IV Change (percentage points)", -5.0, 5.0, -1.0, 0.5)
        elapsed = s3.slider("Elapsed Calendar Days", 0.0, max(0.2, min(5.0, cur_T * 365.25 * 0.99)), min(1.0, cur_T * 365.25 * 0.5), 0.1)

        combined_shift = compute_hedge_shift(chain, spot, cur_T, r_rate, lot_size, atm_iv, iv_shock, elapsed, shock)
        st.metric("Combined Scenario Hedge Adjustment (₹ Cr notional)", f"{combined_shift:+,.2f}")
        st.caption("Negative indicates modelled hedge reduction/selling; positive indicates buying. Represents a change in notional hedge, not guaranteed market turnover.")

        st.divider()
        st.subheader("Rule-Based Market Commentary")
        st.write(f"**Data Source:** {data_source_label}. Spot input: ₹{spot:,.2f}; Expiry: {expiry_date:%d %b %Y}; Remaining time: {cur_T*365.25:.2f} calendar days.")
        regime = "positive" if gex_total > 0 else "negative" if gex_total < 0 else "approximately neutral"
        st.write(f"**Gamma Regime:** Aggregate estimated dealer gamma is **{regime}** (₹{gex_total:,.1f} Cr per 1% spot move). " + ("Under the assumed book, delta hedging tends to oppose spot moves." if gex_total > 0 else "Under the assumed book, delta hedging can reinforce spot moves." if gex_total < 0 else "The net modelled gamma effect is small."))
        st.write(f"**Concentration:** Maximum absolute assumed call gamma is at **{call_wall:,.0f}**; maximum absolute put gamma is at **{put_wall:,.0f}**. These are positioning concentrations, not proven support or resistance.")
        st.write("**Aggregate Gamma Flip:** " + (f"Nearest modelled zero crossing is around **{gamma_flip:,.1f}** (searched over ±15% of spot via Brent's method)." if gamma_flip is not None else "No aggregate zero crossing found within ±15% of current spot."))
        st.write(f"**Volatility Scenario (-1 pp IV):** Implies a notional hedge adjustment of **₹{vex_total:+,.1f} Cr**, holding spot and other inputs constant.")
        st.write(f"**Time Scenario (+1 calendar day):** Implies a notional hedge adjustment of **₹{cex_total:+,.1f} Cr**, holding spot and IV constant.")

        if vex_total * cex_total < 0:
            st.info("**Mixed drivers:** The IV and time scenarios point in opposite directions. Avoid inferring a single directional bias.")
        else:
            st.info("**Aligned drivers:** The IV and time scenarios share the same sign under the model assumptions; this is not a price forecast.")

        if is_demo:
            st.error("Confidence: illustrative only. Open interest and IV are synthetic; commentary should not be used as live market analysis.")
        else:
            st.warning("Confidence: conditional. Uploaded or live OI may be delayed; actual dealer inventory, hedging instruments, and execution are unobserved.")

if live_1s_stream and use_hdfc_live:
    @st.fragment(run_every=1)
    def live_streaming_loop():
        render_dashboard()
    live_streaming_loop()
else:
    render_dashboard()
