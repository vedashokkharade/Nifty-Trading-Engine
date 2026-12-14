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
        candidate_
