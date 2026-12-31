import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

from scipy.stats import norm
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    brier_score_loss
)
from sklearn.model_selection import TimeSeriesSplit


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Quantitative Market Intelligence Engine",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Quantitative Market Intelligence Engine")

st.caption(
    "Research Prototype | NIFTY 50 & NSE Equities | "
    "Machine Learning & Options Analytics"
)


# ============================================================
# 2. MARKET DATA
# ============================================================

@st.cache_data(ttl=3600)
def download_market_data(ticker, period):

    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        multi_level_index=False
    )

    if df.empty:
        return pd.DataFrame()

    df.columns = [str(c).lower() for c in df.columns]

    df = df.sort_index()

    df = df.dropna(
        subset=["open", "high", "low", "close"]
    )

    return df.copy()


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def create_features(df):

    data = df.copy()

    data["log_ret"] = np.log(data["close"]).diff()

    data["o2c"] = (
        data["close"] / data["open"] - 1
    )

    data["h2l"] = (
        (data["high"] - data["low"]) / data["close"]
    )

    for lag in [1, 2, 3, 5, 10]:

        data[f"ret_lag_{lag}"] = (
            data["log_ret"].shift(lag)
        )

    for period in [10, 30, 60]:

        data[f"sma_{period}_ratio"] = (
            data["close"]
            / data["close"].rolling(period).mean()
            - 1
        )

    for period in [10, 30]:

        data[f"vol_{period}"] = (
            data["log_ret"]
            .rolling(period)
            .std()
            * np.sqrt(252)
        )

    delta = data["close"].diff()

    gains = delta.clip(lower=0).rolling(14).mean()

    losses = (
        -delta.clip(upper=0)
    ).rolling(14).mean()

    rs = gains / losses.replace(0, np.nan)

    data["rsi_14"] = 100 - 100 / (1 + rs)

    if (
        "volume" in data.columns
        and data["volume"].sum() > 0
    ):

        data["volume_change_5"] = (
            data["volume"]
            .pct_change(5)
            .replace([np.inf, -np.inf], np.nan)
        )

    return data.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ============================================================
# 4. MACHINE LEARNING MODELS
# ============================================================

def get_models():

    return {

        "Logistic Regression": Pipeline([

            ("scaler", RobustScaler()),

            ("model", LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=42
            ))

        ]),

        "Random Forest": Pipeline([

            ("scaler", RobustScaler()),

            ("model", RandomForestClassifier(
                n_estimators=150,
                max_depth=5,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))

        ]),

        "Gradient Boosting": Pipeline([

            ("scaler", RobustScaler()),

            ("model", GradientBoostingClassifier(
                n_estimators=100,
                max_depth=2,
                learning_rate=0.05,
                random_state=42
            ))

        ])

    }


# ============================================================
# 5. WALK-FORWARD VALIDATION
# ============================================================

def train_evaluate(
    data,
    feature_cols,
    target_col,
    horizon
):

    dataset = data.dropna(
        subset=feature_cols + [target_col]
    ).copy()

    if len(dataset) < 300:

        raise ValueError(
            "At least 300 valid observations are required."
        )

    holdout_size = max(
        60,
        int(len(dataset) * 0.20)
    )

    train = dataset.iloc[:-holdout_size]

    test = dataset.iloc[-holdout_size:]

    if len(train) < 200:

        raise ValueError(
            "Insufficient training observations."
        )

    tscv = TimeSeriesSplit(
        n_splits=4,
        gap=horizon
    )

    model_scores = []

    for name, pipeline in get_models().items():

        fold_scores = []

        for train_idx, val_idx in tscv.split(train):

            X_train = train[feature_cols].iloc[train_idx]

            y_train = train[target_col].iloc[train_idx]

            X_val = train[feature_cols].iloc[val_idx]

            y_val = train[target_col].iloc[val_idx]

            if y_train.nunique() < 2:
                continue

            model = clone(pipeline)

            model.fit(X_train, y_train.astype(int))

            predictions = model.predict(X_val)

            fold_scores.append(
                f1_score(
                    y_val,
                    predictions,
                    zero_division=0
                )
            )

        mean_score = (
            float(np.mean(fold_scores))
            if fold_scores
            else -1
        )

        model_scores.append({
            "Model": name,
            "CV F1": mean_score
        })

    scores_df = pd.DataFrame(model_scores)

    best_model_name = (
        scores_df
        .sort_values("CV F1", ascending=False)
        .iloc[0]["Model"]
    )

    selected_model = clone(
        get_models()[best_model_name]
    )

    # Purge training observations whose labels overlap
    # the beginning of the holdout period.

    fit_train = train.iloc[:-horizon]

    selected_model.fit(
        fit_train[feature_cols],
        fit_train[target_col].astype(int)
    )

    probabilities = selected_model.predict_proba(
        test[feature_cols]
    )[:, 1]

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    actual = test[target_col].astype(int).values

    report = {

        "Selected Model": best_model_name,

        "Accuracy": accuracy_score(
            actual,
            predictions
        ),

        "F1 Score": f1_score(
            actual,
            predictions,
            zero_division=0
        ),

        "Brier Score": brier_score_loss(
            actual,
            probabilities
        ),

        "ROC-AUC": (
            roc_auc_score(actual, probabilities)
            if len(np.unique(actual)) > 1
            else np.nan
        )

    }

    # Refit using all labelled observations.
    # Latest unlabelled observations are retained
    # separately for current inference.

    final_model = clone(
        get_models()[best_model_name]
    )

    final_model.fit(
        dataset[feature_cols],
        dataset[target_col].astype(int)
    )

    latest_features = (
        data.dropna(subset=feature_cols)
        .iloc[[-1]]
    )

    latest_probability = float(
        final_model.predict_proba(
            latest_features[feature_cols]
        )[0, 1]
    )

    prediction_df = pd.DataFrame({

        "Probability": probabilities,

        "Actual": actual,

        "Predicted": predictions

    }, index=test.index)

    return (
        report,
        prediction_df,
        latest_probability,
        scores_df
    )


# ============================================================
# 6. BLACK-SCHOLES-MERTON GREEKS
# ============================================================

def bsm_greeks(
    S,
    K,
    T,
    sigma,
    r,
    option_type
):

    if min(S, K, T, sigma) <= 0:

        raise ValueError(
            "Spot, strike, maturity and volatility "
            "must be positive."
        )

    sqrt_T = np.sqrt(T)

    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * sqrt_T)

    d2 = d1 - sigma * sqrt_T

    pdf_d1 = norm.pdf(d1)

    if option_type == "CALL":

        delta = norm.cdf(d1)

    else:

        delta = norm.cdf(d1) - 1

    gamma = (
        pdf_d1
        / (S * sigma * sqrt_T)
    )

    vega = (
        S * pdf_d1 * sqrt_T / 100
    )

    vanna = (
        -pdf_d1 * d2 / sigma
    )

    dd1_dT = (
        (r + sigma**2 / 2)
        / (2 * sigma * sqrt_T)
        -
        np.log(S / K)
        / (2 * sigma * T**1.5)
    )

    charm = -pdf_d1 * dd1_dT

    return {

        "delta": delta,

        "gamma": gamma,

        "vega": vega,

        "vanna": vanna,

        "charm": charm

    }


# ============================================================
# 7. DEALER EXPOSURE MODEL
# ============================================================

def calculate_dealer_exposure(
    chain,
    spot,
    T,
    r,
    lot_size
):

    result = chain.copy()

    # Assumed dealer positions:
    # Long calls, short puts.
    # These are not observed institutional inventories.

    for side, sign in [
        ("CALL", 1),
        ("PUT", -1)
    ]:

        greek_values = []

        for _, row in result.iterrows():

            metrics = bsm_greeks(
                spot,
                float(row["STRIKE"]),
                T,
                float(row[f"{side}_IV"]) / 100,
                r,
                side
            )

            greek_values.append(metrics)

        result[f"{side}_DELTA"] = [
            x["delta"] for x in greek_values
        ]

        result[f"{side}_GAMMA"] = [
            x["gamma"] for x in greek_values
        ]

        result[f"{side}_VANNA"] = [
            x["vanna"] for x in greek_values
        ]

        result[f"{side}_CHARM"] = [
            x["charm"] for x in greek_values
        ]

        result[f"{side}_GEX"] = (
            sign
            * result[f"{side}_OI"]
            * result[f"{side}_GAMMA"]
            * lot_size
            * spot**2
            * 0.01
            / 1e7
        )

        result[f"{side}_DEX"] = (
            sign
            * result[f"{side}_OI"]
            * result[f"{side}_DELTA"]
            * lot_size
            * spot
            / 1e7
        )

    result["NET_GEX"] = (
        result["CALL_GEX"]
        + result["PUT_GEX"]
    )

    result["NET_DEX"] = (
        result["CALL_DEX"]
        + result["PUT_DEX"]
    )

    return result


# ============================================================
# 8. VANNA AND CHARM HEDGE SCENARIOS
# ============================================================

def hedge_scenario(
    chain,
    spot,
    T,
    r,
    lot_size,
    iv_change_pp=0,
    days_elapsed=0
):

    remaining_T = max(
        T - days_elapsed / 365.25,
        1e-8
    )

    total_delta_change = 0

    for _, row in chain.iterrows():

        for side, sign in [
            ("CALL", 1),
            ("PUT", -1)
        ]:

            initial_iv = (
                float(row[f"{side}_IV"]) / 100
            )

            shocked_iv = max(
                0.0001,
                initial_iv + iv_change_pp / 100
            )

            old_delta = bsm_greeks(
                spot,
                float(row["STRIKE"]),
                T,
                initial_iv,
                r,
                side
            )["delta"]

            new_delta = bsm_greeks(
                spot,
                float(row["STRIKE"]),
                remaining_T,
                shocked_iv,
                r,
                side
            )["delta"]

            delta_change = (
                sign
                * float(row[f"{side}_OI"])
                * lot_size
                * (new_delta - old_delta)
            )

            total_delta_change += delta_change

    # Opposite of the assumed dealer option-book
    # delta change, expressed as hedge notional.

    hedge_adjustment = (
        -total_delta_change
        * spot
        / 1e7
    )

    return hedge_adjustment


# ============================================================
# 9. SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Engine Controls")

    market_type = st.radio(
        "Select Market",
        [
            "NIFTY 50",
            "Individual NSE Stock"
        ]
    )

    if market_type == "NIFTY 50":

        ticker = "^NSEI"

    else:

        ticker = st.text_input(
            "Enter NSE Ticker",
            value="LICI.NS"
        ).strip().upper()

    period = st.selectbox(
        "Historical Data",
        ["5y", "10y", "max"],
        index=1
    )

    horizon = st.selectbox(
        "Prediction Horizon",
        [1, 5],
        index=0
    )

    probability_threshold = st.slider(
        "Probability Threshold",
        min_value=0.50,
        max_value=0.90,
        value=0.60,
        step=0.01
    )

    st.caption(
        "Predictions are statistical estimates, "
        "not guaranteed trading outcomes."
    )


# ============================================================
# 10. LOAD DATA
# ============================================================

try:

    raw_data = download_market_data(
        ticker,
        period
    )

except Exception as error:

    st.error(
        f"Market data retrieval failed: {error}"
    )

    st.stop()


if raw_data.empty:

    st.error(
        "No market data available. Check the ticker."
    )

    st.stop()


data = create_features(raw_data)

feature_cols = [

    col for col in data.columns

    if col not in [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

]


# ============================================================
# 11. RETURN PREDICTION TARGET
# ============================================================

data["future_return"] = np.log(
    data["close"].shift(-horizon)
    / data["close"]
)

data["direction_target"] = np.where(
    data["future_return"].notna(),
    (data["future_return"] > 0).astype(float),
    np.nan
)


# ============================================================
# 12. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([

    "📊 ML Return Predictions",

    "🌪️ Volatility Regime",

    "📈 Dealer Exposure",

    "🧠 Market Commentary"

])


# ============================================================
# TAB 1: RETURN PREDICTIONS
# ============================================================

latest_probability = None
model_report = None

with tab1:

    st.subheader(
        f"Return Prediction Model: {ticker}"
    )

    try:

        (
            model_report,
            prediction_df,
            latest_probability,
            cv_scores
        ) = train_evaluate(
            data,
            feature_cols,
            "direction_target",
            horizon
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            f"Probability of Positive {horizon}D Return",
            f"{latest_probability:.1%}"
        )

        col2.metric(
            "Selected ML Model",
            model_report["Selected Model"]
        )

        auc = model_report["ROC-AUC"]

        col3.metric(
            "Holdout ROC-AUC",
            f"{auc:.3f}"
            if np.isfinite(auc)
            else "N/A"
        )

        st.markdown("### Model Validation")

        st.dataframe(
            pd.DataFrame([model_report]),
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            "### Walk-Forward Model Comparison"
        )

        st.dataframe(
            cv_scores,
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            "### Historical Holdout Probabilities"
        )

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.plot(
            prediction_df.index,
            prediction_df["Probability"],
            label="Predicted Probability"
        )

        ax.axhline(
            probability_threshold,
            linestyle="--",
            color="green",
            label="Upper Threshold"
        )

        ax.axhline(
            1 - probability_threshold,
            linestyle="--",
            color="red",
            label="Lower Threshold"
        )

        ax.set_ylabel("Probability")

        ax.set_title(
            "Out-of-Sample Return Probabilities"
        )

        ax.legend()

        ax.grid(alpha=0.2)

        st.pyplot(fig)

        plt.close(fig)

        if latest_probability >= probability_threshold:

            st.success(
                "The model estimates an elevated "
                "probability of positive returns."
            )

        elif latest_probability <= 1 - probability_threshold:

            st.warning(
                "The model estimates a relatively low "
                "probability of positive returns."
            )

        else:

            st.info(
                "No high-confidence directional "
                "classification."
            )

        if horizon == 5:

            st.caption(
                "Five-day forecasts overlap. "
                "A separate tranche-based execution "
                "backtest is required before interpreting "
                "these probabilities as a trading strategy."
            )

    except Exception as error:

        st.warning(
            f"Return model unavailable: {error}"
        )


# ============================================================
# TAB 2: VOLATILITY REGIME
# ============================================================

volatility_probability = None

with tab2:

    st.subheader(
        "Realised vs Implied Volatility Forecasting"
    )

    st.write(
        "Upload historical implied volatility observations "
        "to train the volatility-regime classifier."
    )

    historical_iv_file = st.file_uploader(
        "Historical ATM IV CSV",
        type=["csv"],
        key="historical_iv"
    )

    st.caption(
        "Required columns: DATE, ATM_IV. "
        "ATM_IV must be expressed in percent."
    )

    if historical_iv_file is not None:

        try:

            iv_data = pd.read_csv(
                historical_iv_file
            )

            iv_data.columns = [
                str(c).strip().upper()
                for c in iv_data.columns
            ]

            required = {"DATE", "ATM_IV"}

            if not required.issubset(iv_data.columns):

                raise ValueError(
                    "CSV requires DATE and ATM_IV."
                )

            iv_data["DATE"] = pd.to_datetime(
                iv_data["DATE"]
            )

            iv_data["ATM_IV"] = pd.to_numeric(
                iv_data["ATM_IV"],
                errors="coerce"
            )

            iv_data = (
                iv_data
                .set_index("DATE")
                .sort_index()
            )

            vol_data = data.join(
                iv_data[["ATM_IV"]],
                how="left"
            )

            future_squared_returns = sum(

                vol_data["log_ret"]
                .shift(-i)
                .pow(2)

                for i in range(
                    1,
                    horizon + 1
                )

            )

            vol_data["FUTURE_RV"] = (
                np.sqrt(
                    252
                    * future_squared_returns
                    / horizon
                )
                * 100
            )

            vol_data["rv_target"] = np.where(

                vol_data["FUTURE_RV"].notna()
                & vol_data["ATM_IV"].notna(),

                (
                    vol_data["FUTURE_RV"]
                    > vol_data["ATM_IV"]
                ).astype(float),

                np.nan
            )

            vol_features = (
                feature_cols + ["ATM_IV"]
            )

            (
                vol_report,
                vol_predictions,
                volatility_probability,
                vol_cv
            ) = train_evaluate(
                vol_data,
                vol_features,
                "rv_target",
                horizon
            )

            st.metric(
                f"P(Realised Volatility > IV) "
                f"over {horizon} Days",
                f"{volatility_probability:.1%}"
            )

            st.dataframe(
                pd.DataFrame([vol_report]),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Future realised volatility is estimated "
                "from the root mean square of daily log "
                "returns. IV maturity and timestamps must "
                "be comparable."
            )

        except Exception as error:

            st.warning(
                f"Volatility model unavailable: {error}"
            )

    else:

        st.info(
            "Historical implied volatility data is "
            "required for this model."
        )


# ============================================================
# TAB 3: OPTIONS EXPOSURE
# ============================================================

dealer_results = None
dealer_metrics = None

with tab3:

    st.subheader(
        "Gamma, Delta, Vanna and Charm Analytics"
    )

    option_file = st.file_uploader(
        "Upload Cleaned Option Chain CSV",
        type=["csv"],
        key="option_chain"
    )

    st.caption(
        "Required columns: STRIKE, CALL_OI, PUT_OI, "
        "CALL_IV, PUT_IV."
    )

    if option_file is not None:

        try:

            chain = pd.read_csv(option_file)

            chain.columns = [
                str(c).strip().upper()
                for c in chain.columns
            ]

            required_cols = [
                "STRIKE",
                "CALL_OI",
                "PUT_OI",
                "CALL_IV",
                "PUT_IV"
            ]

            for col in required_cols:

                if col not in chain.columns:

                    raise ValueError(
                        f"Missing column: {col}"
                    )

                chain[col] = pd.to_numeric(
                    chain[col],
                    errors="coerce"
                )

            chain = chain.dropna(
                subset=required_cols
            )

            chain = chain[
                (chain["STRIKE"] > 0)
                & (chain["CALL_OI"] >= 0)
                & (chain["PUT_OI"] >= 0)
                & (chain["CALL_IV"] > 0)
                & (chain["PUT_IV"] > 0)
            ].copy()

            if chain.empty:

                raise ValueError(
                    "No valid option-chain rows."
                )

            if chain["STRIKE"].duplicated().any():

                raise ValueError(
                    "Duplicate strikes detected. "
                    "Upload one expiry at a time."
                )

            spot = st.number_input(
                "Underlying Spot",
                min_value=1.0,
                value=float(
                    raw_data["close"].iloc[-1]
                )
            )

            lot_size = st.number_input(
                "Contract Lot Size",
                min_value=1,
                value=65
            )

            days_to_expiry = st.number_input(
                "Calendar Days to Expiry",
                min_value=0.01,
                value=5.0
            )

            risk_free_rate = st.number_input(
                "Risk-Free Rate (%)",
                value=6.5
            ) / 100

            T = days_to_expiry / 365.25

            dealer_results = calculate_dealer_exposure(
                chain,
                spot,
                T,
                risk_free_rate,
                lot_size
            )

            net_gex = float(
                dealer_results["NET_GEX"].sum()
            )

            net_dex = float(
                dealer_results["NET_DEX"].sum()
            )

            vanna_flow = hedge_scenario(
                chain,
                spot,
                T,
                risk_free_rate,
                lot_size,
                iv_change_pp=-1
            )

            charm_flow = hedge_scenario(
                chain,
                spot,
                T,
                risk_free_rate,
                lot_size,
                days_elapsed=min(
                    1,
                    days_to_expiry * 0.99
                )
            )

            dealer_metrics = {

                "GEX": net_gex,

                "DEX": net_dex,

                "Vanna": vanna_flow,

                "Charm": charm_flow

            }

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Net GEX (₹ Cr / 1% Move)",
                f"{net_gex:,.2f}"
            )

            c2.metric(
                "Dealer-Book DEX (₹ Cr)",
                f"{net_dex:,.2f}"
            )

            c3.metric(
                "IV -1pp Hedge Adjustment (₹ Cr)",
                f"{vanna_flow:+,.2f}"
            )

            c4.metric(
                "1D Hedge Adjustment (₹ Cr)",
                f"{charm_flow:+,.2f}"
            )

            st.markdown(
                "### Gamma Exposure by Strike"
            )

            fig, ax = plt.subplots(
                figsize=(12, 5)
            )

            ax.bar(
                dealer_results["STRIKE"] - 10,
                dealer_results["CALL_GEX"],
                width=20,
                label="Call GEX"
            )

            ax.bar(
                dealer_results["STRIKE"] + 10,
                dealer_results["PUT_GEX"],
                width=20,
                label="Put GEX"
            )

            ax.axvline(
                spot,
                linestyle="--",
                color="black",
                label="Spot"
            )

            ax.set_xlabel("Strike Price")

            ax.set_ylabel(
                "GEX (₹ Crores per 1% Move)"
            )

            ax.legend()

            ax.grid(alpha=0.2)

            st.pyplot(fig)

            plt.close(fig)

            st.dataframe(
                dealer_results[
                    [
                        "STRIKE",
                        "CALL_GEX",
                        "PUT_GEX",
                        "NET_GEX",
                        "NET_DEX"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            st.warning(
                "Dealer positions are assumed, not "
                "observed. Open interest alone does not "
                "identify actual institutional inventories."
            )

        except Exception as error:

            st.error(
                f"Options analysis error: {error}"
            )

    else:

        st.info(
            "Upload a matching option-chain CSV "
            "to enable dealer exposure analysis."
        )


# ============================================================
# TAB 4: AUTOMATED MARKET COMMENTARY
# ============================================================

with tab4:

    st.subheader(
        "Quantitative Market Commentary"
    )

    st.markdown(
        f"### Current Research Assessment: {ticker}"
    )

    if latest_probability is not None:

        st.write(
            f"The return classifier estimates a "
            f"**{latest_probability:.1%} probability** "
            f"of a positive return over the next "
            f"**{horizon} trading day(s)**."
        )

        if latest_probability >= probability_threshold:

            st.info(
                "The directional model indicates a "
                "higher estimated probability of "
                "positive returns."
            )

        elif latest_probability <= 1 - probability_threshold:

            st.warning(
                "The directional model indicates a "
                "lower estimated probability of "
                "positive returns."
            )

        else:

            st.info(
                "The model does not indicate a "
                "high-confidence directional outcome."
            )

    else:

        st.write(
            "A validated directional estimate "
            "is currently unavailable."
        )

    if volatility_probability is not None:

        st.markdown(
            "### Volatility Assessment"
        )

        st.write(
            f"The volatility classifier estimates "
            f"a **{volatility_probability:.1%} "
            f"probability** that future realised "
            f"volatility exceeds current implied "
            f"volatility."
        )

    else:

        st.write(
            "Volatility-regime probability is unavailable "
            "without sufficient historical IV data."
        )

    if dealer_metrics is not None:

        st.markdown(
            "### Dealer Positioning Assessment"
        )

        gex = dealer_metrics["GEX"]

        if gex > 0:

            st.write(
                "The assumed dealer book has positive "
                "net gamma exposure. Under delta-neutral "
                "hedging assumptions, this could create "
                "countercyclical hedging pressure."
            )

        elif gex < 0:

            st.write(
                "The assumed dealer book has negative "
                "net gamma exposure. Under delta-neutral "
                "hedging assumptions, this could create "
                "procyclical hedging pressure."
            )

        else:

            st.write(
                "Estimated aggregate gamma exposure "
                "is approximately neutral."
            )

        st.write(
            f"Under a one-percentage-point IV decline, "
            f"the model estimates a hedge-notional "
            f"adjustment of "
            f"₹{dealer_metrics['Vanna']:+,.2f} crore."
        )

        st.write(
            f"Under the time-decay scenario, "
            f"the model estimates a hedge-notional "
            f"adjustment of "
            f"₹{dealer_metrics['Charm']:+,.2f} crore."
        )

    else:

        st.write(
            "Dealer-positioning commentary is unavailable "
            "without a matching option-chain dataset."
        )

    st.divider()

    st.markdown(
        "### Model Risk and Interpretation"
    )

    st.warning(
        "These outputs are statistical and theoretical "
        "estimates. They do not establish actual dealer "
        "positions, guaranteed hedge transactions or "
        "profitable trading opportunities. Model "
        "probabilities require independent calibration "
        "and out-of-sample validation."
    )


# ============================================================
# END OF APPLICATION
# ============================================================
