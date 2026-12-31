import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit

st.set_page_config(page_title="Quantitative Market Intelligence Engine", page_icon="📈", layout="wide")
st.title("📈 Quantitative Market Intelligence Engine")
st.caption("Research prototype | NIFTY 50 and NSE equities | Not trading advice")

@st.cache_data(ttl=3600)
def download(ticker, period):
    raw=yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False, multi_level_index=False)
    if raw.empty: return pd.DataFrame()
    raw.columns=[str(c).lower() for c in raw.columns]
    return raw.sort_index().dropna(subset=['open','high','low','close']).copy()

def features(raw):
    d=raw.copy()
    d['log_ret']=np.log(d.close).diff()
    d['o2c']=d.close/d.open-1
    d['h2l']=(d.high-d.low)/d.close
    for n in [1,2,3,5,10]: d[f'ret_lag_{n}']=d.log_ret.shift(n)
    for n in [10,30,60]: d[f'sma_{n}_ratio']=d.close/d.close.rolling(n).mean()-1
    for n in [10,30]: d[f'vol_{n}']=d.log_ret.rolling(n).std()*np.sqrt(252)
    delta=d.close.diff(); up=delta.clip(lower=0).rolling(14).mean(); down=(-delta.clip(upper=0)).rolling(14).mean()
    d['rsi_14']=100-100/(1+up/down.replace(0,np.nan))
    if 'volume' in d and d.volume.sum()>0: d['volume_change_5']=d.volume.pct_change(5).replace([np.inf,-np.inf],np.nan)
    return d.replace([np.inf,-np.inf],np.nan)

def models():
    return {
        'Logistic Regression':Pipeline([('scale',RobustScaler()),('model',LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42))]),
        'Random Forest':Pipeline([('scale',RobustScaler()),('model',RandomForestClassifier(n_estimators=150,max_depth=5,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=-1))]),
        'Gradient Boosting':Pipeline([('scale',RobustScaler()),('model',GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=.05,random_state=42))])
    }

def train_evaluate(data,cols,target,horizon,cost_bps):
    d=data.dropna(subset=cols+[target]).copy()
    if len(d)<300: raise ValueError('Need at least 300 valid dated observations; no model trained.')
    hold=max(60,int(len(d)*.2)); train=d.iloc[:-hold]; test=d.iloc[-hold:]
    if len(train)<200: raise ValueError('Insufficient training history')
    splits=TimeSeriesSplit(n_splits=4,gap=horizon)
    scores=[]
    for name,pipe in models().items():
        vals=[]
        for tr,va in splits.split(train):
            yy=train[target].iloc[tr]
            if yy.nunique()<2: continue
            m=clone(pipe).fit(train[cols].iloc[tr],yy)
            vals.append(f1_score(train[target].iloc[va],m.predict(train[cols].iloc[va]),zero_division=0))
        scores.append((name,float(np.mean(vals)) if vals else -1))
    best=max(scores,key=lambda x:x[1])[0]
    fit_train=train.iloc[:-horizon] if horizon>0 else train
    model=clone(models()[best]).fit(fit_train[cols],fit_train[target].astype(int))
    prob=model.predict_proba(test[cols])[:,1]
    truth=test[target].astype(int).to_numpy()
    report={'Model':best,'Holdout accuracy':accuracy_score(truth,prob>=.5),'Holdout F1':f1_score(truth,prob>=.5,zero_division=0),
            'Holdout Brier':brier_score_loss(truth,prob),'Holdout ROC-AUC':roc_auc_score(truth,prob) if len(np.unique(truth))>1 else np.nan}
    # Refit on all labelled observations for the most recent available feature row.
    final=clone(models()[best]).fit(d[cols],d[target].astype(int))
    latest=data.dropna(subset=cols).iloc[[-1]]
    latest_p=float(final.predict_proba(latest[cols])[0,1])
    return report,pd.DataFrame({'probability':prob,'actual':truth},index=test.index),latest_p,pd.DataFrame(scores,columns=['Model','CV F1'])

def bsm(S,K,T,v,r,kind):
    root=np.sqrt(T); d1=(np.log(S/K)+(r+.5*v*v)*T)/(v*root); d2=d1-v*root
    delta=norm.cdf(d1) if kind=='CALL' else norm.cdf(d1)-1
    return delta,norm.pdf(d1)/(S*v*root)

def option_summary(chain,S,T,r,lot):
    z=chain.copy()
    for side,sign in [('CALL',1),('PUT',-1)]:
        results=[bsm(S,float(row.STRIKE),T,float(row[f'{side}_IV'])/100,r,side) for _,row in z.iterrows()]
        z[f'{side}_DELTA']=[a for a,b in results]
        z[f'{side}_GAMMA']=[b for a,b in results]
        z[f'{side}_GEX']=sign*z[f'{side}_OI']*z[f'{side}_GAMMA']*lot*S*S*.01/1e7
        z[f'{side}_DEX']=sign*z[f'{side}_OI']*z[f'{side}_DELTA']*lot*S/1e7
    z['NET_GEX']=z.CALL_GEX+z.PUT_GEX
    return z

def hedge_scenario(chain,S,T,r,lot,iv_pp=0,days=0):
    newT=max(T-days/365.25,1e-8); total=0
    for _,row in chain.iterrows():
        for side,sign in [('CALL',1),('PUT',-1)]:
            v=float(row[f'{side}_IV'])/100
            old=bsm(S,row.STRIKE,T,v,r,side)[0]
            new=bsm(S,row.STRIKE,newT,max(.0001,v+iv_pp/100),r,side)[0]
            total-=sign*row[f'{side}_OI']*lot*(new-old)
    return total*S/1e7

with st.sidebar:
    st.header('Configuration')
    mode=st.radio('Market',['NIFTY 50','Individual NSE stock'])
    ticker='^NSEI' if mode=='NIFTY 50' else st.text_input('Yahoo Finance NSE ticker','LICI.NS').strip().upper()
    period=st.selectbox('History',['5y','10y','max'],index=1)
    horizon=st.selectbox('Prediction horizon (trading days)',[1,5],index=0)
    cost=st.number_input('Transaction cost per unit turnover (bps)',min_value=0.0,value=25.0)
    threshold=st.slider('High-confidence probability threshold',.50,.90,.60,.01)
    st.caption('Predictions use closing information; backtest assumes execution after the signal. Historical positioning features require dated snapshots.')

try: raw=download(ticker,period)
except Exception as e: st.error(f'Data retrieval error: {e}'); st.stop()
if raw.empty: st.error('No price data returned. Check ticker and availability.'); st.stop()
d=features(raw)
feature_cols=[c for c in d.columns if c not in ['open','high','low','close','volume']]
# The last HORIZON rows are unlabelled, never mislabelled as zero.
d['future_return']=np.log(d.close.shift(-horizon)/d.close)
d['direction_target']=np.where(d.future_return.notna(),(d.future_return>0).astype(float),np.nan)

st.subheader(f'{ticker} | Return classification')
try:
    report,pred,p_latest,cv=train_evaluate(d,feature_cols,'direction_target',horizon,cost)
    a,b,c=st.columns(3)
    a.metric(f'P(positive {horizon}D return)',f'{p_latest:.1%}')
    b.metric('Selected model',report['Model'])
    c.metric('Holdout ROC-AUC',f"{report['Holdout ROC-AUC']:.3f}" if np.isfinite(report['Holdout ROC-AUC']) else 'N/A')
    st.dataframe(pd.DataFrame([report]),hide_index=True,use_container_width=True)
    st.dataframe(cv,hide_index=True,use_container_width=True)
    st.caption('The latest probability is refitted on all labelled observations. Holdout scores use a separate earlier fit; no probability calibration is claimed.')
    if p_latest>=threshold: status='Higher estimated probability of positive returns'
    elif p_latest<=1-threshold: status='Lower estimated probability of positive returns'
    else: status='No high-confidence directional classification'
    st.info(status)
    # A separate, correctly aligned daily strategy is not silently inferred from 5-day predictions.
    if horizon==5:
        st.warning('Five-day signals overlap. A valid execution backtest needs explicit tranche/holding rules. No misleading daily strategy equity curve is shown.')
    else:
        st.caption('Classification metrics are out-of-sample. An executable backtest additionally requires time-aligned signals, fill assumptions and turnover costs.')
except Exception as e:
    st.warning(f'Return model unavailable: {e}')
    p_latest=None

st.subheader('Volatility regime classifier (optional historical IV)')
st.caption('Upload a dated CSV with DATE and ATM_IV columns (IV in percent), aligned to daily closes. Historical IV must have been observable on each date.')
iv_file=st.file_uploader('Historical ATM implied volatility CSV',type=['csv'],key='iv')
if iv_file:
    try:
        iv=pd.read_csv(iv_file); iv.columns=[str(c).strip().upper() for c in iv.columns]
        if not {'DATE','ATM_IV'}.issubset(iv.columns): raise ValueError('CSV requires DATE, ATM_IV')
        iv['DATE']=pd.to_datetime(iv.DATE); iv=iv.set_index('DATE').sort_index()
        iv['ATM_IV']=pd.to_numeric(iv.ATM_IV,errors='coerce')
        x=d.join(iv[['ATM_IV']],how='left')
        future_sq=sum(x.log_ret.shift(-i).pow(2) for i in range(1,horizon+1))
        x['FUTURE_RV']=np.sqrt(252*future_sq/horizon)*100
        x['rv_target']=np.where(x.FUTURE_RV.notna()&x.ATM_IV.notna(),(x.FUTURE_RV>x.ATM_IV).astype(float),np.nan)
        vcols=feature_cols+['ATM_IV']
        vreport,vpred,vlatest,vcv=train_evaluate(x,vcols,'rv_target',horizon,cost)
        st.metric(f'P(future {horizon}D RV > current IV)',f'{vlatest:.1%}')
        st.dataframe(pd.DataFrame([vreport]),hide_index=True,use_container_width=True)
        st.caption('RV is annualised root-mean-square of future daily log returns. Match IV maturity and quote timestamps before interpretation.')
    except Exception as e: st.warning(f'Volatility model unavailable: {e}')
else: st.info('Volatility probability unavailable without genuine historical implied volatility observations.')

st.subheader('Optional option-chain positioning and scenario commentary')
chain_file=st.file_uploader('Cleaned option chain: STRIKE,CALL_OI,PUT_OI,CALL_IV,PUT_IV',type=['csv'],key='chain')
if chain_file:
    try:
        chain=pd.read_csv(chain_file);chain.columns=[str(c).strip().upper() for c in chain.columns]
        required=['STRIKE','CALL_OI','PUT_OI','CALL_IV','PUT_IV']
        for c in required:
            if c not in chain: raise ValueError(f'Missing column: {c}')
            chain[c]=pd.to_numeric(chain[c],errors='coerce')
        chain=chain.dropna(subset=required)
        chain=chain[(chain.STRIKE>0)&(chain.CALL_OI>=0)&(chain.PUT_OI>=0)&(chain.CALL_IV>0)&(chain.PUT_IV>0)]
        if chain.empty or chain.STRIKE.duplicated().any(): raise ValueError('Chain is empty or contains duplicate strikes/multiple expiries')
        spot=st.number_input('Option-chain underlying spot (verify timestamp)',min_value=1.0,value=float(raw.close.iloc[-1]))
        lot=st.number_input('Option contract multiplier',min_value=1,value=65)
        days=st.number_input('Calendar days to expiry',min_value=.01,value=5.0)
        r=st.number_input('Risk-free rate (%)',value=6.5)/100
        T=days/365.25
        z=option_summary(chain,spot,T,r,lot)
        gex=float(z.NET_GEX.sum());dex=float((z.CALL_DEX+z.PUT_DEX).sum())
        vflow=hedge_scenario(chain,spot,T,r,lot,iv_pp=-1)
        cflow=hedge_scenario(chain,spot,T,r,lot,days=min(1,days*.99))
        a,b,c,e=st.columns(4)
        a.metric('Modelled GEX ₹Cr / 1% move',f'{gex:,.1f}')
        b.metric('Dealer-book DEX ₹Cr',f'{dex:,.1f}')
        c.metric('Hedge adjustment, IV -1 pp ₹Cr',f'{vflow:+,.1f}')
        e.metric('Hedge adjustment, 1 day ₹Cr',f'{cflow:+,.1f}')
        st.write('**Market commentary**')
        st.write('Estimated gamma is '+('positive: hypothetical hedging may oppose price moves.' if gex>0 else 'negative: hypothetical hedging may reinforce price moves.'))
        st.write(f'Largest call GEX concentration: {z.loc[z.CALL_GEX.abs().idxmax(),"STRIKE"]:,.0f}; largest put GEX concentration: {z.loc[z.PUT_GEX.abs().idxmax(),"STRIKE"]:,.0f}. These are not confirmed support/resistance.')
        st.write(f'A one-percentage-point IV decline implies a modelled hedge adjustment of ₹{vflow:+,.1f} crore notional. Time passage implies ₹{cflow:+,.1f} crore notional.')
        st.warning('OI does not reveal actual dealer inventory. Assumed dealer book: long calls, short puts. Outputs are scenario notional changes, not observed trades. Do not mix a stock prediction with NIFTY options unless the underlying matches.')
        st.dataframe(z[['STRIKE','CALL_GEX','PUT_GEX','NET_GEX','CALL_DEX','PUT_DEX']],use_container_width=True,hide_index=True)
    except Exception as e: st.error(f'Option-chain error: {e}')
else:
    st.info('No options positioning commentary: upload a matching, timestamped option chain. Return model remains usable without it.')

st.caption('Model risk: no live dealer positions, execution guarantees, causal inference or verified predictive edge. Evaluate data leakage, costs, calibration and regime stability before any real-world use.')
