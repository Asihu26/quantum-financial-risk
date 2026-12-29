import io, os, zipfile, json, time
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from src.data import fetch_hf_bars, read_uploaded_file, intraday_to_daily, build_research_frame
from src.models import run_experiment
from src.risk import historical_var_cvar, parametric_var_cvar

PROJECT_TITLE = "Quantum-Enhanced Financial Volatility Forecasting and Tail-Risk Estimation"
AUTHOR_NAME = "Aswini Murathoti"
st.set_page_config(page_title=PROJECT_TITLE, page_icon="◈", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f4f7fb;color:#17263c}
.block-container{max-width:1500px;padding-top:1.3rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e4eaf2}
h1,h2,h3{font-family:'Manrope',sans-serif!important;color:#15243b}
.hero{background:linear-gradient(120deg,#fff,#edf4ff);border:1px solid #dce7f5;border-radius:18px;padding:26px 30px;margin-bottom:16px}
.eyebrow{font-size:10px;font-weight:800;letter-spacing:1.7px;text-transform:uppercase;color:#5579ad}
.hero-title{font-family:'Manrope',sans-serif;font-size:27px;font-weight:800;line-height:1.2;color:#14243c;margin:8px 0}
.hero-sub{font-size:13px;color:#65748a;max-width:900px}
.panel{background:#fff;border:1px solid #e4eaf2;border-radius:14px;padding:16px}
.metric{background:#fff;border:1px solid #e4eaf2;border-radius:13px;padding:15px 17px;min-height:100px}
.metric-label{font-size:10px;letter-spacing:1px;font-weight:800;color:#7a8799}
.metric-value{font-family:'Manrope';font-size:24px;font-weight:800;color:#1b3151;margin-top:7px}
.metric-note{font-size:11px;color:#8793a4}
.stButton>button{border-radius:9px;font-weight:700}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def style_fig(fig, height=350):
    fig.update_layout(height=height, margin=dict(l=10,r=10,t=35,b=10), paper_bgcolor="white",plot_bgcolor="white",
        font=dict(family="DM Sans",color="#526176"), xaxis=dict(showgrid=False),yaxis=dict(gridcolor="#edf1f6"),
        legend=dict(orientation="h",y=1.12,x=0))
    return fig

def initialize():
    for k,v in {"intraday":None,"daily":None,"experiment":None,"ticker":"AAPL","source_label":None}.items():
        if k not in st.session_state: st.session_state[k]=v
initialize()

with st.sidebar:
    st.markdown("## ◈ QFRA LAB")
    st.caption(PROJECT_TITLE)
    st.caption(f"Researcher: {AUTHOR_NAME}")
    page=st.radio("RESEARCH WORKSPACE",["Overview","Data Explorer","Volatility Forecast","Tail-Risk Analysis","Graph Comparisons","Methodology"])
    st.divider()
    st.markdown("**HF Data Library connection**")
    ticker=st.text_input("Ticker",value=st.session_state.ticker,help="Examples: AAPL, MSFT, NVDA, SPY, QQQ")
    version=st.selectbox("Cleaning version",["clean","raw"],index=0,help="Clean is the recommended starting point for empirical volatility research.")
    api_key=st.text_input("HF API key",type="password",help="Get a free key from the HF Data Library account page. It is not stored in this app's source.")
    if st.button("Fetch 1-minute data",type="primary",use_container_width=True):
        try:
            with st.spinner(f"Downloading {ticker.upper()} from HF Data Library..."):
                intraday=fetch_hf_bars(ticker,api_key,version)
                daily=intraday_to_daily(intraday)
                st.session_state.intraday=intraday
                st.session_state.daily=daily
                st.session_state.ticker=ticker.upper()
                st.session_state.source_label=f"HF Data Library · IEX · {ticker.upper()} · {version}"
                st.session_state.experiment=None
            st.success(f"Loaded {len(intraday):,} minute bars across {len(daily):,} sessions.")
        except Exception as e: st.error(str(e))
    st.caption("Alternatively upload your downloaded CSV or Parquet file.")
    upload=st.file_uploader("Upload HF dataset",type=["csv","parquet","pq"])
    if upload is not None and st.button("Use uploaded dataset",use_container_width=True):
        try:
            raw=read_uploaded_file(upload)
            daily=intraday_to_daily(raw)
            st.session_state.intraday=raw
            st.session_state.daily=daily
            st.session_state.ticker=raw.get("ticker",pd.Series([ticker.upper()])).iloc[0]
            st.session_state.source_label=f"HF Data Library file · {upload.name}"
            st.session_state.experiment=None
            st.success(f"Loaded {len(raw):,} bars.")
        except Exception as e: st.error(str(e))
    if st.session_state.daily is not None:
        st.divider()
        st.success(f"{len(st.session_state.daily):,} daily sessions ready")
        st.caption(st.session_state.source_label)

if st.session_state.daily is None:
    st.markdown('<div class="hero"><div class="eyebrow">M.Tech research prototype · hybrid quantum-classical learning</div><div class="hero-title">Quantum-Enhanced Financial Volatility Forecasting and Tail-Risk Estimation</div><div class="hero-sub">An interactive research laboratory for one-minute U.S. equity data, realized-volatility forecasting, variational quantum regression, and Value-at-Risk / Conditional Value-at-Risk analysis.</div></div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a: metric("DATA SOURCE","HF Data Library","1-minute OHLCV · IEX-derived")
    with b: metric("FORECAST TARGET","Next 5 sessions","Realized volatility")
    with c: metric("RISK OUTPUT","VaR · CVaR","95% and 99% confidence")
    st.markdown("### Start a research session")
    st.write("Enter your HF Data Library API key in the left sidebar and fetch a ticker, or upload the CSV/Parquet file you downloaded.")
    st.info("Recommended first experiment: AAPL or SPY, Clean version. The Clean dataset preserves missing-minute gaps; the application does not silently forward-fill missing observations.")
    st.markdown("**Researcher:** Aswini Murathoti")
    st.markdown("**Data provider:** [HF Data Library](https://hfdatalibrary.com/) · [API documentation](https://hfdatalibrary.com/pages/api) · [Download page](https://hfdatalibrary.com/pages/download)")
    st.stop()

intraday=st.session_state.intraday.copy()
daily,model_df,features=build_research_frame(st.session_state.daily)
ticker_label=st.session_state.get("source_label","HF Data Library")
st.markdown(f"<div style=\"padding:10px 14px;border:1px solid #dce7f5;border-radius:10px;background:#ffffff;margin:0 0 14px 0;\"><div style=\"font-size:17px;font-weight:800;color:#15243b;\">{PROJECT_TITLE}</div><div style=\"font-size:11px;color:#718096;margin-top:3px;\">Researcher: {AUTHOR_NAME} &nbsp; | &nbsp; Data: {ticker_label}</div></div>", unsafe_allow_html=True)
if len(model_df)<120:
    st.error("After feature construction, fewer than 120 usable daily observations remain. Choose a ticker with a longer history.")
    st.stop()

def make_output_zip(daily,preds,metrics,riskdf,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("daily_aggregated.csv",daily.to_csv(index=False))
        z.writestr("test_predictions.csv",preds.to_csv(index=False))
        z.writestr("model_metrics.csv",metrics.to_csv(index=False))
        z.writestr("risk_metrics.csv",riskdf.to_csv(index=False))
        z.writestr("experiment_metadata.json",json.dumps({k:v for k,v in result.items() if k not in ("predictions","metrics")},indent=2,default=str))
        # High-resolution comparison figures derived from actual experiment outputs.
        fig,ax=plt.subplots(figsize=(7.2,3.6))
        ax.plot(pd.to_datetime(preds.Date),preds.Actual,label="Actual",linewidth=1.8)
        for col in preds.columns[2:]: ax.plot(pd.to_datetime(preds.Date),preds[col],label=col,linewidth=1.2)
        ax.set_xlabel("Date"); ax.set_ylabel("Annualized realized volatility (%)"); ax.legend(frameon=False,ncol=2,fontsize=7); ax.grid(alpha=.25); fig.tight_layout()
        b=io.BytesIO(); fig.savefig(b,format="png",dpi=300,bbox_inches="tight"); plt.close(fig); z.writestr("figures/fig1_actual_vs_predicted.png",b.getvalue())
        for metric_name in ("MAE","RMSE","R2"):
            fig,ax=plt.subplots(figsize=(5.8,3.2))
            ax.bar(metrics["Model"],metrics[metric_name]); ax.set_ylabel(metric_name); ax.set_title(f"Out-of-sample {metric_name}"); ax.tick_params(axis="x",rotation=18); ax.grid(axis="y",alpha=.25); fig.tight_layout()
            b=io.BytesIO(); fig.savefig(b,format="png",dpi=300,bbox_inches="tight"); plt.close(fig); z.writestr(f"figures/fig_{metric_name.lower()}.png",b.getvalue())
        fig,ax=plt.subplots(figsize=(5.8,3.2))
        riskdf.groupby("Confidence")[["VaR","CVaR"]].mean().plot(kind="bar",ax=ax)
        ax.set_ylabel("Loss ($) · $100,000 portfolio"); ax.set_title("Tail-risk estimates"); ax.grid(axis="y",alpha=.25); fig.tight_layout()
        b=io.BytesIO(); fig.savefig(b,format="png",dpi=300,bbox_inches="tight"); plt.close(fig); z.writestr("figures/fig_tail_risk.png",b.getvalue())
    return buf.getvalue()

if page=="Overview":
    st.markdown('<div class="hero"><div class="eyebrow">Research dashboard</div><div class="hero-title">Market volatility, quantified at one-minute resolution.</div><div class="hero-sub">A reproducible workflow connecting intraday realized measures with classical machine learning, a PennyLane variational quantum regressor, and tail-risk metrics.</div></div>',unsafe_allow_html=True)
    last=daily.iloc[-1]
    annvol=float(daily["Realized_Volatility"].tail(20).mean())
    c1,c2,c3,c4=st.columns(4)
    with c1: metric("TICKER",st.session_state.ticker,ticker_label)
    with c2: metric("MINUTE BARS",f"{len(intraday):,}","Downloaded observations")
    with c3: metric("TRADING SESSIONS",f"{len(daily):,}",f"{daily.Date.min().date()} to {daily.Date.max().date()}")
    with c4: metric("20-SESSION RV",f"{annvol:.2f}%","Annualized proxy from intraday returns")
    st.markdown("### Intraday close and realized volatility")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=daily.Date,y=daily.Close,name="Daily close",line=dict(width=1.8)))
    st.plotly_chart(style_fig(fig,330),use_container_width=True)
    left,right=st.columns(2)
    with left:
        fig=go.Figure(go.Bar(x=daily.Date,y=daily.Realized_Volatility,name="Daily realized volatility"))
        st.plotly_chart(style_fig(fig,300),use_container_width=True)
    with right:
        st.markdown("#### Experimental design")
        st.markdown("- Intraday 1-minute OHLCV → daily sessions\n- Realized variance = sum of squared intraday log returns\n- Features: 5/10/20-session realized volatility and 5-session momentum\n- Target: next-five-session realized volatility\n- Chronological 70% train / 15% validation / 15% test\n- Models: Random Forest, HistGradientBoosting, 4-qubit PennyLane VQR")

elif page=="Data Explorer":
    st.markdown("## Dataset inspection")
    st.caption("Source records are IEX-derived one-minute bars; daily values are aggregated locally.")
    a,b,c=st.columns(3)
    with a: metric("RAW MINUTE BARS",f"{len(intraday):,}")
    with b: metric("DAILY SESSIONS",f"{len(daily):,}")
    with c: metric("MISSING FIELDS",str(int(intraday.isna().sum().sum())))
    fig=go.Figure()
    fig.add_trace(go.Candlestick(x=daily.Date,open=daily.Open,high=daily.High,low=daily.Low,close=daily.Close,name="Daily OHLC"))
    st.plotly_chart(style_fig(fig,390),use_container_width=True)
    st.markdown("### Daily aggregated observations")
    st.dataframe(daily.tail(100),use_container_width=True)
    st.download_button("Download daily aggregated CSV",daily.to_csv(index=False).encode(),f"{st.session_state.ticker}_daily_aggregated.csv","text/csv")

elif page=="Volatility Forecast":
    st.markdown("## Volatility forecasting experiment")
    st.write("Train the classical baselines and the variational quantum regressor. The final chronological test block is used only for evaluation.")
    c1,c2=st.columns(2)
    with c1: epochs=st.slider("Quantum training epochs",10,60,25,5)
    with c2: q_samples=st.slider("Maximum quantum training samples",60,250,160,20)
    if st.button("Run full model comparison",type="primary"):
        try:
            with st.spinner("Training classical and quantum models. Quantum simulation can take several minutes..."):
                _,md,fc=build_research_frame(st.session_state.daily)
                result=run_experiment(md,fc,epochs=epochs,max_quantum_samples=q_samples)
                st.session_state.experiment=result
            st.success("Experiment completed. Metrics below are calculated from your loaded dataset.")
        except Exception as e:
            st.error(f"Experiment failed: {e}")
    result=st.session_state.experiment
    if result:
        m=pd.DataFrame(result["metrics"])
        st.markdown("### Holdout test metrics")
        st.dataframe(m.round(5),use_container_width=True)
        st.caption(f"Chronological split: training through {result['train_end']}; validation window {result['validation_start']} to {result['validation_end']} is reserved and excluded from fitting; untouched test {result['test_start']} to {result['test_end']}. Test observations: {result['n_test']}.")
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=result["predictions"].Date,y=result["predictions"].Actual,name="Actual",line=dict(width=2)))
        for name in result["predictions"].columns[2:]:
            fig.add_trace(go.Scatter(x=result["predictions"].Date,y=result["predictions"][name],name=name,line=dict(width=1.5)))
        st.plotly_chart(style_fig(fig,400),use_container_width=True)
        metric_fig=px.bar(m,x="Model",y="RMSE",title="Out-of-sample RMSE comparison")
        st.plotly_chart(style_fig(metric_fig,320),use_container_width=True)
        st.download_button("Download test predictions CSV",result["predictions"].to_csv(index=False).encode(),f"{st.session_state.ticker}_test_predictions.csv","text/csv")
        st.download_button("Download model metrics CSV",m.to_csv(index=False).encode(),"model_metrics.csv","text/csv")
        st.info(f"Quantum configuration: {result['qmeta']}. A simulator result is not evidence of quantum advantage; report the measured metrics and runtime without overstating them.")

elif page=="Tail-Risk Analysis":
    st.markdown("## Portfolio tail-risk estimation")
    a,b,c=st.columns(3)
    with a: capital=st.number_input("Portfolio value ($)",min_value=1000.0,value=100000.0,step=5000.0)
    with b: horizon=st.selectbox("Risk horizon (sessions)",[1,5,10,20],index=1)
    with c: conf=st.selectbox("Confidence level",[.95,.99],format_func=lambda x:f"{x*100:.0f}%")
    returns=daily["Return"].dropna().to_numpy()
    if len(returns)>=30:
        hist=historical_var_cvar(returns,capital,horizon,conf)
        para=parametric_var_cvar(returns,capital,horizon,conf)
        x,y,z=st.columns(3)
        with x: metric(f"HISTORICAL {conf:.0%} VaR",f"${hist['VaR']:,.2f}",f"{horizon}-session loss threshold")
        with y: metric(f"HISTORICAL {conf:.0%} CVaR",f"${hist['CVaR']:,.2f}","Mean loss beyond VaR")
        with z: metric("PARAMETRIC VaR",f"${para['VaR']:,.2f}","Normal-return assumption")
        chart=pd.DataFrame({"Method":["Historical VaR","Historical CVaR","Parametric VaR","Parametric CVaR"],"Loss ($)":[hist["VaR"],hist["CVaR"],para["VaR"],para["CVaR"]]})
        st.plotly_chart(style_fig(px.bar(chart,x="Method",y="Loss ($)",title="Portfolio tail-risk estimates"),330),use_container_width=True)
        st.dataframe(pd.DataFrame([{"Method":"Historical","VaR":hist["VaR"],"CVaR":hist["CVaR"],"Observations":hist["observations"]},{"Method":"Parametric Gaussian","VaR":para["VaR"],"CVaR":para["CVaR"],"Observations":para["observations"]}]),use_container_width=True)
        st.caption("These are historical/parametric estimates from the selected ticker's daily close-to-close returns. They are research estimates, not trading advice.")
    else: st.warning("Not enough daily returns for the selected horizon.")

elif page=="Graph Comparisons":
    st.markdown("## Comparison of Graphs")
    st.write("Run the forecasting experiment first. Then download the exact holdout predictions and metrics used to build the manuscript figures.")
    if st.session_state.experiment is None:
        st.warning("No model experiment is available yet. Open Volatility Forecast and run the model comparison.")
    else:
        res=st.session_state.experiment
        preds=res["predictions"]
        met=pd.DataFrame(res["metrics"])
        st.markdown("### Figure 1 · Actual versus predicted volatility")
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=preds.Date,y=preds.Actual,name="Actual",line=dict(width=2)))
        for col in preds.columns[2:]: fig.add_trace(go.Scatter(x=preds.Date,y=preds[col],name=col))
        st.plotly_chart(style_fig(fig,380),use_container_width=True)
        st.markdown("### Figure 2 · Forecast error comparison")
        st.plotly_chart(style_fig(px.bar(met,x="Model",y="MAE",title="MAE on chronological test set"),320),use_container_width=True)
        st.markdown("### Figure 3 · RMSE comparison")
        st.plotly_chart(style_fig(px.bar(met,x="Model",y="RMSE",title="RMSE on chronological test set"),320),use_container_width=True)
        st.markdown("### Figure 4 · Tail-risk comparison")
        returns=daily["Return"].dropna().to_numpy()
        risk_rows=[]
        for cl in (.95,.99):
            h=historical_var_cvar(returns,100000,5,cl)
            p=parametric_var_cvar(returns,100000,5,cl)
            risk_rows += [{"Confidence":f"{cl:.0%}","Method":"Historical","VaR":h["VaR"],"CVaR":h["CVaR"]},{"Confidence":f"{cl:.0%}","Method":"Parametric","VaR":p["VaR"],"CVaR":p["CVaR"]}]
        riskdf=pd.DataFrame(risk_rows)
        st.plotly_chart(style_fig(px.bar(riskdf,x="Method",y="VaR",color="Confidence",barmode="group",title="5-session VaR · $100,000 portfolio"),320),use_container_width=True)
        st.download_button("Download all research CSV outputs",data=make_output_zip(daily,preds,met,riskdf,res),file_name=f"{st.session_state.ticker}_research_outputs.zip",mime="application/zip")
        st.caption("The graphs above compare model predictions, forecast errors, and portfolio tail-risk estimates. Download the underlying CSV files and figures for further analysis.")

elif page=="Methodology":
    st.markdown("## Methodology and reproducibility")
    st.markdown("""
**Data source.** HF Data Library provides one-minute U.S. equity/ETF OHLCV bars derived from IEX historical trade reports. Use the Clean version for the main experiment and report the ticker, cleaning version, extraction date, date range, and number of bars.

**Daily realized variance.** For minute log returns \(r_{d,j}\), daily realized variance is \(RV_d=\\sum_j r_{d,j}^2\). Annualized realized volatility is \(\\sqrt{252 RV_d}\\times100\\).

**Forecast target.** The target is the next-five-session realized volatility computed from the sum of future daily realized variances. Predictors are trailing 5/10/20-session realized volatility and five-session price momentum.

**Models.** Random Forest and Histogram Gradient Boosting are classical baselines. The quantum model is a four-qubit variational quantum regressor implemented with PennyLane's local statevector simulator, angle embedding, two strongly-entangling layers, and a classical linear readout.

**Evaluation.** Chronological 70/15/15 split; scaling is fitted only on the training/validation history and applied to the untouched test block. Report MAE, RMSE, R², and measured runtimes. Include multiple random seeds and robustness tests before claiming a stable effect.

**Tail risk.** Historical and Gaussian-parametric VaR/CVaR are calculated from daily close-to-close returns. Report the confidence level, horizon, portfolio notional, and backtesting results. This prototype does not claim the volatility forecast itself is a calibrated VaR model.
""")
    st.warning("HF Data Library's terms describe the data as historical IEX-only observations, not a consolidated U.S. market feed or real-time feed. Do not describe it as full-market consolidated volume. Validate data gaps and ticker coverage before publication.")

