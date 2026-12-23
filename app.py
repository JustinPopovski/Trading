import math
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from backtest import simulate

st.set_page_config(page_title="Growth Radar", page_icon="📈", layout="wide")
st.markdown("""<style>.block-container{padding-top:1.4rem;max-width:1450px}h1{letter-spacing:-1px}div[data-testid='stMetric']{border:1px solid #a0a0a044;border-radius:12px;padding:12px}</style>""",unsafe_allow_html=True)
DEFAULT = ["MU","AMD","GEV","META","AMZN","GOOGL","LLY","ENB.TO","RY.TO","QQQ"]

def number(v):
    try:
        n=float(v)
        return n if math.isfinite(n) else None
    except (ValueError,TypeError): return None

def percent(v):
    n=number(v)
    return f"{n*100:+.1f}%" if n is not None else "N/A"

def money(v):
    n=number(v)
    return f"{n:,.2f}" if n is not None else "N/A"

@st.cache_data(ttl=900,show_spinner=False)
def prices(symbol, period="2y"):
    data=yf.download(symbol,period=period,interval="1d",auto_adjust=True,progress=False,threads=False,multi_level_index=False)
    if data is None or data.empty: raise ValueError("No price history returned")
    if isinstance(data.columns,pd.MultiIndex): data.columns=data.columns.get_level_values(0)
    cols=["Open","High","Low","Close","Volume"]
    data=data[cols].apply(pd.to_numeric,errors="coerce").dropna(subset=["Close","High","Low"])
    if len(data)<35: raise ValueError("Insufficient history")
    return data

@st.cache_data(ttl=21600,show_spinner=False)
def fundamentals(symbol):
    try:
        d=yf.Ticker(symbol).info or {}
        return {k:d.get(k) for k in ("shortName","quoteType","currency","revenueGrowth","earningsGrowth","profitMargins","returnOnEquity","trailingPE","forwardPE","pegRatio","marketCap")}
    except Exception: return {}

def parabolic_sar(df, step=0.02, max_af=0.20):
    """Wilder-style PSAR; historical signal only, not a guaranteed executable stop."""
    high=df["High"].to_numpy(dtype=float)
    low=df["Low"].to_numpy(dtype=float)
    n=len(df)
    if n<3: return pd.Series(float("nan"),index=df.index),pd.Series(False,index=df.index)
    rising=(high[1]+low[1]) >= (high[0]+low[0])
    sar=[float("nan")]*n
    value=low[0] if rising else high[0]
    extreme=max(high[0],high[1]) if rising else min(low[0],low[1])
    af=step
    directions=[rising]*n
    sar[1]=value
    for i in range(2,n):
        candidate=value+af*(extreme-value)
        if rising:
            candidate=min(candidate,low[i-1],low[i-2])
            if low[i] < candidate:
                rising=False; candidate=extreme; extreme=low[i]; af=step
            elif high[i]>extreme:
                extreme=high[i]; af=min(max_af,af+step)
        else:
            candidate=max(candidate,high[i-1],high[i-2])
            if high[i] > candidate:
                rising=True; candidate=extreme; extreme=high[i]; af=step
            elif low[i]<extreme:
                extreme=low[i]; af=min(max_af,af+step)
        sar[i]=candidate; directions[i]=rising; value=candidate
    return pd.Series(sar,index=df.index),pd.Series(directions,index=df.index)

def indicators(df):
    d=df.copy(); c=d["Close"]
    d["SMA50"]=c.rolling(50,min_periods=50).mean()
    d["SMA200"]=c.rolling(200,min_periods=200).mean()
    delta=c.diff(); up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); down=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rs=up/down.replace(0,float('nan'))
    d["RSI"]=100-100/(1+rs)
    e12=c.ewm(span=12,adjust=False).mean(); e26=c.ewm(span=26,adjust=False).mean()
    d["MACD"]=e12-e26; d["MACD_signal"]=d["MACD"].ewm(span=9,adjust=False).mean()
    d["PSAR"],d["PSAR_bullish"]=parabolic_sar(d)
    return d

def fib_levels(d):
    recent=d.tail(120); hi=float(recent["High"].max()); lo=float(recent["Low"].min())
    return {"23.6%":hi-.236*(hi-lo),"38.2%":hi-.382*(hi-lo),"50%":hi-.5*(hi-lo),"61.8%":hi-.618*(hi-lo),"1.272 extension":hi+.272*(hi-lo),"1.618 extension":hi+.618*(hi-lo)}

def evaluate(symbol,d,info):
    last=d.iloc[-1]; close=float(last["Close"]); prev=float(d["Close"].iloc[-2]); rsi=number(last["RSI"])
    is_etf=symbol=="QQQ" or str(info.get("quoteType") or "").upper()=="ETF"
    # Each component is either fully scored or unavailable; no missing field is treated as zero.
    parts={}
    if not is_etf:
        for label,key,weight,threshold in [("Revenue growth","revenueGrowth",20,.15),("Earnings growth","earningsGrowth",20,.15),("Profit margin","profitMargins",15,.15)]:
            v=number(info.get(key)); parts[label]=(weight*max(0,min(v/threshold,1)),weight) if v is not None else None
        pe=number(info.get("forwardPE")) or number(info.get("trailingPE"))
        parts["Valuation"]=(15 if 0<pe<=25 else 8 if 25<pe<=40 else 0,15) if pe is not None else None
    sma50=number(last["SMA50"]); sma200=number(last["SMA200"])
    parts["Trend"]=(10 if sma50 is not None and sma200 is not None and close>sma50>sma200 else 5 if sma50 is not None and close>sma50 else 0,10) if sma200 is not None else None
    parts["RSI"]=(10 if 40<=rsi<=65 else 5 if 30<=rsi<=75 else 0,10) if rsi is not None else None
    levels=fib_levels(d); near=min(abs(close-x)/close for x in levels.values())
    parts["Fibonacci proximity"]=(10 if near<=.03 else 5 if near<=.07 else 0,10)
    available=[v for v in parts.values() if v is not None]
    earned=sum(v[0] for v in available); possible=sum(v[1] for v in available)
    score=round(earned/possible*100) if possible else None
    return {"Ticker":symbol,"Type":"ETF" if is_etf else "Stock","Currency":info.get("currency") or ("CAD" if symbol.endswith(".TO") else "USD"),"Price":round(close,2),"1D %":round((close/prev-1)*100,2) if prev else None,"Score /100":score,"Coverage %":round(possible/(30 if is_etf else 100)*100),"RSI":round(rsi,1) if rsi is not None else None,"Revenue growth":percent(info.get("revenueGrowth")) if not is_etf else "ETF","Earnings growth":percent(info.get("earningsGrowth")) if not is_etf else "ETF","SMA50":sma50,"SMA200":sma200,"Fib buy 38.2":round(levels["38.2%"],2),"Fib buy 50":round(levels["50%"],2),"Fib buy 61.8":round(levels["61.8%"],2),"Target 1 (1.272)":round(levels["1.272 extension"],2),"Target 2 (1.618)":round(levels["1.618 extension"],2),"PSAR sell level":round(float(last["PSAR"]),2) if bool(last["PSAR_bullish"]) else None,"PSAR status":"Bullish / trailing stop" if bool(last["PSAR_bullish"]) else "Bearish / no long stop","parts":parts,"fib":levels}

st.title("Growth Radar  |  Investing Dashboard")
st.caption("Research watchlist • End-of-day / delayed Yahoo Finance data • Scores are experimental, not trade recommendations")
with st.sidebar:
    st.header("Watchlist")
    symbols_text=st.text_area("Symbols (one per line)","\n".join(DEFAULT),height=240)
    symbols=list(dict.fromkeys(s.strip().upper() for s in symbols_text.splitlines() if s.strip() and not s.lstrip().startswith("#")))[:25]
    if st.button("Refresh market data"):
        prices.clear(); fundamentals.clear(); st.rerun()
    st.caption("Up to 25 symbols. Missing fundamentals remain unscored, not zero. Scores normalize available inputs.")
if not symbols: st.warning("Enter at least one symbol."); st.stop()
rows=[]; histories={}; errors={}
with st.spinner("Loading market data and fundamentals..."):
    for sym in symbols:
        try:
            d=indicators(prices(sym)); info=fundamentals(sym)
            histories[sym]=d; rows.append(evaluate(sym,d,info))
        except Exception as e: errors[sym]=str(e)
if errors: st.warning("Unavailable: "+"; ".join(f"{s}: {msg}" for s,msg in errors.items()))
if not rows: st.error("No market data available. Try refreshing later."); st.stop()
ranked=sorted(rows,key=lambda r:r["Score /100"] if r["Score /100"] is not None else -1,reverse=True)
c1,c2,c3,c4=st.columns(4)
c1.metric("Tracked",len(rows)); c2.metric("Top research score",f"{ranked[0]['Score /100']}/100" if ranked[0]['Score /100'] is not None else "N/A"); c3.metric("Positive today",sum((r["1D %"] or 0)>0 for r in rows)); c4.metric("Data errors",len(errors))
tab1,tab2,tab3,tab4=st.tabs(["📊 Growth Screener","📈 Stock Analysis","🧪 Backtest","ℹ️ Scoring Method"])
with tab1:
    st.subheader("Ranked watchlist")
    st.caption("Scores across stocks and QQQ are not directly comparable: ETFs use technical inputs only. CAD and USD prices are not converted.")
    table=pd.DataFrame([{k:v for k,v in r.items() if k in ["Ticker","Price","1D %","Score /100","Coverage %","RSI","Revenue growth","Earnings growth","Fib buy 38.2","Fib buy 50","Fib buy 61.8","Target 1 (1.272)","Target 2 (1.618)","PSAR sell level","PSAR status"]} for r in ranked])
    st.dataframe(table,hide_index=True,width="stretch")
    st.download_button("Download screener CSV",table.to_csv(index=False),"growth_screener.csv","text/csv")
with tab2:
    chosen=st.selectbox("Analyze stock",[r["Ticker"] for r in ranked]); r=next(x for x in rows if x["Ticker"]==chosen); d=histories[chosen]
    a,b,c,dcol=st.columns(4)
    a.metric(f"Price ({r['Currency']})",money(r["Price"]),f"{r['1D %']:+.2f}%" if r["1D %"] is not None else None)
    b.metric("Growth score",f"{r['Score /100']}/100" if r["Score /100"] is not None else "N/A")
    c.metric("RSI (14)",r["RSI"] if r["RSI"] is not None else "N/A")
    dcol.metric("Data coverage",f"{r['Coverage %']}%")
    st.subheader("Fibonacci buy levels, upside targets and Parabolic SAR")
    buy1,buy2,buy3,sell=st.columns(4)
    buy1.metric("Fib 38.2% buy watch",money(r["Fib buy 38.2"]))
    buy2.metric("Fib 50% buy watch",money(r["Fib buy 50"]))
    buy3.metric("Fib 61.8% buy watch",money(r["Fib buy 61.8"]))
    sell.metric("Parabolic SAR trailing sell",money(r["PSAR sell level"]))
    t1,t2=st.columns(2)
    t1.metric("Upside Target 1 · Fib 1.272",money(r["Target 1 (1.272)"]))
    t2.metric("Upside Target 2 · Fib 1.618",money(r["Target 2 (1.618)"]))
    st.caption(f"PSAR: {r['PSAR status']}. Fibonacci levels use the last 120 trading bars' high and low. Prices are in {r['Currency']}. Targets are hypothetical, not price forecasts. When PSAR is bearish, the long-position trailing sell level is N/A.")
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.75,.25],vertical_spacing=.06)
    fig.add_trace(go.Candlestick(x=d.index,open=d["Open"],high=d["High"],low=d["Low"],close=d["Close"],name="Price"),row=1,col=1)
    for key,color in [("SMA50","#3b82f6"),("SMA200","#d97706")]: fig.add_trace(go.Scatter(x=d.index,y=d[key],name=key,line=dict(color=color,width=2)),row=1,col=1)
    fig.add_trace(go.Scatter(x=d.index,y=d["PSAR"].where(d["PSAR_bullish"]),name="PSAR bullish stop",mode="markers",marker=dict(color="#e11d48",size=4)),row=1,col=1)
    fig.add_trace(go.Scatter(x=d.index,y=d["PSAR"].where(~d["PSAR_bullish"]),name="PSAR bearish",mode="markers",marker=dict(color="#9333ea",size=4)),row=1,col=1)
    for name,level in r["fib"].items():
        is_target="extension" in name
        fig.add_hline(y=level,line_dash="dash" if is_target else "dot",line_color="#16a34a" if is_target else "#999999",opacity=.65 if is_target else .35,annotation_text=name,row=1,col=1)
    fig.add_trace(go.Scatter(x=d.index,y=d["RSI"],name="RSI",line=dict(color="#16a34a")),row=2,col=1)
    fig.add_hline(y=70,line_dash="dash",line_color="#dc2626",row=2,col=1);fig.add_hline(y=30,line_dash="dash",line_color="#16a34a",row=2,col=1)
    fig.update_layout(height=600,xaxis_rangeslider_visible=False,margin=dict(l=10,r=10,t=25,b=10))
    st.plotly_chart(fig,width="stretch")
    st.subheader("Score breakdown")
    breakdown=pd.DataFrame([{"Component":k,"Points":round(v[0],1) if v else None,"Max":v[1] if v else None,"Status":"Available" if v else "Unavailable"} for k,v in r["parts"].items()])
    st.dataframe(breakdown,hide_index=True,width="stretch")
with tab3:
    st.subheader("Technical strategy backtest")
    st.caption("Historical technical rules only. Does NOT backtest Growth Scores or use today's fundamentals in the past.")
    bc1,bc2,bc3=st.columns(3)
    with bc1: bt_symbol=st.selectbox("Backtest ticker",symbols,key="bt_ticker")
    with bc2: bt_years=st.selectbox("Years",[1,3,5],index=2)
    with bc3: bt_cost=st.number_input("Costs per trade side (basis points)",min_value=0,max_value=500,value=10,step=5)
    bt_capital=st.number_input("Starting capital (local ticker currency)",min_value=100.0,max_value=10000000.0,value=10000.0,step=1000.0)
    st.markdown("**Rules:** Buy next open after a close in the prior 120-day Fibonacci 38.2%-61.8% zone, with SMA50 > SMA200 and bullish PSAR. Sell next open after PSAR turns bearish or close falls below PSAR. Fully invested or cash, no shorting. Fractional shares; costs on both sides.")
    if st.button("Run backtest",type="primary"):
        try:
            # Include additional history for 200-day and 120-day indicator warmup.
            history=prices(bt_symbol,"10y" if bt_years==5 else "5y")
            result=simulate(history,parabolic_sar,initial=bt_capital,cost_bps=bt_cost,years=bt_years)
            st.session_state["bt_result"]=result
            st.session_state["bt_label"]=bt_symbol
        except Exception as exc:
            st.error(f"Backtest unavailable: {exc}")
            st.session_state.pop("bt_result",None)
    if "bt_result" in st.session_state:
        res=st.session_state["bt_result"]
        st.caption(f"{st.session_state['bt_label']} | {res['start'].date()} to {res['end'].date()} | Buy & Hold is the SAME ticker, not QQQ")
        a,b,c=st.columns(3)
        a.metric("Strategy return",f"{res['strategy']['Return %']:+.2f}%")
        b.metric("Buy & Hold return",f"{res['benchmark']['Return %']:+.2f}%")
        c.metric("Strategy max drawdown",f"{res['strategy']['Max drawdown %']:.2f}%")
        st.line_chart(res["equity"],width="stretch")
        st.dataframe(pd.DataFrame([{"Method":"Strategy",**res["strategy"]},{"Method":"Buy & Hold",**res["benchmark"]}]),hide_index=True,width="stretch")
        st.write(f"Closed trades: {len(res['trades'])} | Open position at end: {'Yes' if res['open_position'] else 'No'}")
        if not res["trades"].empty:
            st.dataframe(res["trades"],hide_index=True,width="stretch")
            st.download_button("Download trades",res["trades"].to_csv(index=False),"backtest_trades.csv","text/csv")
        st.download_button("Download equity curve",res["equity"].to_csv(),"backtest_equity.csv","text/csv")
    st.warning("Research simulation only. Uses adjusted OHLC for simplified next-open fills, not real executable historical quotes. Ignores taxes, spreads beyond selected costs, currency conversion, market impact and delisted stocks. Buy & Hold comparison assumes initial purchase at the first simulated open without costs. Test out of sample before drawing conclusions.")

with tab4:
    st.markdown("""**Experimental scoring rules** (not backtested): revenue growth 20, earnings growth 20, profit margin 15, valuation 15, price trend 10, RSI 10, Fibonacci proximity 10. Positive growth is rewarded up to 15%; profitability up to 15%; valuation uses forward or trailing P/E. ETF QQQ is evaluated only on trend, RSI and Fibonacci (30 possible points). Missing metrics are excluded from the denominator and shown as coverage. Lower coverage means less confidence.

**Fibonacci extensions:** 1.272 = swing high + 0.272 × (high − low); 1.618 = swing high + 0.618 × (high − low). These are upside reference levels, not guaranteed sell prices.

**Fibonacci buy watches and Parabolic SAR:** The three retracement levels are potential pullback areas, not orders. The PSAR sell level is displayed only in an uptrend and is based on completed daily bars. PSAR is not a parabolic price target, can flip quickly, and does not account for gaps or slippage.

**Important limitations:** No forward-looking return prediction. Fibonacci proximity is not proof of support. RSI and moving averages can lag. yfinance fundamental fields may be missing or stale. 200-day averages use a two-year price history. Historical OHLC prices are adjusted for corporate actions; displayed values may differ from raw exchange quotes. Currency is not converted. Check all figures with your broker before acting.

**Next:** Backtest the rules with point-in-time data and compare with QQQ as a benchmark before interpreting rankings as evidence of an edge.
""")
