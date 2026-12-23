"""Long-only, single-symbol technical backtest. No fundamentals or historical Growth Scores."""
import numpy as np
import pandas as pd


def prepare(df, psar_function):
    d=df.copy().sort_index()
    c=d["Close"]
    d["SMA50"]=c.rolling(50,min_periods=50).mean()
    d["SMA200"]=c.rolling(200,min_periods=200).mean()
    sar,bull=psar_function(d)
    d["PSAR"]=sar
    d["Bull"]=bull
    # The 120-bar reference range excludes today's bar to avoid peeking ahead.
    high=d["High"].shift(1).rolling(120,min_periods=120).max()
    low=d["Low"].shift(1).rolling(120,min_periods=120).min()
    d["BuyUpper"]=high-.382*(high-low)
    d["BuyLower"]=high-.618*(high-low)
    return d


def simulate(df, psar_function, initial=10000.0, cost_bps=10.0, years=5):
    """Signal at prior close; market fill at next open, with per-side bps costs.
    Enter if close lies inside 38.2%-61.8% zone and SMA50>SMA200.
    Exit on bearish PSAR or close below PSAR. All-in fractional units, no leverage.
    """
    if initial<=0 or cost_bps<0 or cost_bps>=10000: raise ValueError("Invalid capital or costs")
    d=prepare(df,psar_function)
    if len(d)<220: raise ValueError("At least 220 trading bars required")
    start=d.index[-1]-pd.DateOffset(years=int(years))
    eligible=np.flatnonzero(d.index>=start)
    if len(eligible)<2: raise ValueError("Not enough bars in selected period")
    first=max(eligible[0],201)
    if first>=len(d)-1: raise ValueError("Not enough data after indicator warmup")
    cash=float(initial); units=0.0; entry_cost=0.0; entry_date=None
    rate=cost_bps/10000.0; trades=[]; curve=[]
    for i in range(first,len(d)):
        prev=d.iloc[i-1]; now=d.iloc[i]
        opening=float(now["Open"]); closing=float(now["Close"])
        if not np.isfinite(opening) or opening<=0 or not np.isfinite(closing) or closing<=0: continue
        if units>0 and (not bool(prev["Bull"]) or float(prev["Close"])<float(prev["PSAR"])):
            cash=units*opening*(1-rate)
            trades.append({"Entry":entry_date,"Exit":d.index[i],"Entry price":entry_cost,"Exit price":opening,"Return %":round((cash/entry_value-1)*100,2),"Reason":"PSAR exit"})
            units=0.0
        if units==0 and np.isfinite(prev["BuyUpper"]) and np.isfinite(prev["SMA200"]):
            trend=float(prev["SMA50"])>float(prev["SMA200"])
            zone=float(prev["BuyLower"])<=float(prev["Close"])<=float(prev["BuyUpper"])
            if trend and zone and bool(prev["Bull"]):
                entry_value=cash; units=cash/(opening*(1+rate)); entry_cost=opening;entry_date=d.index[i];cash=0.0
        curve.append((d.index[i],cash+units*closing))
    if not curve: raise ValueError("No valid daily observations")
    # Open position marked to market; not counted as a closed winning trade.
    equity=pd.Series(dict(curve),name="Strategy")
    benchmark_open=float(d.iloc[first]["Open"])
    benchmark=d.loc[equity.index,"Close"] / benchmark_open * initial
    benchmark.name="Buy & Hold"
    def metrics(series):
        total=series.iloc[-1]/initial-1
        days=max((series.index[-1]-series.index[0]).days,1)
        cagr=(series.iloc[-1]/initial)**(365.25/days)-1
        dd=(series/series.cummax()-1).min()
        return {"Return %":round(total*100,2),"CAGR %":round(cagr*100,2),"Max drawdown %":round(dd*100,2)}
    return {"equity":pd.concat([equity,benchmark],axis=1),"strategy":metrics(equity),"benchmark":metrics(benchmark),"trades":pd.DataFrame(trades),"open_position":units>0,"start":equity.index[0],"end":equity.index[-1]}
