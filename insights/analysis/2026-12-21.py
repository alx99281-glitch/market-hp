"""Weekend edition 2026-12-21 (SGT). Data through 2026-12-18 (Fri) US close.
1. Santa window (last 5 trading days + first 2 of new year) conditional on drawdown from 52w high / Dec rally.
2. 10y near 5% ahead of core PCE (12/23): stock-bond correlation regime, NDX on big 10y-up days.
3. BOJ hike days (dates from reports, same as asia_2026-12-18.py): USDJPY 1/5/20 days later.
4. Oil: WTI/Brent weekly, Brent-WTI spread, XLE vs WTI divergence, OVX.
"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
D['date'] = pd.to_datetime(D['date'])
px = D.pivot_table(index='date', columns='ticker', values='close').sort_index()
ASOF = pd.Timestamp('2026-12-18')
px = px[px.index <= ASOF]
out = {"asof": "2026-12-18"}
r2 = lambda x: None if x is None or pd.isna(x) else round(float(x), 2)

# ---------- 1. Santa window
spx = px['^GSPC'].dropna()
rows = []
for y in range(2000, 2026):
    s = spx[(spx.index.year == y) | (spx.index.year == y + 1)]
    dec = s[(s.index.year == y) & (s.index.month == 12)]
    jan = s[(s.index.year == y + 1) & (s.index.month == 1)]
    if len(dec) < 10 or len(jan) < 2: continue
    start = dec.index[-6]  # close before last 5 trading days
    end = jan.index[1]
    # state at ~Dec 18 equivalent: last trading day on/before Dec 18
    ref = dec[dec.index.day <= 18].index[-1]
    hi = spx[(spx.index <= ref) & (spx.index > ref - pd.Timedelta(days=365))].max()
    dd = spx[ref] / hi - 1
    wk = spx[ref] / spx[spx.index <= ref - pd.Timedelta(days=7)].iloc[-1] - 1
    win = spx[end] / spx[start] - 1
    ref_to_end = spx[end] / spx[ref] - 1
    rows.append(dict(year=y, dd_pct=r2(dd*100), week_pct=r2(wk*100), window_pct=r2(win*100), ref_to_jan2_pct=r2(ref_to_end*100)))
df = pd.DataFrame(rows)
hi_now = spx[spx.index > ASOF - pd.Timedelta(days=365)].max()
dd_now = spx[ASOF]/hi_now-1
wk_now = spx[ASOF]/spx[spx.index <= ASOF - pd.Timedelta(days=7)].iloc[-1]-1
def summ(x):
    return dict(n=int(len(x)), up=int((x > 0).sum()), median=r2(x.median()), mean=r2(x.mean()), min=r2(x.min()), max=r2(x.max()))
out['santa'] = dict(now=dict(dd_pct=r2(dd_now*100), week_pct=r2(wk_now*100), high=r2(hi_now), high_date=str(spx[spx.index > ASOF - pd.Timedelta(days=365)].idxmax().date())),
    all=summ(df.window_pct), dd_le_5=summ(df[df.dd_pct <= -5].window_pct),
    dd_gt_5=summ(df[df.dd_pct > -5].window_pct),
    dd_le_5_ref=summ(df[df.dd_pct <= -5].ref_to_jan2_pct), all_ref=summ(df.ref_to_jan2_pct),
    rows=df.to_dict('records'))

# ---------- 2. 10y and stock-bond correlation
tnx = px['^TNX'].dropna()
spy = px['SPY'].dropna(); ndx = px['^NDX'].dropna()
j = pd.concat([spy.pct_change()*100, ndx.pct_change()*100, tnx.diff()*100], axis=1, keys=['spy','ndx','dy']).dropna()
corr60 = j['spy'].rolling(60).corr(j['dy'])
corr_now = corr60.iloc[-1]
c = corr60.dropna()
pct_rank = (c < corr_now).mean()*100
c2 = c[c.index >= '2023-01-01']
# NDX response on 10y up >=7bp days, last 1y vs 2023-
big = j[j.dy >= 7]
last1y = big[big.index > ASOF - pd.Timedelta(days=365)]
since22 = big[big.index >= '2022-01-01']
# PCE-like: does 10y >=5% matter? days 10y close>=5 since 2023
hi5 = tnx[tnx >= 5.0]
y5 = tnx[tnx.index >= '2026-01-01']
out['rates'] = dict(tnx_now=r2(tnx.iloc[-1]), corr60_now=r2(corr_now), corr60_pct_rank_since2000=r2(pct_rank),
    corr60_min_since2023=r2(c2.min()), corr60_max_since2023=r2(c2.max()),
    corr60_1m_ago=r2(corr60.iloc[-22]), corr60_3m_ago=r2(corr60.iloc[-64]),
    big_up_days_1y=dict(n=int(len(last1y)), ndx_median=r2(last1y.ndx.median()), ndx_down=int((last1y.ndx<0).sum())),
    big_up_days_since2022=dict(n=int(len(since22)), ndx_median=r2(since22.ndx.median()), ndx_down=int((since22.ndx<0).sum())),
    days_ge5_2026=int((y5>=5).sum()), first_ge5_2026=str(y5[y5>=5].index.min().date()) if (y5>=5).any() else None,
    max_2026=r2(y5.max()), max_2026_date=str(y5.idxmax().date()),
    dec_days_ge5=[str(d.date()) for d in y5[(y5>=5)&(y5.index>='2026-12-01')].index])
# 10y vs NDX in December
dec = px.loc['2026-11-28':ASOF, ['^TNX','^NDX','^GSPC','RSP']].dropna()
out['rates']['dec_path'] = [[str(i.date()), r2(v['^TNX']), r2(v['^NDX'])] for i, v in dec.iterrows()]

# ---------- 3. BOJ hikes vs USDJPY
jpy = px['JPY=X'].dropna()
hikes = ["2024-03-19", "2024-07-31", "2025-01-24", "2025-12-19", "2026-06-16", "2026-09-18", "2026-12-18"]
br = []
for h in hikes:
    t = pd.Timestamp(h)
    pre = jpy[jpy.index < t].iloc[-1]
    idx = jpy.index[jpy.index >= t]
    def after(k):
        return r2((jpy[idx[k]]/pre-1)*100) if len(idx) > k else None
    br.append(dict(date=h, pre=r2(pre), d0=after(0), d5=after(5), d20=after(20), lvl_d0=r2(jpy[idx[0]]) if len(idx) else None))
out['boj'] = dict(rows=br, jpy_now=r2(jpy.iloc[-1]), jpy_last_date=str(jpy.index[-1].date()),
    jpy_52w_high=r2(jpy[jpy.index > ASOF-pd.Timedelta(days=365)].max()), jpy_52w_high_date=str(jpy[jpy.index > ASOF-pd.Timedelta(days=365)].idxmax().date()),
    jpy_ytd_pct=r2((jpy.iloc[-1]/jpy[jpy.index < '2026-01-01'].iloc[-1]-1)*100))
# yen weaker 20d after hikes count
d20 = [b['d20'] for b in br if b['d20'] is not None]
out['boj']['d20_up'] = sum(1 for x in d20 if x > 0); out['boj']['d20_n'] = len(d20)

# ---------- 4. Oil
cl = px['CL=F'].dropna(); bz = px['BZ=F'].dropna(); xle = px['XLE'].dropna(); ovx = px['^OVX'].dropna()
spread = (bz - cl).dropna()
def chg(s, days):
    return r2((s.iloc[-1]/s[s.index <= ASOF - pd.Timedelta(days=days)].iloc[-1]-1)*100)
sp_hist = spread[spread.index >= '2015-01-01']
out['oil'] = dict(wti=r2(cl.iloc[-1]), brent=r2(bz.iloc[-1]), wti_1w=chg(cl,7), wti_1m=chg(cl,30), wti_3m=chg(cl,91),
    brent_1w=chg(bz,7), brent_1m=chg(bz,30), xle_1m=chg(xle,30), xle_3m=chg(xle,91), xle_1w=chg(xle,7),
    spread=r2(spread.iloc[-1]), spread_pct_rank_since2015=r2((sp_hist < spread.iloc[-1]).mean()*100),
    spread_1m_ago=r2(spread[spread.index <= ASOF-pd.Timedelta(days=30)].iloc[-1]),
    ovx=r2(ovx.iloc[-1]), ovx_pct_rank_since2008=r2((ovx < ovx.iloc[-1]).mean()*100), ovx_1m_ago=r2(ovx[ovx.index<=ASOF-pd.Timedelta(days=30)].iloc[-1]),
    wti_52w_high=r2(cl[cl.index > ASOF-pd.Timedelta(days=365)].max()), wti_52w_high_date=str(cl[cl.index > ASOF-pd.Timedelta(days=365)].idxmax().date()),
    wti_ytd=r2((cl.iloc[-1]/cl[cl.index<'2026-01-01'].iloc[-1]-1)*100))
# XLE/WTI 60d correlation of daily returns
jj = pd.concat([xle.pct_change(), cl.pct_change()], axis=1).dropna()
out['oil']['xle_wti_corr60'] = r2(jj.iloc[:,0].rolling(60).corr(jj.iloc[:,1]).iloc[-1])
out['oil']['xle_wti_corr60_median_since2015'] = r2(jj.iloc[:,0].rolling(60).corr(jj.iloc[:,1])['2015':].median())
json.dump(out, open('insights/data/analysis/2026-12-21.json','w'), ensure_ascii=False, indent=1)
print(json.dumps({k:v for k,v in out.items()}, ensure_ascii=False, indent=0)[:6000])
