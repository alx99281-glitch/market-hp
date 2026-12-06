"""週末版 2026-12-07: 23/5取引と東京、FOMC前の金利織り込み、ブロードコム決算前"""
import json, numpy as np, pandas as pd
D = '/tmp/market-data/'
d = pd.read_parquet(D + 'daily.parquet'); d['date'] = pd.to_datetime(d['date'])
px = d.pivot(index='date', columns='ticker', values='close')
op = d.pivot(index='date', columns='ticker', values='open')
vol = d.pivot(index='date', columns='ticker', values='volume')
fred = pd.read_parquet(D + 'fred.parquet'); fred['date'] = pd.to_datetime(fred['date'])
fr = fred.pivot(index='date', columns='series', values='value')
out = {}
r2 = lambda x: None if x is None or pd.isna(x) else round(float(x), 2)

# 1) SPY overnight vs intraday, and link with Tokyo session
s = pd.DataFrame({'o': op['SPY'], 'c': px['SPY']}).dropna()
s = s[s.index >= '2024-01-01']
s['gap'] = s['o'] / s['c'].shift(1) - 1
s['day'] = s['c'] / s['o'] - 1
s = s.dropna()
res = {'n': len(s), 'cum_gap': r2(((1 + s.gap).prod() - 1) * 100), 'cum_day': r2(((1 + s.day).prod() - 1) * 100),
       'absshare_gap': r2(s.gap.abs().sum() / (s.gap.abs().sum() + s.day.abs().sum()) * 100),
       'std_gap': r2(s.gap.std() * 100), 'std_day': r2(s.day.std() * 100)}
# Tokyo session (^N225 open->close on Tokyo date t) vs SPY gap (US close t-1 -> open t)
t = pd.DataFrame({'o': op['^N225'], 'c': px['^N225']}).dropna()
t = t[t.index >= '2024-01-01']; t['tky'] = t['c'] / t['o'] - 1
t['tgap'] = t['o'] / t['c'].shift(1) - 1
j = s.join(t[['tky', 'tgap']], how='inner').dropna()
res['corr_tokyo_day_vs_spy_gap_same_date'] = r2(j['tky'].corr(j['gap']))
# NKD=F vs N225: does Tokyo session move get "priced" before US open? use ES=F close (settles ~ 17:00ET) not ideal; use 1306 gap vs prior SPY day
sp_prev = s['day'].shift(0)
k = t.join(s[['day', 'gap']].shift(1).rename(columns={'day': 'spy_day_prev', 'gap': 'spy_gap_prev'}), how='inner').dropna()
res['corr_1306gap_vs_spy_prevday'] = r2(k['tgap'].corr(k['spy_day_prev']))
# share of SPY gap variance explained by Tokyo session move (R2)
res['r2_spy_gap_on_tokyo_day'] = r2(j['tky'].corr(j['gap']) ** 2 * 100)
# big gap days
big = j[j.gap.abs() > 0.01]
res['big_gap_n'] = len(big); res['big_gap_same_sign_tokyo'] = int((np.sign(big.gap) == np.sign(big.tky)).sum())
# recent 60d
j60 = j.tail(60)
res['corr60_tokyo_day_vs_spy_gap'] = r2(j60['tky'].corr(j60['gap']))
s60 = s.tail(60)
res['recent60_cum_gap'] = r2(((1 + s60.gap).prod() - 1) * 100); res['recent60_cum_day'] = r2(((1 + s60.day).prod() - 1) * 100)
res['recent60_absshare_gap'] = r2(s60.gap.abs().sum() / (s60.gap.abs().sum() + s60.day.abs().sum()) * 100)
out['overnight'] = res

# 2) rates: how much is priced beyond Dec hike? 2y vs 3m
r = pd.DataFrame({'irx': px['^IRX'], 'tnx': px['^TNX'], 'dgs2': fr.get('DGS2')}).ffill().loc[:px['^GSPC'].dropna().index.max()]
last = px['^GSPC'].dropna().index.max()  # 米国の最終取引日
rr = {'asof': str(last.date()), 'irx': r2(r['irx'].loc[last]), 'tnx': r2(r['tnx'].loc[last]),
      'dgs2': r2(fr['DGS2'].dropna().iloc[-1]), 'dgs2_date': str(fr['DGS2'].dropna().index[-1].date())}
dd = r.dropna()
dd['sp2_3m'] = dd['dgs2'] - dd['irx']
lastc = dd.index[-1]
rr['sp_2y_3m_bp'] = r2(dd['sp2_3m'].iloc[-1] * 100); rr['sp_date'] = str(lastc.date())
for k_, n in [('1m', 21), ('3m', 63)]:
    rr[f'irx_chg_{k_}_bp'] = r2((r['irx'].loc[last] - r['irx'].dropna().iloc[-1 - n]) * 100)
    rr[f'dgs2_chg_{k_}_bp'] = r2((dd['dgs2'].iloc[-1] - dd['dgs2'].iloc[-1 - n]) * 100)
    rr[f'tnx_chg_{k_}_bp'] = r2((r['tnx'].loc[last] - r['tnx'].dropna().iloc[-1 - n]) * 100)
# percentile of 2y-3m spread since 2000
rr['sp_pct_since2000'] = r2((dd['sp2_3m'] <= dd['sp2_3m'].iloc[-1]).mean() * 100)
# history: when 3m rose >=50bp in prior 6m (hiking) and 2y-3m <= current+10bp, forward 20d SPX
g = px['^GSPC']
dd['irx_6m'] = dd['irx'] - dd['irx'].shift(126)
cond = (dd['irx_6m'] >= 0.5)
dd['g'] = g.reindex(dd.index)
dd['f20'] = dd['g'].shift(-20) / dd['g'] - 1
cur = dd['sp2_3m'].iloc[-1]
grp = {}
for name, m in [('hiking_2y_above_3m_by_gt25bp', cond & (dd['sp2_3m'] > 0.25)), ('hiking_2y_within_25bp', cond & (dd['sp2_3m'].abs() <= 0.25)), ('hiking_2y_below_3m', cond & (dd['sp2_3m'] < -0.25))]:
    x = dd.loc[m, 'f20'].dropna()
    grp[name] = {'days': len(x), 'up_pct': r2((x > 0).mean() * 100), 'median': r2(x.median() * 100)}
rr['fwd20_by_regime'] = grp
rr['irx_6m_chg_bp'] = r2(dd['irx_6m'].iloc[-1] * 100)
# VIX vs implied
rr['vix'] = r2(px['^VIX'].loc[last]); rr['vix_chg_1w'] = r2((px['^VIX'].loc[last] / px['^VIX'].loc[:last].dropna().iloc[-6] - 1) * 100)
rr['bei10'] = r2(fr['T10YIE'].dropna().iloc[-1]); rr['real10'] = r2(fr['DFII10'].dropna().iloc[-1])
out['rates'] = rr

# 3) Broadcom ahead of earnings: estimate earnings reaction days from volume spikes in Mar/Jun/Sep/Dec
a = pd.DataFrame({'c': px['AVGO'], 'o': op['AVGO'], 'v': vol['AVGO']}).dropna()
a['ret'] = a['c'].pct_change(); a['v20'] = a['v'].rolling(20).mean().shift(1)
a = a[a.index >= '2016-01-01']
ev = []
for (y, mth), grp_ in a.groupby([a.index.year, a.index.month]):
    if mth not in (3, 6, 9, 12): continue
    w = grp_[(grp_.index.day >= 5) & (grp_.index.day <= 16)]
    if w.empty: continue
    i = (w['v'] / w['v20']).idxmax()
    if (w.loc[i, 'v'] / w.loc[i, 'v20']) < 1.8: continue
    ev.append({'date': str(i.date()), 'ret': r2(a.loc[i, 'ret'] * 100), 'volx': r2(w.loc[i, 'v'] / w.loc[i, 'v20'])})
rets = np.array([e['ret'] for e in ev])
rec = np.array([e['ret'] for e in ev[-8:]])
out['avgo'] = {'recent8_median_abs': r2(np.median(np.abs(rec))), 'recent8_up': int((rec > 0).sum()), 'events': ev, 'n': len(ev), 'median_abs': r2(np.median(np.abs(rets))), 'up': int((rets > 0).sum()),
               'recent8': ev[-8:]}
c = px['AVGO']; out['avgo'].update({'close': r2(c.loc[last]), 'peak': r2(c[c.index >= '2025-01-01'].max()),
    'peak_date': str(c[c.index >= '2025-01-01'].idxmax().date()), 'from_peak': r2((c.loc[last] / c[c.index >= '2025-01-01'].max() - 1) * 100),
    'ret_1w': r2((c.loc[last] / c.loc[:last].dropna().iloc[-6] - 1) * 100), 'ret_1m': r2((c.loc[last] / c.loc[:last].dropna().iloc[-22] - 1) * 100)})
lr = px.loc[:last, ['AVGO', 'ORCL', 'NVDA', '^SOX']].pct_change().tail(60)
out['avgo']['corr60'] = {k_: r2(lr['AVGO'].corr(lr[k_])) for k_ in ['ORCL', 'NVDA', '^SOX']}
lr1 = px[['AVGO', 'ORCL', 'NVDA']].pct_change()
lr1 = lr1[(lr1.index >= '2025-06-01') & (lr1.index < '2025-12-01')]
out['avgo']['corr_2025H2_orcl'] = r2(lr1['AVGO'].corr(lr1['ORCL']))
out['avgo']['ret_1204'] = r2(c.loc[:last].pct_change().loc[last] * 100)
try:
    f = json.load(open(D + 'fundamentals.json'))
    out['avgo']['fund'] = f.get('AVGO') if isinstance(f, dict) else None
except Exception as e:
    out['avgo']['fund'] = str(e)
out['spx'] = {'close': r2(g.loc[last]), 'ret_1w': r2((g.loc[last] / g.loc[:last].dropna().iloc[-6] - 1) * 100), 'ytd': r2((g.loc[last] / g[g.index < '2026-01-01'].iloc[-1] - 1) * 100)}
out['n225'] = {'close': r2(px['^N225'].dropna().iloc[-1]), 'date': str(px['^N225'].dropna().index[-1].date())}
out['usdjpy'] = r2(px['JPY=X'].dropna().iloc[-1])
out['btc'] = {'close': r2(px['BTC-USD'].dropna().iloc[-1]), 'date': str(px['BTC-USD'].dropna().index[-1].date())}
json.dump(out, open('insights/data/analysis/2026-12-07.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
