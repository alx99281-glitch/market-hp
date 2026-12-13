"""週末版 2026-12-14(SGT月曜)。データは2026-12-11(金)NY引けまで。
1) 原油: 金曜の急落と週末のホルムズ機雷報道。過去の「金曜の大幅安」後の翌取引日・翌週
2) オラクル決算(12/14引け後): 過去の決算翌日の値動き、波及(AI関連の同日の値動き)
3) アンソロピックのロックアップ(12/15): 出来高との比較、IPO価格比
4) 12月中旬の下落: S&P500の週-3%以上の下落と年末までのリターン、季節性
"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
D['date'] = pd.to_datetime(D['date'])
px = D.pivot_table(index='date', columns='ticker', values='close')
vol = D.pivot_table(index='date', columns='ticker', values='volume')
op = D.pivot_table(index='date', columns='ticker', values='open')
ASOF = pd.Timestamp('2026-12-11')
px = px[px.index <= ASOF]; vol = vol[vol.index <= ASOF]; op = op[op.index <= ASOF]
out = {}
r = lambda x: round(float(x), 2)

# ---------- 1) 原油 ----------
wti = px['CL=F'].dropna(); brent = px['BZ=F'].dropna()
wr = wti.pct_change() * 100
o = {'wti_close': r(wti.iloc[-1]), 'wti_1d': r(wr.iloc[-1]),
     'wti_1w': r((wti.iloc[-1] / wti.loc[:'2026-12-04'].iloc[-1] - 1) * 100),
     'brent_close': r(brent.iloc[-1]), 'brent_1d': r(brent.pct_change().iloc[-1] * 100),
     'brent_1w': r((brent.iloc[-1] / brent.loc[:'2026-12-04'].iloc[-1] - 1) * 100),
     'ovx': r(px['^OVX'].dropna().iloc[-1]),
     'ovx_pctile_since2007': r((px['^OVX'].dropna() < px['^OVX'].dropna().iloc[-1]).mean() * 100)}
# 金曜(週の最終取引日)で -5%以下
w = wti[wti.index >= '2000-01-01']
wk = w.index.to_series().dt.to_period('W')
last_of_week = w.index.to_series().groupby(wk).transform('max') == w.index.to_series()
wrr = w.pct_change() * 100
ev = [d for d in w.index[last_of_week.values] if wrr.loc[d] <= -5 and d < ASOF]
rows = []
for d in ev:
    i = w.index.get_loc(d)
    if i + 5 >= len(w): continue
    nxt = (w.iloc[i + 1] / w.iloc[i] - 1) * 100
    gap = (op['CL=F'].loc[w.index[i + 1]] / w.iloc[i] - 1) * 100 if not np.isnan(op['CL=F'].get(w.index[i + 1], np.nan)) else np.nan
    n5 = (w.iloc[i + 5] / w.iloc[i] - 1) * 100
    rows.append({'date': str(d.date()), 'fri': r(wrr.loc[d]), 'next_day': r(nxt), 'next_open_gap': (r(gap) if not np.isnan(gap) else None), 'next_5d': r(n5)})
df = pd.DataFrame(rows)
o['fri_drop5_n'] = len(df)
o['fri_drop5_next_day_up'] = int((df.next_day > 0).sum())
o['fri_drop5_next_day_median'] = r(df.next_day.median())
o['fri_drop5_next_day_abs_median'] = r(df.next_day.abs().median())
o['fri_drop5_next5_up'] = int((df.next_5d > 0).sum()); o['fri_drop5_next5_median'] = r(df.next_5d.median())
o['all_next_day_abs_median_since2000'] = r(wrr.abs().median())
g = df.dropna(subset=['next_open_gap'])
o['gap_n'] = len(g); o['gap_abs_median'] = r(g.next_open_gap.abs().median()); o['gap_up'] = int((g.next_open_gap > 0).sum())
o['events_recent'] = rows[-8:]
# 2026年: 原油と日経・S&P500の連動
y = px.loc['2026-03-01':, ['CL=F', '^N225', '^GSPC', 'JPY=X', '^TNX']].pct_change()
o['corr_2026mar_wti_vs_n225_nextday'] = r(y['CL=F'].corr(y['^N225'].shift(-1)))
o['corr_2026mar_wti_vs_spx'] = r(y['CL=F'].corr(y['^GSPC']))
o['corr_2026mar_wti_vs_usdjpy'] = r(y['CL=F'].corr(y['JPY=X']))
# 原油の大きな日(|Δ|>=5%)の数 2026年
o['wti_abs5_days_2026'] = int((wr.loc['2026-01-01':].abs() >= 5).sum())
o['wti_ytd'] = r((wti.iloc[-1] / wti.loc[:'2025-12-31'].iloc[-1] - 1) * 100)
o['wti_2026_high'] = r(wti.loc['2026-01-01':].max()); o['wti_2026_high_date'] = str(wti.loc['2026-01-01':].idxmax().date())
out['oil'] = o

# ---------- 2) オラクル ----------
orcl = px['ORCL'].dropna(); ov = vol['ORCL'].dropna(); oo = op['ORCL']
orr = orcl.pct_change() * 100
# 決算翌日: 3,6,9,12月の各窓で出来高最大の日(2018年以降)。日足の出来高から推定
cand = []
for y_ in range(2018, 2027):
    for m, lo, hi in [(3, 5, 25), (6, 5, 25), (9, 1, 20), (12, 5, 22)]:
        s = ov[(ov.index.year == y_) & (ov.index.month == m) & (ov.index.day >= lo) & (ov.index.day <= hi)]
        if len(s) == 0: continue
        d = s.idxmax()
        if d >= pd.Timestamp('2026-12-01'): continue
        if s.max() < 1.8 * ov.loc[:d].iloc[-61:-1].median(): continue
        i = orcl.index.get_loc(d)
        cand.append({'date': str(d.date()), 'ret': r(orr.loc[d]),
                     'gap': r((oo.loc[d] / orcl.iloc[i - 1] - 1) * 100),
                     'vol_x': r(s.max() / ov.loc[:d].iloc[-61:-1].median())})
ce = pd.DataFrame(cand)
oc = {'n': len(ce), 'events': cand[-12:]}
last8 = ce.tail(8); last12 = ce.tail(12)
oc['last8_abs_median'] = r(last8.ret.abs().median()); oc['last8_up'] = int((last8.ret > 0).sum())
oc['last12_abs_median'] = r(last12.ret.abs().median()); oc['last12_abs_max'] = r(last12.ret.abs().max())
oc['last12_ge15'] = int((last12.ret.abs() >= 15).sum())
oc['all_abs_median'] = r(ce.ret.abs().median())
oc['close'] = r(orcl.iloc[-1]); oc['peak'] = r(orcl.max()); oc['peak_date'] = str(orcl.idxmax().date())
oc['from_peak'] = r((orcl.iloc[-1] / orcl.max() - 1) * 100)
oc['from_2026_09_close'] = None
sep = orcl.loc['2026-09-01':'2026-09-30']
oc['sep2026_high'] = r(sep.max())
oc['from_sep2026_high'] = r((orcl.iloc[-1] / sep.max() - 1) * 100)
oc['ytd'] = r((orcl.iloc[-1] / orcl.loc[:'2025-12-31'].iloc[-1] - 1) * 100)
oc['realized_vol_20d_ann'] = r(orr.iloc[-20:].std() * np.sqrt(252))
# 波及: 決算翌日のORCLと他の同日の値動き(2024年以降)
peers = ['NVDA', 'AVGO', 'CRWV', 'NBIS', 'SMH', 'MSFT', 'AMD', 'MU']
spill = []
for e in cand:
    d = pd.Timestamp(e['date'])
    if d < pd.Timestamp('2024-01-01'): continue
    row = {'date': e['date'], 'ORCL': e['ret']}
    for p in peers:
        s = px[p].pct_change() * 100
        row[p] = r(s.loc[d]) if d in s.index and not np.isnan(s.loc[d]) else None
    spill.append(row)
oc['spill'] = spill
sp = pd.DataFrame(spill).set_index('date')
oc['spill_same_sign'] = {p: f"{int(((np.sign(sp[p]) == np.sign(sp.ORCL)) & sp[p].notna()).sum())}/{int(sp[p].notna().sum())}" for p in peers}
# 60日相関
rets = px[['ORCL', 'CRWV', 'NBIS', 'ANT', 'NVDA', 'AVGO', 'MSFT', 'SMH']].pct_change().iloc[-60:]
oc['corr60'] = {k: r(v) for k, v in rets.corr()['ORCL'].drop('ORCL').items()}
out['oracle'] = oc

# ---------- 3) アンソロピック ----------
a = px['ANT'].dropna(); av = vol['ANT'].dropna()
an = {'first_date': str(a.index[0].date()), 'close': r(a.iloc[-1]), 'ipo_price': 83.0,
      'vs_ipo': r((a.iloc[-1] / 83 - 1) * 100), 'low': r(D[D.ticker == 'ANT'].low.min()),
      'high_close': r(a.max()), 'from_high_close': r((a.iloc[-1] / a.max() - 1) * 100),
      'adv10_m': r(av.iloc[-10:].mean() / 1e6), 'adv5_m': r(av.iloc[-5:].mean() / 1e6),
      'unlock_m': 303, 'unlock_days_of_adv10': r(303e6 / av.iloc[-10:].mean()),
      'unlock_value_bn': r(303e6 * a.iloc[-1] / 1e9),
      'days': len(a), 'cum_volume_m': r(av.sum() / 1e6),
      'vol_daily_ann_since_ipo': r(a.pct_change().std() * np.sqrt(252) * 100)}
# 11/19(上場日)以降の推移、11/24〜25の安値後の反発
an['rebound_from_low_close'] = r((a.iloc[-1] / a.min() - 1) * 100); an['low_close'] = r(a.min()); an['low_close_date'] = str(a.idxmin().date())
ar = a.pct_change()
for p in ['ORCL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'CRWV']:
    an[f'corr_since_ipo_{p}'] = r(ar.corr(px[p].pct_change().loc[a.index]))
an['n_corr'] = int(ar.notna().sum())
out['anthropic'] = an

# ---------- 4) 12月中旬の下落と年末 ----------
spx = px['^GSPC'].dropna()
res = []
for yy in range(1950, 2026):
    s = spx[spx.index.year == yy]
    if len(s) < 200: continue
    d = s[(s.index.month == 12) & (s.index.day <= 11)].index
    if len(d) == 0: continue
    d = d[-1]
    i = spx.index.get_loc(d)
    wk_ret = (spx.iloc[i] / spx.iloc[i - 5] - 1) * 100
    dd = (spx.iloc[i] / spx.iloc[:i + 1].iloc[-252:].max() - 1) * 100
    ye = (s.iloc[-1] / spx.iloc[i] - 1) * 100
    nxt_wk = (spx.iloc[i + 5] / spx.iloc[i] - 1) * 100
    res.append({'year': yy, 'date': str(d.date()), 'wk5d': r(wk_ret), 'dd_252': r(dd), 'to_ye': r(ye), 'next5': r(nxt_wk)})
R = pd.DataFrame(res)
cur_i = len(spx) - 1
sz = {'spx': r(spx.iloc[-1]), 'wk5d': r((spx.iloc[-1] / spx.iloc[-6] - 1) * 100),
      'dd_252': r((spx.iloc[-1] / spx.iloc[-252:].max() - 1) * 100), 'peak_date': str(spx.iloc[-252:].idxmax().date()),
      'ytd': r((spx.iloc[-1] / spx.loc[:'2025-12-31'].iloc[-1] - 1) * 100),
      'n_years': len(R), 'all_to_ye_up': int((R.to_ye > 0).sum()), 'all_to_ye_median': r(R.to_ye.median()),
      'all_next5_up': int((R.next5 > 0).sum()), 'all_next5_median': r(R.next5.median())}
W = R[R.wk5d <= -2.5]
sz['wk_le_m2_5'] = W.to_dict('records'); sz['wk_n'] = len(W)
sz['wk_to_ye_up'] = int((W.to_ye > 0).sum()); sz['wk_to_ye_median'] = r(W.to_ye.median())
sz['wk_next5_up'] = int((W.next5 > 0).sum()); sz['wk_next5_median'] = r(W.next5.median())
X = R[R.dd_252 <= -7]
sz['dd_le_m7'] = X.to_dict('records'); sz['dd_n'] = len(X)
sz['dd_to_ye_up'] = int((X.to_ye > 0).sum()); sz['dd_to_ye_median'] = r(X.to_ye.median())
# 2000年以降に限定
R2 = R[R.year >= 2000]
sz['since2000_n'] = len(R2); sz['since2000_next5_up'] = int((R2.next5 > 0).sum()); sz['since2000_next5_median'] = r(R2.next5.median())
sz['since2000_to_ye_up'] = int((R2.to_ye > 0).sum()); sz['since2000_to_ye_median'] = r(R2.to_ye.median())
# 幅: S&P500採用銘柄の50日線上の比率
P = pd.read_parquet('daily-review/data/prices.parquet')
P.columns = [c.lower() for c in P.columns]
pc = P.pivot_table(index='date', columns='ticker', values='close') if 'ticker' in P.columns else None
if pc is not None:
    pc.index = pd.to_datetime(pc.index)
    above = (pc > pc.rolling(50).mean()).sum(axis=1) / pc.notna().sum(axis=1) * 100
    above = above.iloc[50:]
    sz['breadth_last_date'] = str(above.index[-1].date()); sz['breadth_above50'] = r(above.iloc[-1])
    sz['breadth_5d_ago'] = r(above.iloc[-6]); sz['breadth_pctile_3y'] = r((above < above.iloc[-1]).mean() * 100)
# 金利・ドル円・VIX
for t in ['^VIX', '^TNX', 'JPY=X', 'DX-Y.NYB', '^IRX']:
    s = px[t].dropna(); sz[t] = r(s.iloc[-1]); sz[t + '_1w'] = r(s.iloc[-1] - s.loc[:'2026-12-04'].iloc[-1])
out['december'] = sz
json.dump(out, open('insights/data/analysis/2026-12-14.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
