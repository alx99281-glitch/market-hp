"""Insights 2026-12-29 (SGT): US session 2026-12-28.
Cards: (1) memory after CXMT delisting: US close vs Asia, lead-lag to Kioxia/SK hynix
(2) ASML +4% on first full US day after 'will sign': does ASML lead Tokyo equipment next day
(3) gold on risk-off days: is gold still a hedge in 2026
(4) MOVE +7% / 2y auction: what happens after rate-vol jumps while VIX is calm
"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
W = D.pivot(index='date', columns='ticker', values='close').sort_index()
W.index = pd.to_datetime(W.index)
ASOF = pd.Timestamp('2026-12-28')
W = W[W.index <= ASOF]
out = {}
def r1(t, d=ASOF):
    s = W[t].dropna(); s = s[s.index <= d]
    return round((s.iloc[-1] / s.iloc[-2] - 1) * 100, 2), str(s.index[-1].date())
def chg(t, a, b):
    s = W[t].dropna(); return round((s[s.index <= b].iloc[-1] / s[s.index <= a].iloc[-1] - 1) * 100, 2)

# ---------- 1. memory ----------
mem = ['MU', 'SNDK', 'WDC', 'STX', '000660.KS', '005930.KS', '285A.T']
c1 = {'day': {t: r1(t) for t in mem}}
for t in ['MU', 'SNDK', '000660.KS', '285A.T']:
    s = W[t].dropna(); hi = s[s.index > ASOF - pd.Timedelta(days=365)].max()
    c1.setdefault('from_52w_high', {})[t] = round((s.iloc[-1] / hi - 1) * 100, 2)
    c1.setdefault('m1', {})[t] = chg(t, ASOF - pd.Timedelta(days=30), ASOF)
# lead-lag: MU return on US day t -> next Asia session (first date > t) for 285A.T and 000660.KS
mu = W['MU'].dropna().pct_change() * 100
res = {}
for a in ['285A.T', '000660.KS']:
    s = W[a].dropna(); ra = s.pct_change() * 100
    rows = []
    for d, v in mu.items():
        if d < s.index[0] + pd.Timedelta(days=5) or np.isnan(v): continue
        nxt = ra[ra.index > d]
        same = ra[ra.index == d]
        if len(nxt) == 0 or len(same) == 0: continue
        rows.append((d, v, same.iloc[0], nxt.iloc[0]))
    df = pd.DataFrame(rows, columns=['d', 'mu', 'asia_same', 'asia_next']).dropna()
    df = df[df.d >= '2025-01-01']
    corr_next = round(df.mu.corr(df.asia_next), 2)
    # condition: Asia fell >=3% on the same calendar day, MU that US day fell less than 2.5% (US 'held')
    cond = df[(df.asia_same <= -3) & (df.mu > -2.5)]
    cond_b = df[(df.asia_same <= -3) & (df.mu <= -2.5)]
    res[a] = {'n_all': len(df), 'corr_mu_to_next_asia': corr_next,
              'cond_asia_down3_mu_held': {'n': len(cond), 'next_median': round(cond.asia_next.median(), 2) if len(cond) else None,
                                          'next_up': int((cond.asia_next > 0).sum()),
                                          'dates': [str(x.date()) for x in cond.d.tail(6)]},
              'cond_asia_down3_mu_down': {'n': len(cond_b), 'next_median': round(cond_b.asia_next.median(), 2) if len(cond_b) else None,
                                          'next_up': int((cond_b.asia_next > 0).sum())}}
c1['leadlag'] = res
out['memory'] = c1

# ---------- 2. ASML vs Tokyo equipment ----------
c2 = {'day': {t: r1(t) for t in ['ASML', '^SOX', 'SMH', 'NVDA', 'AMD', 'AVGO', 'TSM']},
      'asml_1218_1228': chg('ASML', pd.Timestamp('2026-12-18'), ASOF),
      'tel_1218_1225': chg('8035.T', pd.Timestamp('2026-12-18'), pd.Timestamp('2026-12-25')),
      'adv_1218_1225': chg('6857.T', pd.Timestamp('2026-12-18'), pd.Timestamp('2026-12-25')),
      'asml_1218_1224': chg('ASML', pd.Timestamp('2026-12-18'), pd.Timestamp('2026-12-24'))}
asml = W['ASML'].dropna().pct_change() * 100
sox = W['^SOX'].dropna().pct_change() * 100
for j in ['8035.T', '6857.T']:
    s = W[j].dropna(); rj = s.pct_change() * 100
    rows = []
    for d, v in asml.items():
        if d < pd.Timestamp('2010-01-01') or np.isnan(v): continue
        nxt = rj[rj.index > d]
        if len(nxt) == 0 or (nxt.index[0] - d).days > 4: continue
        rows.append((d, v, sox.get(d, np.nan), nxt.iloc[0]))
    df = pd.DataFrame(rows, columns=['d', 'asml', 'sox', 'next']).dropna()
    big = df[(df.asml >= 4) & (df.sox < 2)]  # ASML-specific jump, SOX modest
    big_all = df[df.asml >= 4]
    c2[j] = {'n_all': len(df), 'corr': round(df.asml.corr(df.next), 2),
             'asml4_sox_lt2': {'n': len(big), 'next_median': round(big.next.median(), 2), 'next_up': int((big.next > 0).sum()),
                               'recent': [[str(x.d.date()), round(x.asml, 2), round(x.next, 2)] for x in big.tail(5).itertuples()]},
             'asml4_all': {'n': len(big_all), 'next_median': round(big_all.next.median(), 2), 'next_up': int((big_all.next > 0).sum())}}
out['equipment'] = c2

# ---------- 3. gold as hedge ----------
g = W['GC=F'].dropna().pct_change() * 100
sp = W['^GSPC'].dropna().pct_change() * 100
vix = W['^VIX'].dropna().pct_change() * 100
dx = W['DX-Y.NYB'].dropna().pct_change() * 100
tnx = W['^TNX'].dropna().diff() * 100  # bp (TNX in % units)
df = pd.concat([g, sp, vix, dx, tnx], axis=1, sort=True, keys=['g', 'sp', 'vix', 'dx', 'tnx']).dropna()
df = df[df.index >= '2006-01-01']
riskoff = df[(df.sp <= -0.75) | (df.vix >= 8)]
by = riskoff.groupby(riskoff.index.year).g.agg(['count', 'mean', lambda x: (x > 0).mean() * 100])
by.columns = ['n', 'mean', 'up_pct']
c3 = {'day': {t: r1(t) for t in ['GC=F', 'SI=F', 'DX-Y.NYB', '^TNX', 'CL=F', '^GVZ', 'GLD', 'GDX']},
      'riskoff_def': 'S&P500 -0.75%以下 または VIX +8%以上',
      'riskoff_by_year': {int(k): [int(v.n), round(v['mean'], 2), round(v.up_pct, 1)] for k, v in by.iterrows() if k >= 2018},
      'riskoff_2006_2025': {'n': int(len(riskoff[riskoff.index.year <= 2025])), 'mean': round(riskoff[riskoff.index.year <= 2025].g.mean(), 2),
                            'up_pct': round((riskoff[riskoff.index.year <= 2025].g > 0).mean() * 100, 1)}}
corr = {}
for y in range(2018, 2027):
    x = df[df.index.year == y]
    corr[y] = {'g_dx': round(x.g.corr(x.dx), 2), 'g_tnx': round(x.g.corr(x.tnx), 2), 'g_sp': round(x.g.corr(x.sp), 2)}
c3['corr_by_year'] = corr
gs = W['GC=F'].dropna()
c3['gold_ytd'] = chg('GC=F', pd.Timestamp('2025-12-31'), ASOF)
c3['gold_from_peak'] = round((gs.iloc[-1] / gs[gs.index.year == 2026].max() - 1) * 100, 2)
c3['gold_peak_2026'] = [str(gs[gs.index.year == 2026].idxmax().date()), round(gs[gs.index.year == 2026].max(), 1)]
out['gold'] = c3

# ---------- 4. MOVE jump with calm VIX ----------
mv = W['^MOVE'].dropna()
mvr = mv.pct_change() * 100
spx = W['^GSPC'].dropna(); t10 = W['^TNX'].dropna()
rows = []
for d, v in mvr.items():
    if np.isnan(v) or v < 7: continue
    vv = vix.get(d, np.nan)
    if np.isnan(vv) or vv > 8: continue
    i = spx.index.get_indexer([d])[0]
    if i < 0 or i + 20 >= len(spx): continue
    f5 = (spx.iloc[i + 5] / spx.iloc[i] - 1) * 100; f20 = (spx.iloc[i + 20] / spx.iloc[i] - 1) * 100
    j = t10.index.get_indexer([d])[0]
    y20 = (t10.iloc[j + 20] - t10.iloc[j]) * 100 if j >= 0 and j + 20 < len(t10) else np.nan
    m20 = mv.iloc[mv.index.get_indexer([d])[0] + 20] / mv.loc[d] * 100 - 100 if mv.index.get_indexer([d])[0] + 20 < len(mv) else np.nan
    rows.append((d, v, vv, f5, f20, y20, m20))
ev = pd.DataFrame(rows, columns=['d', 'move', 'vix', 'sp5', 'sp20', 'tnx20bp', 'move20']).dropna()
# all-days baseline
base20 = (spx.shift(-20) / spx - 1).dropna() * 100
base20 = base20[base20.index >= mv.index[0]]
c4 = {'day': {t: r1(t) for t in ['^MOVE', '^VIX', '^VIX9D', '^TNX', '^FVX', '^IRX', '^TYX', 'TLT', 'IEF']},
      'move_level': round(mv.iloc[-1], 2), 'move_pct_5y': round((mv[mv.index > ASOF - pd.Timedelta(days=1826)] < mv.iloc[-1]).mean() * 100, 1),
      'events': {'def': 'MOVE +7%以上 かつ VIX +8%以下', 'n': len(ev), 'sp20_median': round(ev.sp20.median(), 2), 'sp20_up': int((ev.sp20 > 0).sum()),
                 'sp5_median': round(ev.sp5.median(), 2), 'tnx20_median_bp': round(ev.tnx20bp.median(), 1), 'tnx20_up': int((ev.tnx20bp > 0).sum()),
                 'move20_median': round(ev.move20.median(), 1), 'move20_up': int((ev.move20 > 0).sum()),
                 'recent': [[str(x.d.date()), round(x.move, 1), round(x.sp20, 2), round(x.tnx20bp, 1)] for x in ev.tail(6).itertuples()],
                 'start': str(ev.d.iloc[0].date()) if len(ev) else None},
      'baseline_sp20_median': round(base20.median(), 2), 'baseline_sp20_up_pct': round((base20 > 0).mean() * 100, 1),
      'tnx_ytd_bp': round((t10.iloc[-1] - t10[t10.index <= '2025-12-31'].iloc[-1]) * 100, 1),
      'fvx_minus_irx': round(W['^FVX'].dropna().iloc[-1] - W['^IRX'].dropna().iloc[-1], 3)}
out['ratesvol'] = c4

# snapshot
out['snap'] = {t: [round(W[t].dropna().iloc[-1], 3), r1(t)[0]] for t in ['^GSPC', '^NDX', '^DJI', '^SOX', '^VIX', '^MOVE', '^TNX', 'GC=F', 'CL=F', 'DX-Y.NYB', 'JPY=X', 'NKD=F', 'NG=F', 'CNY=X', 'BTC-USD']}
out['snap']['spx_ytd'] = chg('^GSPC', pd.Timestamp('2025-12-31'), ASOF)
out['snap']['spx_dec'] = chg('^GSPC', pd.Timestamp('2026-11-30'), ASOF)
json.dump(out, open('/home/user/market-hp/insights/data/analysis/2026-12-29.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
