"""分析の視点 2026-12-04: 12/3(木)米国引けまでのデータで検証"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
P = D.pivot(index='date', columns='ticker', values='close').sort_index()
V = D.pivot(index='date', columns='ticker', values='volume').sort_index()
F = pd.read_parquet('/tmp/market-data/fred.parquet').pivot(index='date', columns='series', values='value').sort_index()
ASOF = pd.Timestamp('2026-12-03')
out = {}
def ret(t): return P[t].dropna().pct_change() * 100
def fwd(t, dates, n=20):
    s = P[t].dropna(); r = []
    for d in dates:
        i = s.index.searchsorted(d)
        if i + n < len(s) and s.index[i] == d: r.append((s.iloc[i + n] / s.iloc[i] - 1) * 100)
    r = np.array(r); return {'n': int(len(r)), 'up': int((r > 0).sum()), 'median': round(float(np.median(r)), 2) if len(r) else None}
def sigma(t):
    r = ret(t); return round(float(r.loc[ASOF] / r.loc[:ASOF].iloc[-251:-1].std()), 2)

# 1. Bitcoin crash
b = ret('BTC-USD'); bt = b.loc[:ASOF]
big = bt[bt <= -11].drop(ASOF, errors='ignore')
lvl = P['BTC-USD'].dropna()
prior_low = lvl.loc[:ASOF].iloc[:-1]; below = prior_low[prior_low <= lvl.loc[ASOF]]
nd = ret('^NDX'); g = ret('GC=F')
j = pd.concat([b.rename('btc'), nd.rename('ndx')], axis=1).dropna()
corr30 = j['btc'].rolling(30).corr(j['ndx'])
sp = pd.concat([b.rename('btc'), g.rename('gold'), ret('^VIX').rename('vix'), nd.rename('ndx')], axis=1).dropna()
crash = sp[sp.btc <= -8].drop(ASOF, errors='ignore')
out['btc'] = {
  'ret_1d': round(float(b.loc[ASOF]), 2), 'sigma': sigma('BTC-USD'), 'close': round(float(lvl.loc[ASOF]), 1),
  'days_le_-11_since': str(bt.index[0].date()), 'n_le_-11': int(len(big)), 'last_le_-11': [str(x.date()) for x in big.index[-5:]],
  'fwd20_after_le_-11': fwd('BTC-USD', big.index),
  'last_date_closed_below': str(below.index[-1].date()) if len(below) else None,
  'drawdown_from_high_pct': round(float(lvl.loc[ASOF] / lvl.loc[:ASOF].max() - 1) * 100, 2),
  'high_date': str(lvl.loc[:ASOF].idxmax().date()),
  'corr30_btc_ndx_now': round(float(corr30.loc[ASOF]), 2), 'corr30_btc_ndx_prev': round(float(corr30.iloc[-2]), 2),
  'corr30_btc_ndx_sep1': round(float(corr30.loc['2026-09-01':].iloc[0]), 2),
  'corr90_btc_ndx': round(float(j['btc'].iloc[-90:].corr(j['ndx'].iloc[-90:])), 2),
  'btc_le_-8_days_matched': int(len(crash)), 'gold_median_on_those': round(float(crash.gold.median()), 2),
  'gold_up_on_those': int((crash.gold > 0).sum()), 'gold_ge_2_on_those': int((crash.gold >= 2).sum()),
  'gold_ge2_dates': [str(x.date()) for x in crash[crash.gold >= 2].index],
  'vix_median_chg_on_those': round(float(crash.vix.median()), 2), 'vix_today': round(float(sp.vix.loc[ASOF]), 2),
  'ndx_median_on_those': round(float(crash.ndx.median()), 2),
  'ibit_ret': round(float(ret('IBIT').loc[ASOF]), 2), 'ibit_vol_x20': round(float(V['IBIT'].loc[ASOF] / V['IBIT'].loc[:ASOF].iloc[-21:-1].mean()), 2),
  'mstr_ret': round(float(ret('MSTR').loc[ASOF]), 2), 'mstr_vol_x20': round(float(V['MSTR'].loc[ASOF] / V['MSTR'].loc[:ASOF].iloc[-21:-1].mean()), 2),
  'eth': round(float(ret('ETH-USD').loc[ASOF]), 2), 'sol': round(float(ret('SOL-USD').loc[ASOF]), 2), 'xrp': round(float(ret('XRP-USD').loc[ASOF]), 2),
  'mstr_beta_btc_60d': None,
}
m = pd.concat([ret('MSTR').rename('m'), b.rename('b')], axis=1).dropna().iloc[-61:-1]
out['btc']['mstr_beta_btc_60d'] = round(float(np.polyfit(m.b, m.m, 1)[0]), 2)

# 2. Semis up, NVDA & hyperscalers down
names = ['^SOX', 'NVDA', 'AMD', 'MU', 'SNDK', 'WDC', 'STX', 'MRVL', 'AVGO', 'TSM', 'ASML', 'ARM', 'DELL', 'MSFT', 'META', 'AMZN', 'GOOGL', 'ORCL', 'AAPL', 'IGV', 'XLK', 'CRWV', 'NBIS', 'ANT']
out['semis_today'] = {t: round(float(ret(t).loc[ASOF]), 2) for t in names if t in P and ASOF in ret(t).index}
x = pd.concat([ret('^SOX').rename('sox'), ret('NVDA').rename('nvda'), ret('MSFT').rename('msft'), ret('META').rename('meta'), ret('AMZN').rename('amzn')], axis=1).dropna()
c1 = x[(x.sox >= 3.5) & (x.nvda < 0)].drop(ASOF, errors='ignore')
c2 = x[(x.sox >= 3) & (x.msft < 0) & (x.meta < 0) & (x.amzn < 0)].drop(ASOF, errors='ignore')
out['semis'] = {
  'sox_ge3.5_nvda_down_n': int(len(c1)), 'dates': [str(d.date()) for d in c1.index], 'sox_days_ge3.5': int((x.sox >= 3.5).sum()),
  'fwd20_sox': fwd('^SOX', c1.index), 'fwd20_nvda': fwd('NVDA', c1.index),
  'sox_ge3_hypers_all_down_n': int(len(c2)), 'dates2': [str(d.date()) for d in c2.index], 'fwd20_sox_2': fwd('^SOX', c2.index), 'fwd20_ndx_2': fwd('^NDX', c2.index),
  'sox_all_fwd20': fwd('^SOX', x.index[x.index <= '2026-11-01']),
}
mu = P['MU'].dropna()
out['semis']['mu_close'] = round(float(mu.loc[ASOF]), 2); out['semis']['mu_from_high'] = round(float(mu.loc[ASOF] / mu.loc[:ASOF].max() - 1) * 100, 2)
out['semis']['mu_high_date'] = str(mu.loc[:ASOF].idxmax().date())
for t in ['MU', 'SNDK', 'NVDA', '^SOX', 'MSFT', 'META']:
    s = P[t].dropna(); out['semis'][f'{t}_since_1111'] = round(float(s.loc[ASOF] / s.loc['2026-11-11'] - 1) * 100, 2)
    out['semis'][f'{t}_5d'] = round(float(s.loc[ASOF] / s.iloc[s.index.get_loc(ASOF) - 5] - 1) * 100, 2)
rs = (P['^SOX'] / P['NVDA']).dropna()
out['semis']['sox_vs_nvda_20d'] = round(float(rs.loc[ASOF] / rs.iloc[rs.index.get_loc(ASOF) - 20] - 1) * 100, 2)

# 3. Gold up with dollar up and real yields high
gd = pd.concat([g.rename('gold'), ret('DX-Y.NYB').rename('dxy'), P['^TNX'].diff().rename('tnx')], axis=1).dropna()
c3 = gd[(gd.gold >= 2) & (gd.dxy >= 0.2)].drop(ASOF, errors='ignore')
dx = P['DX-Y.NYB'].dropna(); prev_hi = dx.loc[:ASOF].iloc[:-1]; ge = prev_hi[prev_hi >= dx.loc[ASOF]]
r10 = F['DFII10'].dropna()
gg = pd.concat([P['GC=F'].pct_change(fill_method=None).rename('g') * 100, r10.diff().rename('r')], axis=1).dropna()
gc = P['GC=F'].dropna()
out['gold'] = {
  'gold_ret': round(float(g.loc[ASOF]), 2), 'gold_sigma': sigma('GC=F'), 'gold_close': round(float(gc.loc[ASOF]), 1),
  'gold_from_high': round(float(gc.loc[ASOF] / gc.loc[:ASOF].max() - 1) * 100, 2), 'gold_high_date': str(gc.loc[:ASOF].idxmax().date()),
  'gold_1m': round(float(gc.loc[ASOF] / gc.iloc[gc.index.get_loc(ASOF) - 21] - 1) * 100, 2),
  'dxy': round(float(dx.loc[ASOF]), 3), 'dxy_ret': round(float(ret('DX-Y.NYB').loc[ASOF]), 2),
  'dxy_last_higher_date': str(ge.index[-1].date()) if len(ge) else None,
  'gold_ge2_dxy_ge0.2_n': int(len(c3)), 'dates': [str(d.date()) for d in c3.index][-8:], 'gold_days_ge2': int((gd.gold >= 2).sum()),
  'fwd20_gold': fwd('GC=F', c3.index),
  'corr_gold_realyield_250d': round(float(gg.iloc[-250:].corr().iloc[0, 1]), 2), 'corr_gold_realyield_2015_2021': round(float(gg.loc['2015':'2021'].corr().iloc[0, 1]), 2),
  'dfii10_last': float(r10.iloc[-1]), 'dfii10_date': str(r10.index[-1].date()),
  'silver': round(float(ret('SI=F').loc[ASOF]), 2), 'gdx': round(float(ret('GDX').loc[ASOF]), 2),
  'gold_btc_ratio_chg_20d': None,
}
gb = (P['GC=F'] / P['BTC-USD']).dropna()
out['gold']['gold_btc_ratio_chg_20d'] = round(float(gb.loc[ASOF] / gb.iloc[gb.index.get_loc(ASOF) - 20] - 1) * 100, 2)

# 4. Jobless claims
ic = F['ICSA'].dropna()
lo = ic.iloc[:-1][ic.iloc[:-1] <= ic.iloc[-1]]
cc = F['CCSA'].dropna()
out['claims'] = {
  'icsa_last': float(ic.iloc[-1]), 'icsa_date': str(ic.index[-1].date()), 'icsa_prev': float(ic.iloc[-2]),
  'icsa_series_start': str(ic.index[0].date()),
  'last_lower_or_equal': str(lo.index[-1].date()) if len(lo) else None, 'n_lower_or_equal': int(len(lo)),
  'icsa_4wk': float(ic.iloc[-4:].mean()), 'ccsa_last': float(cc.iloc[-1]), 'ccsa_date': str(cc.index[-1].date()),
  'ccsa_52w_chg': float(cc.iloc[-1] - cc.iloc[-53]),
  'tnx_today_bp': round(float(P['^TNX'].diff().loc[ASOF] * 100), 1), 'tnx': float(P['^TNX'].loc[ASOF]),
  'irx_today_bp': round(float(P['^IRX'].diff().loc[ASOF] * 100), 1), 'fvx_today_bp': round(float(P['^FVX'].diff().loc[ASOF] * 100), 1),
  'tyx_today_bp': round(float(P['^TYX'].diff().loc[ASOF] * 100), 1),
  'unrate': float(F['UNRATE'].dropna().iloc[-1]), 'unrate_date': str(F['UNRATE'].dropna().index[-1].date()),
  'payems_3m_avg_k': round(float(F['PAYEMS'].dropna().diff().iloc[-3:].mean()), 1), 'payems_date': str(F['PAYEMS'].dropna().index[-1].date()),
}
# yield reaction on Thursdays when claims dropped >=10k (weekly, since 2000)
ch = ic.diff(); rows = []
for d, v in ch.loc['2000':].items():
    rd = d + pd.Timedelta(days=5)  # week ending Sat -> released Thu
    if rd in P['^TNX'].index and abs(v) >= 10000:
        i = P['^TNX'].index.get_loc(rd); rows.append((v, (P['^TNX'].iloc[i] - P['^TNX'].iloc[i - 1]) * 100))
rr = pd.DataFrame(rows, columns=['dclaims', 'dtnx'])
dn = rr[rr.dclaims <= -10000]
out['claims']['drop10k_n'] = int(len(dn)); out['claims']['drop10k_tnx_median_bp'] = round(float(dn.dtnx.median()), 1)
out['claims']['drop10k_tnx_up_share'] = round(float((dn.dtnx > 0).mean()) * 100, 1)
out['claims']['abs_tnx_median_bp_all_days_2000'] = round(float(P['^TNX'].diff().loc['2000':].abs().median() * 100), 1)

# snapshot
snap = {t: (round(float(P[t].loc[ASOF]), 3), round(float(ret(t).loc[ASOF]), 2)) for t in ['^GSPC', '^DJI', '^NDX', '^SOX', '^RUT', 'RSP', '^VIX', '^TNX', 'JPY=X', 'CL=F', 'BZ=F', 'GC=F', 'BTC-USD', 'DX-Y.NYB', 'IGV', 'XLK', 'XLE', 'XLF', 'XLV', 'KRE']}
out['snapshot'] = snap
out['brent_check'] = {'vol_1201': float(V['BZ=F'].loc['2026-12-01']), 'vol_1202': float(V['BZ=F'].loc['2026-12-02']), 'wti_vol_1201': float(V['CL=F'].loc['2026-12-01']), 'wti_vol_1202': float(V['CL=F'].loc['2026-12-02'])}
json.dump(out, open('/home/user/market-hp/insights/data/analysis/2026-12-04.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))

# 4b. Thanksgiving-week pattern in initial claims (week ending the Saturday after Thanksgiving)
rows = []
for y in range(1967, 2027):
    nov = pd.date_range(f'{y}-11-01', f'{y}-11-30'); th = [d for d in nov if d.weekday() == 3][3]
    we = th + pd.Timedelta(days=2)
    if we in ic.index:
        i = ic.index.get_loc(we)
        nxt = float(ic.iloc[i + 1] - ic.iloc[i]) if i + 1 < len(ic) else None
        rows.append({'year': y, 'week_end': str(we.date()), 'chg': float(ic.iloc[i] - ic.iloc[i - 1]), 'next_chg': nxt})
tg = pd.DataFrame(rows); past = tg[tg.year >= 2000].dropna()
out['claims']['thanksgiving'] = {
  'n_2000': int(len(past)), 'tg_week_drop_share': round(float((past.chg < 0).mean()) * 100, 1), 'tg_week_median_chg': float(past.chg.median()),
  'next_week_rise_share': round(float((past.next_chg > 0).mean()) * 100, 1), 'next_week_median_chg': float(past.next_chg.median()),
  'this_year': rows[-1], 'y2021': [r for r in rows if r['year'] == 2021][0], 'y2025': [r for r in rows if r['year'] == 2025][0],
}
json.dump(out, open('/home/user/market-hp/insights/data/analysis/2026-12-04.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out['claims']['thanksgiving'], ensure_ascii=False))
