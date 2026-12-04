"""分析の視点 2026-12-05: 12/4(金)米国引けまでのデータで検証"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
P = D.pivot(index='date', columns='ticker', values='close').sort_index()
F = pd.read_parquet('/tmp/market-data/fred.parquet').pivot(index='date', columns='series', values='value').sort_index()
ASOF = pd.Timestamp('2026-12-04')
out = {}
def ret(t): return P[t].dropna().pct_change() * 100
def fwd(t, dates, n=20):
    s = P[t].dropna(); r = []
    for d in dates:
        i = s.index.searchsorted(d)
        if i < len(s) and s.index[i] == d and i + n < len(s): r.append((s.iloc[i + n] / s.iloc[i] - 1) * 100)
    r = np.array(r); return {'n': int(len(r)), 'up': int((r > 0).sum()), 'median': round(float(np.median(r)), 2) if len(r) else None}
def sigma(t):
    r = ret(t); return round(float(r.loc[ASOF] / r.loc[:ASOF].iloc[-251:-1].std()), 2)
R1 = lambda t: round(float(ret(t).loc[ASOF]), 2)

# 1. OpenAI-linked vs Anthropic-linked
openai = ['ORCL', 'CRWV', 'NBIS', 'AMD', 'NVDA', 'AVGO', 'ARM', 'MSFT', 'DELL']
anth = ['ANT', 'GOOGL', 'AMZN']
mem = ['MU', 'SNDK', 'WDC', 'STX']
o = {t: R1(t) for t in openai + anth + mem + ['^SOX', '^NDX', '^GSPC', 'META', 'AAPL', 'NET', 'PANW', 'CIBR']}
o['openai_avg'] = round(float(np.mean([o[t] for t in openai])), 2)
o['anth_avg'] = round(float(np.mean([o[t] for t in anth])), 2)
o['9984T_1204_tokyo'] = round(float(ret('9984.T').loc['2026-12-04']), 2)
a = P['ANT'].dropna(); o['ant_first'] = str(a.index[0].date()); o['ant_close'] = round(float(a.iloc[-1]), 2)
o['ant_week'] = round(float((a.iloc[-1] / a.loc[:'2026-11-27'].iloc[-1] - 1) * 100), 2)
o['ant_since_first'] = round(float((a.iloc[-1] / a.iloc[0] - 1) * 100), 2)
# days since ANT listing: correlation ANT vs ORCL/NVDA
j = pd.concat([ret('ANT').rename('ant'), ret('ORCL').rename('orcl'), ret('NVDA').rename('nvda'), ret('GOOGL').rename('googl')], axis=1).dropna()
o['ant_days'] = int(len(j)); o['corr_ant_orcl'] = round(float(j.ant.corr(j.orcl)), 2); o['corr_ant_nvda'] = round(float(j.ant.corr(j.nvda)), 2)
# historical: ORCL <= -9% days since 2000, fwd 20d ORCL
orc = ret('ORCL').loc[:ASOF]; big = orc[orc <= -9].drop(ASOF, errors='ignore')
o['orcl_le_-9_n'] = int(len(big)); o['orcl_le_-9_recent'] = [str(d.date()) for d in big.index[-5:]]
o['orcl_fwd20'] = fwd('ORCL', big.index)
# NVDA <= -7% & GOOGL >= -2.5%: dispersion inside megacap
n = pd.concat([ret('NVDA').rename('n'), ret('GOOGL').rename('g'), ret('AMZN').rename('a')], axis=1).dropna().loc[:ASOF]
cond = n[(n.n <= -7) & (n.g > -2.5) & (n.a > -2.5)].drop(ASOF, errors='ignore')
o['nvda_le-7_googl_amzn_gt-2.5'] = [str(d.date()) for d in cond.index]
o['nvda_fwd20_after'] = fwd('NVDA', cond.index)
o['orcl_from_peak'] = round(float((P['ORCL'].iloc[-1] / P['ORCL'].loc['2025-01-01':].max() - 1) * 100), 2)
o['orcl_peak_date'] = str(P['ORCL'].loc['2025-01-01':].idxmax().date())
out['openai'] = o

# 2. Cap vs equal weight
s = pd.concat([ret('^GSPC').rename('spx'), ret('RSP').rename('rsp'), ret('^VIX').rename('vix')], axis=1).dropna().loc[:ASOF]
s['gap'] = s.rsp - s.spx
c = {'spx': round(float(s.spx.iloc[-1]), 2), 'rsp': round(float(s.rsp.iloc[-1]), 2), 'gap': round(float(s.gap.iloc[-1]), 2),
     'first_date': str(s.index[0].date())}
ev = s[(s.spx <= -1.2) & (s.gap >= 1.2)].drop(ASOF, errors='ignore')
c['events_n'] = int(len(ev)); c['events'] = [str(d.date()) for d in ev.index]
c['fwd20_spx'] = fwd('^GSPC', ev.index); c['fwd20_rsp'] = fwd('RSP', ev.index)
gp = s.gap.drop(ASOF); c['gap_rank_pct'] = round(float((gp < s.gap.iloc[-1]).mean() * 100), 2)
c['gap_ge_now_n'] = int((gp >= s.gap.iloc[-1]).sum()); c['gap_ge_now'] = [str(d.date()) for d in gp[gp >= s.gap.iloc[-1]].index]
c['sectors'] = {t: R1(t) for t in ['XLK', 'XLV', 'XLP', 'XLU', 'XLF', 'XLE', 'XLI', 'XLY', 'XLC', 'XLB', 'XLRE', 'IWM', 'KRE', 'ITB']}
c['vix'] = round(float(P['^VIX'].iloc[-1]), 2); c['vix_chg'] = R1('^VIX'); c['vix9d_chg'] = R1('^VIX9D')
c['vix_term'] = round(float(P['^VIX'].iloc[-1] / P['^VIX3M'].iloc[-1]), 3)
c['hyg'] = R1('HYG'); c['spx_week'] = round(float((P['^GSPC'].iloc[-1] / P['^GSPC'].loc[:'2026-11-27'].iloc[-1] - 1) * 100), 2)
c['rsp_week'] = round(float((P['RSP'].iloc[-1] / P['RSP'].loc[:'2026-11-27'].iloc[-1] - 1) * 100), 2)
out['capweight'] = c

# 3. Jobs -6K vs rates
r = {'tnx': round(float(P['^TNX'].iloc[-1]), 3), 'tnx_bp': round(float((P['^TNX'].iloc[-1] - P['^TNX'].iloc[-2]) * 100), 1),
     'fvx_bp': round(float((P['^FVX'].iloc[-1] - P['^FVX'].iloc[-2]) * 100), 1),
     'irx_bp': round(float((P['^IRX'].iloc[-1] - P['^IRX'].iloc[-2]) * 100), 1), 'irx': round(float(P['^IRX'].iloc[-1]), 3),
     'tyx_bp': round(float((P['^TYX'].iloc[-1] - P['^TYX'].iloc[-2]) * 100), 1)}
be = F['T10YIE'].dropna(); r['t10yie'] = float(be.iloc[-1]); r['t10yie_date'] = str(be.index[-1].date())
r['t10yie_1m_bp'] = round(float((be.iloc[-1] - be.loc[:ASOF - pd.Timedelta(days=30)].iloc[-1]) * 100), 1)
r['t10y3m'] = float(F['T10Y3M'].dropna().iloc[-1]); r['t10y2y'] = float(F['T10Y2Y'].dropna().iloc[-1])
pay = F['PAYEMS'].dropna(); dp = pay.diff()
r['payems_last'] = str(pay.index[-1].date()); r['payems_chg_last'] = float(dp.iloc[-1])
r['payems_3m_avg'] = round(float(dp.iloc[-3:].mean()), 1)
ur = F['UNRATE'].dropna(); r['unrate'] = float(ur.iloc[-1])
# months with negative payroll change while 3m T-bill rose >=25bp over prior 3 months (tightening)
ir = P['^IRX'].dropna().resample('MS').last()
dd = pd.concat([dp.rename('dp'), ir.diff(3).rename('irx3m')], axis=1).dropna()
neg = dd[(dd.dp < 0) & (dd.irx3m >= 0.25)]
r['neg_payroll_with_bill_up25_3m'] = [str(d.date())[:7] for d in neg.index]
# first friday-ish: 2y via FRED DGS2 unavailable for 12/4; use FVX
r['gold'] = R1('GC=F'); r['dxy'] = R1('DX-Y.NYB'); r['usdjpy'] = R1('JPY=X'); r['usdjpy_lvl'] = round(float(P['JPY=X'].iloc[-1]), 3)
out['jobs'] = r

# 4. Bitcoin follow-up
b = ret('BTC-USD'); lvl = P['BTC-USD'].dropna()
bt = {'close': round(float(lvl.iloc[-1]), 1), 'r1': round(float(b.iloc[-1]), 2), 'sigma': sigma('BTC-USD'),
      'r2': round(float((lvl.iloc[-1] / lvl.loc[:'2026-12-02'].iloc[-1] - 1) * 100), 2),
      'from_peak': round(float((lvl.iloc[-1] / lvl.max() - 1) * 100), 2), 'peak_date': str(lvl.idxmax().date())}
two = (lvl / lvl.shift(2) - 1) * 100
ev2 = two[two <= -16].loc[:ASOF].drop(ASOF, errors='ignore')
# de-cluster: keep first within 5 days
keep = []; last = None
for d in ev2.index:
    if last is None or (d - last).days > 5: keep.append(d)
    last = d
bt['two_day_le_-16_n'] = len(keep); bt['two_day_recent'] = [str(d.date()) for d in keep[-5:]]
bt['fwd20_after_two_day'] = fwd('BTC-USD', keep)
sp = pd.concat([b.rename('btc'), ret('^NDX').rename('ndx'), ret('^VIX').rename('vix'), ret('GC=F').rename('gold')], axis=1).dropna()
bt['today'] = {k: round(float(sp.loc[ASOF, k]), 2) for k in sp.columns}
bt['corr30_btc_ndx'] = round(float(sp.btc.rolling(30).corr(sp.ndx).loc[ASOF]), 2)
bt['ibit'] = R1('IBIT'); bt['mstr'] = R1('MSTR'); bt['eth'] = R1('ETH-USD'); bt['sol'] = R1('SOL-USD')
hy = F['BAMLH0A0HYM2'].dropna(); bt['hy_oas'] = float(hy.iloc[-1]); bt['hy_oas_date'] = str(hy.index[-1].date())
bt['hy_oas_5d_bp'] = round(float((hy.iloc[-1] - hy.iloc[-6]) * 100), 1)
bt['hyg'] = R1('HYG')
out['btc'] = bt

json.dump(out, open('insights/data/analysis/2026-12-05.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
