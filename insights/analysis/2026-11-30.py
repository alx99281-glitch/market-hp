"""Weekend edition 2026-11-30 (SGT). Data through 2026-11-27 NY close (BTC through 11/28)."""
import json
import numpy as np, pandas as pd

d = pd.read_parquet('/tmp/market-data/daily.parquet'); d['date'] = pd.to_datetime(d.date)
p = d.pivot(index='date', columns='ticker', values='close')
ASOF = pd.Timestamp('2026-11-27')
out = {}

def monthly(t):
    s = p[t].dropna(); s = s[s.index <= ASOF] if t != 'BTC-USD' else s
    m = s.resample('ME').last()
    return s, m

def st(x):
    x = pd.Series(x).dropna()
    return {'n': int(len(x)), 'median': round(float(x.median()), 2) if len(x) else None,
            'mean': round(float(x.mean()), 2) if len(x) else None,
            'up': int((x > 0).sum()), 'min': round(float(x.min()), 2) if len(x) else None,
            'max': round(float(x.max()), 2) if len(x) else None}

# ---- A. December seasonality after weak autumn ----
s, m = monthly('^GSPC'); r = m.pct_change() * 100
r = r[r.index.year >= 2000].dropna()
dec = r[r.index.month == 12]
rows = []
for dt, v in dec.items():
    y = dt.year
    try:
        sep, oct_, nov = r.loc[f'{y}-09'].iloc[0], r.loc[f'{y}-10'].iloc[0], r.loc[f'{y}-11'].iloc[0]
    except Exception:
        continue
    rows.append({'year': y, 'sep': round(sep, 2), 'oct': round(oct_, 2), 'nov': round(nov, 2), 'dec': round(v, 2)})
df = pd.DataFrame(rows)
A = {'cur_2026': {'sep': round(r.loc['2026-09'].iloc[0], 2), 'oct': round(r.loc['2026-10'].iloc[0], 2),
                  'nov_to_1127': round(r.loc['2026-11'].iloc[0], 2)},
     'dec_all': st(df.dec), 'dec_after_nov_down': st(df[df.nov < 0].dec),
     'dec_after_nov_le_m3': st(df[df.nov <= -3].dec),
     'dec_after_3_down': st(df[(df.sep < 0) & (df.oct < 0) & (df.nov < 0)].dec),
     'years_3_down': df[(df.sep < 0) & (df.oct < 0) & (df.nov < 0)].to_dict('records'),
     'years_nov_le_m3': df[df.nov <= -3].to_dict('records')}
# Jan following
jan = r[r.index.month == 1]
A['jan_after_3_down'] = {int(y): round(float(jan[jan.index.year == y + 1].iloc[0]), 2)
                         for y in A['years_3_down'] and [x['year'] for x in A['years_3_down']] if (jan.index.year == y + 1).any()}
# 2018-style December check (Phil Rosen post)
d18 = float(df[df.year == 2018].dec.iloc[0])
end25 = float(m.loc['2025-12-31'])
cur = float(s.iloc[-1])
A['ytd_now'] = round((cur / end25 - 1) * 100, 2)
A['dec2018'] = round(d18, 2)
A['ytd_if_dec2018_from_1127'] = round((cur * (1 + d18 / 100) / end25 - 1) * 100, 2)
A['worst_dec'] = df.sort_values('dec').head(3)[['year', 'dec']].to_dict('records')
# Nikkei December after Nov down
sn, mn = monthly('^N225'); rn = (mn.pct_change() * 100).dropna(); rn = rn[rn.index.year >= 2000]
nd = []
for y in range(2000, 2026):
    try:
        nov, decv = rn.loc[f'{y}-11'].iloc[0], rn.loc[f'{y}-12'].iloc[0]
        nd.append({'year': y, 'nov': nov, 'dec': decv})
    except Exception:
        pass
nd = pd.DataFrame(nd)
A['n225_dec_all'] = st(nd.dec); A['n225_dec_after_nov_down'] = st(nd[nd.nov < 0].dec)
A['n225_nov_to_1127'] = round(float(rn.loc['2026-11'].iloc[0]), 2)
# Dec return by days (first half vs second half) after Nov down
s2 = s[s.index.year >= 2000]
fh, sh = [], []
for y in df[df.nov < 0].year:
    x = s2[(s2.index.year == y) & (s2.index.month == 12)]
    prev = s2[s2.index < pd.Timestamp(f'{y}-12-01')].iloc[-1]
    mid = x[x.index.day <= 15].iloc[-1]
    fh.append((mid / prev - 1) * 100); sh.append((x.iloc[-1] / mid - 1) * 100)
A['after_nov_down_dec_1_15'] = st(fh); A['after_nov_down_dec_16_31'] = st(sh)
out['seasonality'] = A

# ---- B. Oil after a large monthly fall ----
B = {}
for t in ['CL=F', 'BZ=F']:
    so, mo = monthly(t); ro = (mo.pct_change() * 100).dropna(); ro = ro[ro.index.year >= 2000]
    ev = ro[ro <= -15]
    ev = ev[ev.index < pd.Timestamp('2026-11-01')]
    nxt1, nxt3, spx1, nk1 = [], [], [], []
    det = []
    for dt, v in ev.items():
        i = mo.index.get_loc(dt)
        if i + 3 >= len(mo): continue
        n1 = (mo.iloc[i + 1] / mo.iloc[i] - 1) * 100
        n3 = (mo.iloc[i + 3] / mo.iloc[i] - 1) * 100
        sp = (m.loc[mo.index[i + 1]] / m.loc[dt] - 1) * 100 if mo.index[i + 1] in m.index else np.nan
        nk = (mn.loc[mo.index[i + 1]] / mn.loc[dt] - 1) * 100 if mo.index[i + 1] in mn.index else np.nan
        nxt1.append(n1); nxt3.append(n3); spx1.append(sp); nk1.append(nk)
        det.append({'month': dt.strftime('%Y-%m'), 'fall': round(v, 1), 'next1': round(n1, 1), 'next3': round(n3, 1),
                    'spx_next1': round(sp, 1), 'n225_next1': round(nk, 1)})
    B[t] = {'nov2026_to_1127': round(float(ro.iloc[-1]), 2), 'events': det, 'next1': st(nxt1), 'next3': st(nxt3),
            'spx_next1': st(spx1), 'n225_next1': st(nk1), 'start': str(so.index[0].date())}
# rank of current fall
so, mo = monthly('CL=F'); ro = (mo.pct_change() * 100).dropna(); ro = ro[ro.index.year >= 2000]
B['CL_rank_of_nov2026'] = int((ro <= ro.iloc[-1]).sum())
B['CL_months'] = int(len(ro))
# Japan: USDJPY & Nikkei correlation with oil in last 60d
rets = p[['BZ=F', '^N225', 'JPY=X', 'XLE', '^GSPC']].pct_change(fill_method=None)
rr = rets[rets.index <= ASOF].dropna().tail(60)
B['corr60_brent'] = rr.corr()['BZ=F'].round(2).to_dict()
out['oil'] = B

# ---- C. Bitcoin / MSCI deletion of Strategy ----
sb = p['BTC-USD'].dropna()
mb = sb.resample('ME').last(); rb = (mb.pct_change() * 100).dropna()
C = {'btc_last': [str(sb.index[-1].date()), round(float(sb.iloc[-1]), 0)],
     'btc_nov_to_last': round(float(rb.iloc[-1]), 2),
     'btc_start': str(sb.index[0].date()),
     'btc_peak': [str(sb.idxmax().date()), round(float(sb.max()), 0)],
     'btc_from_peak': round(float(sb.iloc[-1] / sb.max() - 1) * 100, 1)}
ev = rb[(rb <= -20) & (rb.index < pd.Timestamp('2026-11-01'))]
det = []
for dt, v in ev.items():
    i = mb.index.get_loc(dt)
    if i + 1 >= len(mb) - 1: continue
    det.append({'month': dt.strftime('%Y-%m'), 'fall': round(v, 1),
                'next1': round((mb.iloc[i + 1] / mb.iloc[i] - 1) * 100, 1),
                'next3': round((mb.iloc[i + 3] / mb.iloc[i] - 1) * 100, 1) if i + 3 < len(mb) - 1 else None})
C['btc_months_le_m20'] = det
C['btc_next1'] = st([x['next1'] for x in det]); C['btc_next3'] = st([x['next3'] for x in det if x['next3'] is not None])
ib = p['IBIT'].dropna(); vol = d[d.ticker == 'IBIT'].set_index('date').volume
C['ibit_vol_20d_vs_250d'] = round(float(vol.tail(20).mean() / vol.tail(250).mean()), 2)
rt = p[['BTC-USD', '^NDX', 'IBIT', 'SMH']].pct_change(fill_method=None)
rt = rt[rt.index <= ASOF].dropna()
C['corr60_btc_ndx'] = round(float(rt['BTC-USD'].tail(60).corr(rt['^NDX'].tail(60))), 2)
C['corr60_ibit_smh'] = round(float(rt['IBIT'].tail(60).corr(rt['SMH'].tail(60))), 2)
# BTC weekday return Fri close -> Sat (weekend) available
C['btc_tail'] = {str(k.date()): round(float(v), 0) for k, v in sb.tail(5).items()}
out['btc'] = C

json.dump(out, open('insights/data/analysis/2026-11-30.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
