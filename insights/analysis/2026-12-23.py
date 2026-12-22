"""2026-12-23号の分析(対象: 2026-12-22 米国取引日)。
データ: /tmp/market-data/daily.parquet (GitHub Actions取得)。"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
P = D.pivot(index='date', columns='ticker', values='close').sort_index()
V = D.pivot(index='date', columns='ticker', values='volume').sort_index()
ASOF = pd.Timestamp('2026-12-22')
P = P[P.index <= ASOF]
R = P.pct_change(fill_method=None) * 100
out = {}
def fwd(s, d, n):
    i = s.index.get_loc(d)
    if i + n >= len(s): return None
    return float((s.iloc[i + n] / s.iloc[i] - 1) * 100)
def stats(x):
    x = [v for v in x if v is not None and not np.isnan(v)]
    if not x: return {'n': 0}
    return {'n': len(x), 'median': round(float(np.median(x)), 2), 'mean': round(float(np.mean(x)), 2), 'up': int(sum(v > 0 for v in x))}

# 1. SOX急落・S&P小幅安の「半導体だけ売り」
sox, spx = P['^SOX'].dropna(), P['^GSPC'].dropna()
rs, rp = R['^SOX'], R['^GSPC']
df = pd.DataFrame({'sox': rs, 'spx': rp}).dropna()
df = df[df.index >= '2000-01-01']
today = df.loc[ASOF]
sig = rs.loc[:ASOF].iloc[-251:-1].std()
allbig = df[df.sox <= -4]
iso = allbig[allbig.spx > -1.0]
non = allbig[allbig.spx <= -1.0]
def ev(idx):
    rows = []
    for d in idx:
        rows.append({'date': d.strftime('%Y-%m-%d'), 'sox': round(df.loc[d, 'sox'], 2), 'spx': round(df.loc[d, 'spx'], 2),
                     'sox_f5': fwd(sox, d, 5), 'sox_f20': fwd(sox, d, 20), 'spx_f20': fwd(spx, d, 20)})
    return rows
iso_rows = [r for r in ev(iso.index) if r['date'] != '2026-12-22']
non_rows = ev(non.index)
out['chip_only'] = {
    'today': {'sox': round(today.sox, 2), 'spx': round(today.spx, 2), 'sox_sigma': round(today.sox / sig, 2),
              'ndx': round(R.loc[ASOF, '^NDX'], 2), 'rsp': round(R.loc[ASOF, 'RSP'], 2), 'spy': round(R.loc[ASOF, 'SPY'], 2),
              'smh': round(R.loc[ASOF, 'SMH'], 2), 'sox_from_1218': round((sox.loc[ASOF] / sox.loc['2026-12-18'] - 1) * 100, 2),
              'sox_ytd': round((sox.loc[ASOF] / sox[sox.index < '2026-01-01'].iloc[-1] - 1) * 100, 2)},
    'n_all_sox_le_-4': int(len(allbig)),
    'isolated': {'n': len(iso_rows), 'f5': stats([r['sox_f5'] for r in iso_rows]), 'f20': stats([r['sox_f20'] for r in iso_rows]),
                 'spx_f20': stats([r['spx_f20'] for r in iso_rows]), 'recent': iso_rows[-8:],
                 'since2010': stats([r['sox_f20'] for r in iso_rows if r['date'] >= '2010'])},
    'broad': {'n': len(non_rows), 'f5': stats([r['sox_f5'] for r in non_rows]), 'f20': stats([r['sox_f20'] for r in non_rows])},
}
# ハイパースケーラー対SOX
hs = ['MSFT', 'GOOGL', 'AMZN', 'META', 'ORCL']
hs_avg = R.loc[ASOF, hs].mean()
out['chip_only']['today']['hyperscaler_avg'] = round(hs_avg, 2)
out['chip_only']['today']['hs_each'] = {t: round(R.loc[ASOF, t], 2) for t in hs}
# 2日合計のハイパースケーラー対SOX(12/21+12/22)
r2 = (P.loc[ASOF] / P.loc['2026-12-18'] - 1) * 100
out['chip_only']['two_day'] = {'hs_avg': round(r2[hs].mean(), 2), 'sox': round(r2['^SOX'], 2)}
# 過去に「ハイパー+0.5%以上・SOX-4%以下」
h = R[hs].mean(axis=1)
m = (h >= 0.5) & (rs <= -4) & (R.index >= '2010-01-01') & (R.index < ASOF)
out['chip_only']['hs_up_sox_down4'] = [{'date': d.strftime('%Y-%m-%d'), 'hs': round(h[d], 2), 'sox': round(rs[d], 2),
                                        'sox_f20': fwd(sox, d, 20), 'hs_f20_avg': round(float(np.mean([fwd(P[t].dropna(), d, 20) or np.nan for t in hs])), 2) if fwd(sox, d, 20) is not None else None} for d in R.index[m]]

# 2. 個別のベータ対比(250日)
names = ['NVDA', 'AMD', 'MRVL', 'AVGO', 'MU', 'TSM', 'ASML', 'ARM', 'SNDK', 'WDC', 'STX', 'DELL', 'CRWV', 'ANT', 'NBIS']
win = R.loc[:ASOF].iloc[-251:-1]
rows = []
for t in names:
    if t not in R: continue
    x = win[['^SOX', t]].dropna()
    if len(x) < 60: continue
    b = np.cov(x[t], x['^SOX'])[0, 1] / x['^SOX'].var()
    exp = b * R.loc[ASOF, '^SOX']
    act = R.loc[ASOF, t]
    vol_ratio = V.loc[ASOF, t] / V[t].loc[:ASOF].iloc[-21:-1].mean() if t in V else np.nan
    rows.append({'ticker': t, 'ret': round(act, 2), 'beta': round(b, 2), 'expected': round(exp, 2), 'residual': round(act - exp, 2),
                 'vol_x': round(float(vol_ratio), 2) if not np.isnan(vol_ratio) else None, 'n_obs': len(x)})
out['beta_residual'] = sorted(rows, key=lambda r: r['residual'])

# 3. 東京の半導体: SOX-4%以下の翌営業日
jp = ['8035.T', '6857.T', '^N225', '285A.T', '4062.T']
res = {}
sox_days = df[(df.sox <= -4) & (df.index >= '2010-01-01') & (df.index < ASOF)].index
for t in jp:
    s = P[t].dropna()
    vals, vals5 = [], []
    for d in sox_days:
        nxt = s.index[s.index > d]
        prv = s.index[s.index <= d]
        if len(nxt) == 0 or len(prv) == 0: continue
        vals.append(float((s.loc[nxt[0]] / s.loc[prv[-1]] - 1) * 100))
        if len(nxt) >= 5: vals5.append(float((s.loc[nxt[4]] / s.loc[prv[-1]] - 1) * 100))
    res[t] = {'next_day': stats(vals), 'next_5d': stats(vals5), 'since': str(s.index[0].date())}
# 東京の翌日の反応とSOXの大きさの回帰(8035)
s = P['8035.T'].dropna(); pairs = []
for d in df[(df.index >= '2015-01-01') & (df.index < ASOF)].index:
    nxt = s.index[s.index > d]; prv = s.index[s.index <= d]
    if len(nxt) and len(prv) and (nxt[0] - d).days <= 4:
        pairs.append((df.loc[d, 'sox'], float((s.loc[nxt[0]] / s.loc[prv[-1]] - 1) * 100)))
a = np.array(pairs)
beta = np.polyfit(a[:, 0], a[:, 1], 1)
res['8035_on_sox_beta_since2015'] = {'slope': round(float(beta[0]), 2), 'intercept': round(float(beta[1]), 2), 'n': len(a),
                                     'corr': round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 2)}
res['nkd_f'] = {'last': float(P['NKD=F'].dropna().iloc[-1]), 'chg': round(float(R['NKD=F'].dropna().iloc[-1]), 2),
                'n225_last': float(P['^N225'].dropna().iloc[-1]), 'n225_date': str(P['^N225'].dropna().index[-1].date())}
res['tokyo_1222'] = {t: round(float(R[t].dropna().iloc[-1]), 2) for t in ['8035.T', '6857.T', '^N225'] if t in R}
res['tokyo_1222_date'] = {t: str(R[t].dropna().index[-1].date()) for t in ['8035.T', '6857.T', '^N225']}
out['tokyo_after_sox'] = res

# 4. ビットコイン+7%・ナスダック安
b = P['BTC-USD'].dropna(); rb = b.pct_change() * 100
nd = R['^NDX']
j = pd.DataFrame({'btc': rb, 'ndx': nd}).dropna()
j = j[j.index >= '2015-01-01']
sigb = rb.loc[:ASOF].iloc[-251:-1].std()
cond = j[(j.btc >= 7) & (j.ndx <= -1) & (j.index < ASOF)]
rows = [{'date': d.strftime('%Y-%m-%d'), 'btc': round(j.loc[d, 'btc'], 2), 'ndx': round(j.loc[d, 'ndx'], 2), 'btc_f20': fwd(b, d, 20)} for d in cond.index]
allbtc7 = [fwd(b, d, 20) for d in j[(j.btc >= 7) & (j.index < ASOF)].index]
corr60 = j[['btc', 'ndx']].iloc[-60:].corr().iloc[0, 1]
corr60_prev = j[['btc', 'ndx']].iloc[-120:-60].corr().iloc[0, 1]
ath = b.loc[:ASOF].max(); athd = b.loc[:ASOF].idxmax()
out['btc'] = {'today': round(rb.loc[ASOF], 2), 'sigma': round(rb.loc[ASOF] / sigb, 2), 'last': round(float(b.loc[ASOF]), 0),
              'ytd': round((b.loc[ASOF] / b[b.index < '2026-01-01'].iloc[-1] - 1) * 100, 2),
              'from_ath': round((b.loc[ASOF] / ath - 1) * 100, 2), 'ath': round(float(ath), 0), 'ath_date': str(athd.date()),
              'low_dec': round(float(b.loc['2026-12-01':ASOF].min()), 0), 'low_dec_date': str(b.loc['2026-12-01':ASOF].idxmin().date()),
              'ibit': round(R.loc[ASOF, 'IBIT'], 2), 'mstr': round(R.loc[ASOF, 'MSTR'], 2), 'eth': round(R.loc[ASOF, 'ETH-USD'], 2),
              'cases_btc7_ndx-1': rows, 'f20_cases': stats([r['btc_f20'] for r in rows]), 'f20_all_btc7': stats(allbtc7),
              'corr60_ndx': round(float(corr60), 2), 'corr60_prev': round(float(corr60_prev), 2)}

# 5. 原油: WTIとブレント、USO(限月の乗り換えの確認)
o = {}
for t in ['CL=F', 'BZ=F', 'USO', 'XLE', '^OVX', '^TNX', 'HO=F', 'RB=F']:
    s = P[t].dropna(); o[t] = {'last': round(float(s.iloc[-1]), 3), 'chg_1d': round(float(s.pct_change().iloc[-1] * 100), 2), 'date': str(s.index[-1].date()),
                               'chg_5d': round(float((s.iloc[-1] / s.iloc[-6] - 1) * 100), 2)}
spread = (P['BZ=F'] - P['CL=F']).dropna()
o['brent_wti_spread'] = {'last': round(float(spread.iloc[-1]), 2), 'prev': round(float(spread.iloc[-2]), 2),
                         'pct_since2015': round(float((spread[spread.index >= '2015'] < spread.iloc[-1]).mean() * 100), 1)}
out['oil'] = o
json.dump(out, open('insights/data/analysis/2026-12-23.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))

# 3b. 東京が同じ日付ですでに-2%以下だった場合(米国の急落の前に東京が先に下げたケース)
s = P['8035.T'].dropna(); pre, nopre = [], []
for d in sox_days:
    if d not in s.index: continue
    i = s.index.get_loc(d)
    if i + 1 >= len(s) or i < 1: continue
    same = (s.iloc[i] / s.iloc[i - 1] - 1) * 100
    nxt = (s.iloc[i + 1] / s.iloc[i] - 1) * 100
    (pre if same <= -2 else nopre).append({'date': d.strftime('%Y-%m-%d'), 'same_day': round(float(same), 2), 'next': round(float(nxt), 2)})
out['tokyo_after_sox']['8035_pre_fell2'] = {'stats': stats([x['next'] for x in pre]), 'cases': pre[-8:]}
out['tokyo_after_sox']['8035_not_pre'] = stats([x['next'] for x in nopre])

# 5b. WTI 5日+10%以上
w = P['CL=F'].dropna(); w5 = (w / w.shift(5) - 1) * 100
ev_ = []
last = None
for d in w5.index[(w5 >= 10) & (w5.index >= '2000-01-01') & (w5.index < ASOF)]:
    if last is not None and (d - last).days < 30: continue
    last = d
    tn = P['^TNX'].dropna()
    ev_.append({'date': d.strftime('%Y-%m-%d'), 'wti5': round(float(w5[d]), 1), 'spx_f20': fwd(spx, d, 20), 'wti_f20': fwd(w, d, 20),
                'tnx_f20_bp': round(float((tn.iloc[tn.index.get_loc(d) + 20] - tn.loc[d]) * 100), 1) if d in tn.index and tn.index.get_loc(d) + 20 < len(tn) else None})
out['oil']['wti5_ge10'] = {'n': len(ev_), 'spx_f20': stats([e['spx_f20'] for e in ev_]), 'wti_f20': stats([e['wti_f20'] for e in ev_]),
                           'tnx_f20_bp': stats([e['tnx_f20_bp'] for e in ev_]), 'recent': ev_[-6:]}
F = pd.read_parquet('/tmp/market-data/fred.parquet')
out['oil']['fred_cols'] = list(F.columns)[:5]
json.dump(out, open('insights/data/analysis/2026-12-23.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: out['tokyo_after_sox'][k] for k in ['8035_pre_fell2', '8035_not_pre']}, ensure_ascii=False, indent=1))
print(json.dumps(out['oil']['wti5_ge10'], ensure_ascii=False, indent=1)); print(out['oil']['fred_cols'])
