"""分析の視点 2026-12-31 号の検証(米国 2026-12-30 引けまで)"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
P = D.pivot(index='date', columns='ticker', values='close').sort_index()
P.index = pd.to_datetime(P.index)
ASOF = pd.Timestamp('2026-12-30')
P = P[P.index <= ASOF]
out = {}
def r(x, n=2): return None if x is None or pd.isna(x) else round(float(x), n)
def stats(v):
    v = pd.Series(v, dtype=float).dropna()
    return dict(n=int(len(v)), up=int((v > 0).sum()), med=r(v.median()), mean=r(v.mean()))
def ch(t, d0, d1=ASOF):
    s = P[t].dropna(); return r((s.loc[:d1].iloc[-1] / s.loc[:d0].iloc[-1] - 1) * 100)
R = pd.DataFrame({t: P[t].dropna().pct_change() * 100 for t in P.columns})  # 銘柄ごとの取引日で計算

# ---- 1. タカ派の議事要旨: 金利は下がり、小型株・地銀が下げた ----
c1 = {'day': {t: r(R[t].iloc[-1]) for t in ['^GSPC', '^RUT', 'IWM', 'SPY', 'KRE', 'XLF', 'XLU', 'XHB', '^VIX']},
      'yld_bp': {t: r((P[t].dropna().iloc[-1] - P[t].dropna().iloc[-2]) * 100, 1) for t in ['^IRX', '^FVX', '^TNX']},
      'irx_level': r(P['^IRX'].iloc[-1], 3)}
# 利上げ局面の初回からの IWM/SPY 相対(2004,2015,2022,2026)
firsts = {'2004': '2004-06-30', '2015': '2015-12-16', '2022': '2022-03-16', '2026': '2026-09-16'}
rel = (P['IWM'] / P['SPY']).dropna()
cyc = {}
for k, d in firsts.items():
    d = pd.Timestamp(d); i = rel.index.searchsorted(d)
    base = rel.iloc[i - 1]
    row = {}
    for n in [21, 63, 74, 126, 252]:
        j = i - 1 + n
        if j < len(rel): row[str(n)] = r((rel.iloc[j] / base - 1) * 100)
    cyc[k] = row
cyc['2026_now_days'] = int(len(rel) - rel.index.searchsorted(pd.Timestamp(firsts['2026'])))
cyc['2026_now'] = r((rel.iloc[-1] / rel.iloc[rel.index.searchsorted(pd.Timestamp(firsts['2026'])) - 1] - 1) * 100)
c1['iwm_spy_after_first_hike'] = cyc
# 「S&P -0.8%以下・5年金利 -2bp以下」の日: IWM-SPY 差の分布、翌5日
fv = P['^FVX'].dropna().diff() * 100
m = ((R['^GSPC'] <= -0.8) & (fv.reindex(R.index) <= -2) & R['IWM'].notna() & R['SPY'].notna())
gap = (R['IWM'] - R['SPY'])[m]
c1['riskoff_yield_down_days'] = {'n': int(m.sum()), 'gap_med': r(gap.median()), 'gap_le_-0.7': int((gap <= -0.7).sum()),
                                 'gap_today': r(R['IWM'].iloc[-1] - R['SPY'].iloc[-1])}
# 2026年に限る
m26 = m & (m.index >= '2026-01-01')
c1['riskoff_yield_down_2026'] = {'n': int(m26.sum()), 'gap_med': r((R['IWM'] - R['SPY'])[m26].median())}
# 翌5日の IWM-SPY(ギャップ -0.7pt 以下の日)
idx = gap[gap <= -0.7].index
f5 = []
for d in idx:
    i = rel.index.get_loc(d)
    if i + 5 < len(rel): f5.append((rel.iloc[i + 5] / rel.iloc[i] - 1) * 100)
c1['after_gap_rel5'] = stats(f5)
c1['ytd'] = {t: ch(t, '2025-12-31') for t in ['IWM', 'SPY', 'KRE', '^RUT', '^GSPC']}
out['minutes_smallcaps'] = c1

# ---- 2. 200日線割れで年末へ ----
s = P['^GSPC'].dropna()
ma200 = s.rolling(200).mean(); ma50 = s.rolling(50).mean()
c2 = {'close': r(s.iloc[-1]), 'ma200': r(ma200.iloc[-1]), 'ma50': r(ma50.iloc[-1]),
      'pct_vs_200': r((s.iloc[-1] / ma200.iloc[-1] - 1) * 100), 'ytd': ch('^GSPC', '2025-12-31'),
      'days_below_200_last20': int((s.iloc[-20:] < ma200.iloc[-20:]).sum())}
# 年末から2営業日前(12/30相当)の200日線との位置 → 1月・翌年
rows = []
for y in range(2001, 2026):
    yr = s[s.index.year == y]
    d = yr.index[-2]  # 年内最後から2番目の営業日
    nxt = s[s.index.year == y + 1]
    if len(nxt) < 20: continue
    jan = nxt[nxt.index.month == 1]
    rows.append(dict(y=y, below=bool(s.loc[d] < ma200.loc[d]), jan=(jan.iloc[-1] / yr.iloc[-1] - 1) * 100,
                     year=(nxt.iloc[-1] / yr.iloc[-1] - 1) * 100))
df = pd.DataFrame(rows)
c2['below_years'] = df[df.below].y.tolist()
c2['below_jan'] = stats(df[df.below].jan); c2['below_year'] = stats(df[df.below].year)
c2['above_jan'] = stats(df[~df.below].jan); c2['above_year'] = stats(df[~df.below].year)
c2['below_detail'] = [[int(a), r(b), r(c)] for a, b, c in df[df.below][['y', 'jan', 'year']].values]
# サンタラリー: 12/23終値から
c2['santa_4days'] = ch('^GSPC', '2026-12-23')
out['ma200_yearend'] = c2

# ---- 3. サイバー株: 下げ相場で2日続けて上昇 ----
cb = R['CIBR']; sp = R['SPY']
c3 = {'day': {t: r(R[t].iloc[-1]) for t in ['CIBR', 'PANW', 'CRWD', 'NET', 'SPY', 'QQQ', 'SOXX']},
      'two_day': {t: ch(t, '2026-12-28') for t in ['CIBR', 'PANW', 'CRWD', 'NET', 'SPY', 'SOXX']},
      'm1': {t: ch(t, P[t].dropna().index[-22]) for t in ['CIBR', 'SOXX', 'QQQ']}, 'ytd': {t: ch(t, '2025-12-31') for t in ['CIBR', 'PANW', 'CRWD', 'SPY']}}
ev = (cb >= 2.5) & (sp <= -0.8)
c3['cibr_up2.5_spy_down0.8'] = {'n': int(ev.sum()), 'dates': [str(d.date()) for d in ev[ev].index][-8:]}
# 2日続けて CIBR>0 & SPY<0 で CIBR 2日計 +4%以上
c2d = ((P['CIBR'].dropna() / P['CIBR'].dropna().shift(2) - 1) * 100).reindex(R.index); s2d = ((P['SPY'].dropna() / P['SPY'].dropna().shift(2) - 1) * 100).reindex(R.index)
cbs = cb.dropna(); prevpos = (cbs.shift(1) > 0).reindex(R.index).fillna(False)
ev2 = (c2d >= 4) & (s2d <= -1) & (cb > 0) & prevpos
c3['two_day_event'] = {'n': int(ev2.sum()), 'dates': [str(d.date()) for d in ev2[ev2].index]}
cib = P['CIBR'].dropna()
f = []
for d in ev[ev].index[:-1]:
    i = cib.index.get_loc(d)
    if i + 20 < len(cib): f.append((cib.iloc[i + 20] / cib.iloc[i] - 1) * 100)
c3['after_cibr_up_spy_down_20d'] = stats(f)
# 相関(60日) CIBR vs SOXX
cs = R[['CIBR', 'SOXX']].dropna(); c3['corr60_cibr_soxx'] = r(cs.iloc[-60:].corr().iloc[0, 1])
c3['corr60_cibr_soxx_2025'] = r(R['CIBR']['2025'].corr(R['SOXX']['2025']))
out['cyber'] = c3

# ---- 4. マイクロン8日続落とキオクシアの切り離し ----
mu = P['MU'].dropna(); mr = mu.pct_change() * 100
down = (mr < 0).astype(int); streak = down.groupby((down == 0).cumsum()).cumsum()
cur = int(streak.iloc[-1])
ev = [i for i in range(len(mu) - 1) if streak.iloc[i] == cur]
def fw(i, n): return (mu.iloc[i + n] / mu.iloc[i] - 1) * 100 if i + n < len(mu) else np.nan
c4 = {'streak': cur, 'close': r(mu.iloc[-1]), 'chg': r(mr.iloc[-1]), 'total': r((mu.iloc[-1] / mu.iloc[-1 - cur] - 1) * 100),
      'events': len(ev), 'event_dates': [str(mu.index[i].date()) for i in ev], 'fwd5': stats([fw(i, 5) for i in ev]),
      'fwd20': stats([fw(i, 20) for i in ev])}
k = P['285A.T'].dropna()
c4['kioxia'] = {'1230': r((k.iloc[-1] / k.iloc[-2] - 1) * 100), 'close': r(k.iloc[-1]), 'since_1217': ch('285A.T', '2026-12-17')}
c4['since_1217'] = {t: ch(t, '2026-12-17') for t in ['MU', 'SNDK', 'WDC', 'STX', '000660.KS', '285A.T', '6857.T', '8035.T']}
# キオクシア当日 vs マイクロン前日 の相関: 直近40日 vs 2025年以降全体
kr = k.pct_change() * 100
pairs = []
for d in kr.index[1:]:
    prev = mr[mr.index < d]
    if len(prev): pairs.append((d, prev.iloc[-1], kr.loc[d]))
pp = pd.DataFrame(pairs, columns=['d', 'mu', 'k']).set_index('d').dropna()
c4['corr_k_vs_mu_prev_all'] = r(pp.mu.corr(pp.k)); c4['corr_k_vs_mu_prev_40d'] = r(pp.mu.iloc[-40:].corr(pp.k.iloc[-40:]))
c4['corr_k_vs_mu_prev_10d'] = r(pp.mu.iloc[-10:].corr(pp.k.iloc[-10:]))
# 直近10営業日の組み合わせ
c4['last10'] = [[str(d.date()), r(a), r(b)] for d, a, b in pp.iloc[-10:].itertuples()]
out['micron_kioxia'] = c4

# ---- 5. VIX と MOVE の逆転: 株のボラが上がり債券のボラは下がった ----
v = P['^VIX'].dropna(); mv = P['^MOVE'].dropna()
c5 = {'vix': r(v.iloc[-1]), 'vix_chg': r(R['^VIX'].iloc[-1]), 'move': r(mv.iloc[-1]), 'move_chg': r(R['^MOVE'].iloc[-1]),
      'vvix': r(P['^VVIX'].iloc[-1]), 'vvix_chg': r(R['^VVIX'].iloc[-1]), 'vix3m': r(P['^VIX3M'].iloc[-1])}
e = (R['^VIX'] >= 8) & (R['^MOVE'] < 0) & (v.reindex(R.index) < 18)
idx = [d for d in e[e].index if d < ASOF]
sp_ = P['^GSPC'].dropna()
def fs(d, n):
    i = sp_.index.get_loc(d); return (sp_.iloc[i + n] / sp_.iloc[i] - 1) * 100 if i + n < len(sp_) else np.nan
c5['events'] = len(idx); c5['fwd5'] = stats([fs(d, 5) for d in idx]); c5['fwd20'] = stats([fs(d, 20) for d in idx])
allf20 = [ (sp_.iloc[i+20]/sp_.iloc[i]-1)*100 for i in range(len(sp_)-20) if sp_.index[i] >= v.index[0]]
c5['all_fwd20'] = stats(allf20)
c5['dec_late'] = [str(d.date()) for d in idx if d.month == 12 and d.day >= 20]
out['vix_move'] = c5

json.dump(out, open('/home/user/market-hp/insights/data/analysis/2026-12-31.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=0)[:9000])

# ---- 6. 東京の年末年始休場中のドル円 ----
jy = P['JPY=X'].dropna(); hi = D.pivot(index='date', columns='ticker', values='high')['JPY=X']; lo = D.pivot(index='date', columns='ticker', values='low')['JPY=X']
hi.index = pd.to_datetime(hi.index); lo.index = pd.to_datetime(lo.index)
rows = []
for y in range(2003, 2026):
    a = jy[(jy.index >= f'{y}-12-29') & (jy.index <= f'{y}-12-31')]
    b = jy[(jy.index >= f'{y+1}-01-04') & (jy.index <= f'{y+1}-01-08')]
    if not len(a) or not len(b): continue
    d0, d1 = a.index[-1], b.index[0]
    w = (hi.loc[d0:d1].iloc[1:].max() / jy.loc[d0] - 1) * 100, (lo.loc[d0:d1].iloc[1:].min() / jy.loc[d0] - 1) * 100
    rows.append([y, r((jy.loc[d1] / jy.loc[d0] - 1) * 100), r(w[0]), r(w[1])])
yd = pd.DataFrame(rows, columns=['y', 'chg', 'maxup', 'maxdn'])
# 普通の3〜4営業日の変化(絶対値)と比較
c4d = (jy.pct_change(3) * 100).abs()
c6 = {'last': r(jy.iloc[-1], 3), 'chg': r(R['JPY=X'].iloc[-1]), 'dxy': r(P['DX-Y.NYB'].iloc[-1], 3), 'eurusd': r(P['EURUSD=X'].iloc[-1], 4),
      'high_2026': r(jy['2026'].max(), 3), 'high_2026_date': str(jy['2026'].idxmax().date()),
      'holiday': {'n': len(yd), 'abs_med': r(yd.chg.abs().median()), 'yen_up_n': int((yd.chg < 0).sum()),
                  'abs_ge_1.5': int((yd.chg.abs() >= 1.5).sum()), 'detail': yd.values.tolist()},
      'normal_3d_abs_med': r(c4d['2003':].median()), 'normal_3d_abs_ge_1.5_share': r((c4d['2003':] >= 1.5).mean() * 100, 1)}
out['usdjpy_holiday'] = c6
json.dump(out, open('/home/user/market-hp/insights/data/analysis/2026-12-31.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(c6, ensure_ascii=False))
