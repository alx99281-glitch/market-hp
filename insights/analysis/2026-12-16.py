"""分析の視点 2026-12-16号(対象: 2026-12-15 米国取引日)"""
import json
import numpy as np, pandas as pd
D = '/tmp/market-data/'
d = pd.read_parquet(D + 'daily.parquet')
P = d.pivot(index='date', columns='ticker', values='close').sort_index()
O = d.pivot(index='date', columns='ticker', values='open').sort_index()
V = d.pivot(index='date', columns='ticker', values='volume').sort_index()
R = P.apply(lambda c: c.dropna().pct_change() * 100)  # 週末の行(暗号資産)で月曜が欠けないよう銘柄ごとに計算
T = pd.Timestamp('2026-12-15')
out = {}
r2 = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)

# ---- 1. NVDA: 高値から-50%
n = P['NVDA'].dropna()
pk_date = n.loc['2026-01-01':].idxmax(); pk = n[pk_date]
dd = n / n.cummax() - 1
red = (R['NVDA'].dropna().loc[pk_date:].iloc[1:] < 0)
# 過去の-50%到達局面(2000年以降、前の局面の高値更新後に再到達したもの)
ev = []; armed = True; cm = n.cummax()
for t, v in dd.items():
    if t >= pd.Timestamp('2026-01-01'): break
    if v <= -0.5 and armed:
        i = n.index.get_loc(t)
        f = {}
        for h in (20, 60, 120, 250):
            f[h] = r2((n.iloc[i + h] / n.iloc[i] - 1) * 100) if i + h < len(n) else None
        mdd = r2((n.iloc[i:i + 250].min() / n.iloc[i] - 1) * 100)
        ev.append({'date': str(t.date()), 'peak_date': str(n.loc[:t].idxmax().date()), 'fwd': f, 'further_dd_250d': mdd})
        armed = False
    if v == 0: armed = True
sox_dd = P['^SOX'] / P['^SOX'].loc[pk_date:].cummax() - 1
rel = (P['NVDA'] / P['^SOX'])
out['nvda'] = {
    'close': r2(n[T]), 'today': r2(R.loc[T, 'NVDA']), 'peak_date': str(pk_date.date()), 'peak': r2(pk),
    'from_peak': r2(dd[T] * 100), 'sessions_since_peak': int(len(red)), 'red_days': int(red.sum()),
    'red_last48': int(red.iloc[-48:].sum()),
    'sox_from_same_peak_date': r2((P['^SOX'][T] / P['^SOX'].loc[pk_date:].max() - 1) * 100),
    'rel_vs_sox_since_peak': r2((rel[T] / rel[pk_date] - 1) * 100),
    'ytd': r2((n[T] / n.loc[:'2025-12-31'].iloc[-1] - 1) * 100),
    'low_since': str(n[n <= n[T]].loc[:'2026-12-14'].index.max().date()),
    'peers_today': {k: r2(R.loc[T, k]) for k in ['^SOX', 'AMD', 'AVGO', 'MU', 'TSM', 'ARM', 'MRVL', 'SMH']},
    'past_50pct_events': ev,
}

# ---- 2. Oracle 決算翌日 + AIインフラの分かれ
o = P['ORCL']; oo = O['ORCL']
gap = (oo[T] / o.shift(1)[T] - 1) * 100; intr = (o[T] / oo[T] - 1) * 100
ov = V['ORCL']; ovx = ov[T] / ov.loc[:'2026-12-14'].iloc[-20:].mean()
prev = json.load(open('insights/data/analysis/2026-12-15.json'))['oracle']['events']
pos = [e for e in prev if e['gap'] > 0]
pos_intr = [{'date': e['date'], 'gap': e['gap'], 'ret': e['ret'], 'close_vs_open': r2(e['ret'] - e['gap']), 'fwd20': e['fwd20_from_close']} for e in pos]
# NVDA-3%以下 & ORCL+5%以上の日
m = (R['NVDA'] <= -3) & (R['ORCL'] >= 5)
days = R.index[m]
out['oracle'] = {
    'close': r2(o[T]), 'today': r2(R.loc[T, 'ORCL']), 'gap_open': r2(gap), 'open_to_close': r2(intr), 'vol_x20': r2(ovx),
    'from_peak': r2((o[T] / o.max() - 1) * 100),
    'pos_gap_events': pos_intr,
    'n_pos_gap_closed_above_open_by_5': sum(1 for e in pos_intr if e['close_vs_open'] >= 5),
    'nvda_down3_orcl_up5_days': [str(x.date()) for x in days],
    'ai_today': {k: r2(R.loc[T, k]) for k in ['ORCL', 'NET', 'CRWV', 'NBIS', 'ANT', 'NVDA', 'MSFT', 'META', 'GOOGL', 'AMZN', 'DELL', 'SNDK', 'STX', 'WDC', 'MU']},
}
# 対象日のAI関連: 買い手側/受け手側の分類での平均
grp = {'cloud_ai_services': ['ORCL', 'NET', 'CRWV', 'NBIS', 'ANT'], 'hyperscalers': ['MSFT', 'META', 'GOOGL', 'AMZN'],
       'chips': ['NVDA', 'AMD', 'AVGO', 'MU', 'TSM', 'ARM', 'MRVL'], 'storage': ['SNDK', 'STX', 'WDC']}
out['oracle']['group_avg'] = {g: r2(R.loc[T, v].mean()) for g, v in grp.items()}
c60 = R.loc[:T].iloc[-60:]
out['oracle']['corr60_orcl'] = {k: r2(c60['ORCL'].corr(c60[k])) for k in ['CRWV', 'NBIS', 'NVDA', 'NET', '^SOX']}

# ---- 3. S&P500 の月次連続下落
s = P['^GSPC'].dropna()
me = s.resample('ME').last()
mr = me.pct_change() * 100
cur = mr.copy()
cur.index = cur.index.to_period('M')
last = {str(k): r2(v) for k, v in cur.loc['2026-06':].items()}
# 連続下落(当月を含め途中経過)
streaks = []; run = []
for k, v in cur.dropna().items():
    if v < 0: run.append(k)
    else:
        if len(run) >= 4: streaks.append(run)
        run = []
if len(run) >= 4: streaks.append(run)
st = []
for rr in streaks:
    end = rr[-1].to_timestamp('M')
    i = me.index.get_indexer([end], method='nearest')[0]
    f3 = r2((me.iloc[i + 3] / me.iloc[i] - 1) * 100) if i + 3 < len(me) else None
    f12 = r2((me.iloc[i + 12] / me.iloc[i] - 1) * 100) if i + 12 < len(me) else None
    st.append({'from': str(rr[0]), 'to': str(rr[-1]), 'months': len(rr), 'cum': r2((me.iloc[i] / me.iloc[i - len(rr)] - 1) * 100), 'fwd3m': f3, 'fwd12m': f12})
# 4か月目までの「下げ幅が毎月拡大」
worsening = []
v = cur.dropna()
for i in range(3, len(v)):
    w = v.iloc[i-3:i+1]
    if (w < 0).all() and (np.diff(w.values) < 0).all():
        worsening.append(str(v.index[i]))
# 12/15時点の月初来と、残りの営業日で
mtd_pos = []  # 2000年以降、12/15時点の月初来が-3%以下の年の12月の最終月次
for y in range(2000, 2026):
    try:
        a = s.loc[:f'{y}-11-30'].iloc[-1]; b = s.loc[:f'{y}-12-15'].iloc[-1]; c = s.loc[:f'{y}-12-31'].iloc[-1]
    except Exception: continue
    mtd_pos.append({'year': y, 'mtd_1215': r2((b / a - 1) * 100), 'rest': r2((c / b - 1) * 100), 'dec': r2((c / a - 1) * 100)})
out['monthly'] = {'recent': last, 'streaks_ge4_since2000': st, 'worsening4': worsening,
                  'dec_mtd': r2((s[T] / s.loc[:'2026-11-30'].iloc[-1] - 1) * 100),
                  'ytd': r2((s[T] / s.loc[:'2025-12-31'].iloc[-1] - 1) * 100),
                  'from_high': r2((s[T] / s.max() - 1) * 100), 'high_date': str(s.idxmax().date()),
                  'dec_mid_rest_all': mtd_pos,
                  'rest_of_dec_up_ratio': f"{sum(1 for x in mtd_pos if x['rest'] > 0)}/{len(mtd_pos)}",
                  'rest_when_mtd_le_m3': [x for x in mtd_pos if x['mtd_1215'] <= -3]}

# ---- 4. ダウ年初来マイナス、景気敏感の下げ
dj = P['^DJI'].dropna()
spx = R['^GSPC']; ndx = R['^NDX']; dji = R['^DJI']
cond = (spx <= -1.0) & (dji - ndx <= -0.7)
out['dow'] = {'close': r2(dj[T]), 'today': r2(R.loc[T, '^DJI']), 'ytd': r2((dj[T] / dj.loc[:'2025-12-31'].iloc[-1] - 1) * 100),
              'end2025': r2(dj.loc[:'2025-12-31'].iloc[-1]), 'from_high': r2((dj[T] / dj.max() - 1) * 100), 'high_date': str(dj.idxmax().date()),
              'ndx_ytd': r2((P['^NDX'][T] / P['^NDX'].loc[:'2025-12-31'].iloc[-1] - 1) * 100),
              'rsp_ytd': r2((P['RSP'][T] / P['RSP'].loc[:'2025-12-31'].iloc[-1] - 1) * 100),
              'iwm_ytd': r2((P['IWM'][T] / P['IWM'].loc[:'2025-12-31'].iloc[-1] - 1) * 100),
              'sectors_today': {k: r2(R.loc[T, k]) for k in ['XLE', 'XLB', 'XLI', 'XLF', 'XLY', 'XLV', 'XLP', 'XLU', 'XLK', 'XLC', 'XLRE', 'XHB', 'XRT', 'KRE', 'IWM', 'RSP']},
              'tnx': r2(P['^TNX'][T]), 'tnx_chg_bp': r2((P['^TNX'][T] - P['^TNX'].shift(1)[T]) * 100),
              'irx_chg_bp': r2((P['^IRX'][T] - P['^IRX'].shift(1)[T]) * 100),
              'cond_days_total': int(cond.sum()), 'cond_days_2026': int(cond.loc['2026'].sum()),
              }
# 条件の日の20日後のDJIとNDXの差
fw = []
for t in R.index[cond]:
    i = P.index.get_loc(t)
    if i + 20 < len(P) and t < T:
        fw.append((P['^DJI'].iloc[i+20] / P['^DJI'].iloc[i] - 1) * 100 - (P['^NDX'].iloc[i+20] / P['^NDX'].iloc[i] - 1) * 100)
out['dow']['cond_fwd20_dji_minus_ndx'] = {'n': len(fw), 'median': r2(np.nanmedian(fw)), 'dji_beats': int((np.array(fw) > 0).sum()), 'n_valid': int(np.isfinite(np.array(fw)).sum())}

# ---- 5. アンソロピック ロックアップ解除日
a = P['ANT'].dropna(); av = V['ANT']
out['anthropic'] = {'close': r2(a[T]), 'today': r2(R.loc[T, 'ANT']), 'gap': r2((O['ANT'][T] / a.shift(1)[T] - 1) * 100),
                    'record_close': bool(a[T] >= a.max()), 'vol_m': r2(av[T] / 1e6), 'vol_avg10_m': r2(av.loc[:'2026-12-14'].iloc[-10:].mean() / 1e6),
                    'lockup_shares_m': 303, 'vol_over_lockup': r2(av[T] / 303e6),
                    'vs_ipo': r2((a[T] / 83 - 1) * 100), 'lockup_value_bn': r2(303e6 * a[T] / 1e9),
                    'sessions_listed': int(len(a)), 'corr20_ndx': r2(R['ANT'].loc[:T].iloc[-20:].corr(R['^NDX'].loc[:T].iloc[-20:])),
                    'rel_ndx_today': r2(R.loc[T, 'ANT'] - R.loc[T, '^NDX'])}

# ---- スナップショット
out['snapshot'] = {k: {'close': r2(P[k][T]), 'chg': r2(R.loc[T, k])} for k in
                   ['^GSPC', '^DJI', '^NDX', '^SOX', 'RSP', '^RUT', '^VIX', '^VIX3M', '^TNX', '^IRX', 'JPY=X', 'DX-Y.NYB', 'CL=F', 'BZ=F', 'GC=F', 'SI=F', 'BTC-USD', 'NKD=F', 'EWY', 'EWT']}
out['snapshot']['vix_vix3m'] = r2(P['^VIX'][T] / P['^VIX3M'][T])
json.dump(out, open('insights/data/analysis/2026-12-16.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, default=str)[:9000])
