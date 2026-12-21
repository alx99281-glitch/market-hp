"""分析の視点 2026-12-22 号(対象: 2026-12-21 NY引け)の検証スクリプト"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet'); D['date'] = pd.to_datetime(D['date'])
C = D.pivot(index='date', columns='ticker', values='close')
V = D.pivot(index='date', columns='ticker', values='volume')
ASOF = pd.Timestamp('2026-12-21')
C = C[C.index <= ASOF]; V = V[V.index <= ASOF]
spx = C['^GSPC'].dropna()
out = {}
r = lambda a, b: round((a / b - 1) * 100, 2)

# 1) Anthropic: 採用発表(12/3)前から採用日まで
ant = C['ANT'].dropna(); av = V['ANT'].dropna()
out['ant'] = {
  'close': {d.strftime('%m/%d'): round(float(x), 2) for d, x in ant.tail(15).items()},
  'chg_1221': r(ant.iloc[-1], ant.iloc[-2]),
  'from_1202_to_1218': r(ant.loc['2026-12-18'], ant.loc['2026-12-02']),
  'from_1215_to_1218': r(ant.loc['2026-12-18'], ant.loc['2026-12-15']),
  'vol_1221_m': round(float(av.iloc[-1]) / 1e6, 1), 'vol_1218_m': round(float(av.loc['2026-12-18']) / 1e6, 1),
  'vol_10d_avg_before_1218_m': round(float(av.loc[:'2026-12-17'].tail(10).mean()) / 1e6, 1),
  'ndx_1221': r(C['^NDX'].dropna().iloc[-1], C['^NDX'].dropna().iloc[-2]),
  'crwv_1221': r(C['CRWV'].dropna().iloc[-1], C['CRWV'].dropna().iloc[-2]),
  'crwv_from_1215': r(C['CRWV'].dropna().iloc[-1], C['CRWV'].loc['2026-12-15']),
  'n_days_listed': int(len(ant)), 'first_close': round(float(ant.iloc[0]), 2), 'first_date': str(ant.index[0].date()),
}

# 2) 月次の連続下落
m = spx.resample('ME').last()
mr = m.pct_change() * 100
nov = m.loc['2026-11-30']
out['monthly'] = {'last4': {d.strftime('%Y-%m'): round(float(x), 2) for d, x in mr.tail(4).items()},
                  'nov_close': round(float(nov), 2), 'mtd_1221': r(spx.iloc[-1], nov)}
mr_c = mr.iloc[:-1].dropna()  # 完了した月
streaks = []; cnt = 0
for d, x in mr_c.items():
    cnt = cnt + 1 if x < 0 else 0
    if cnt == 3:
        nxt = mr.shift(-1).loc[d]
        fwd3 = (m.shift(-3).loc[d] / m.loc[d] - 1) * 100
        fwd6 = (m.shift(-6).loc[d] / m.loc[d] - 1) * 100
        streaks.append({'end': d.strftime('%Y-%m'), 'next_month': None if pd.isna(nxt) else round(float(nxt), 2),
                        'fwd3m': None if pd.isna(fwd3) else round(float(fwd3), 2),
                        'fwd6m': None if pd.isna(fwd6) else round(float(fwd6), 2)})
out['monthly']['three_down_since2000'] = streaks
# 4か月以上の連続下落
cnt = 0; four = []
for d, x in mr_c.items():
    cnt = cnt + 1 if x < 0 else 0
    if cnt >= 4: four.append(d.strftime('%Y-%m'))
out['monthly']['four_plus_months'] = four
# 12月: 12/21前後(第15営業日付近)の月初来と、月末までの残り
dec = []
for y in range(2000, 2026):
    s = spx[(spx.index.year == y) & (spx.index.month == 12)]
    prev = spx[spx.index < pd.Timestamp(f'{y}-12-01')].iloc[-1]
    upto = s[s.index <= pd.Timestamp(f'{y}-12-21')]
    if len(upto) == 0: continue
    mtd = (upto.iloc[-1] / prev - 1) * 100
    rest = (s.iloc[-1] / upto.iloc[-1] - 1) * 100
    dec.append({'year': y, 'mtd_to_1221': round(float(mtd), 2), 'rest': round(float(rest), 2), 'month': round(float((s.iloc[-1]/prev-1)*100), 2)})
dd = pd.DataFrame(dec)
near = dd[dd.mtd_to_1221.abs() <= 1.0]
out['monthly']['dec_rest_all'] = {'n': len(dd), 'up': int((dd.rest > 0).sum()), 'median': round(float(dd.rest.median()), 2)}
out['monthly']['dec_near_flat'] = {'n': len(near), 'month_up': int((near.month > 0).sum()), 'rows': near.to_dict('records')}
out['monthly']['dec_rest_min'] = dd.nsmallest(3, 'rest')[['year', 'rest']].to_dict('records')
# 2000年の9〜12月
out['monthly']['y2000_sep_dec'] = {d.strftime('%Y-%m'): round(float(x), 2) for d, x in mr.loc['2000-09':'2000-12'].items()}

# 3) 10年金利5%台と株
tnx = C['^TNX'].dropna(); fvx = C['^FVX'].dropna(); irx = C['^IRX'].dropna()
out['rates'] = {'tnx': round(float(tnx.iloc[-1]), 3), 'tnx_chg_bp': round(float((tnx.iloc[-1]-tnx.iloc[-2])*100), 1),
                'fvx': round(float(fvx.iloc[-1]), 3), 'fvx_chg_bp': round(float((fvx.iloc[-1]-fvx.iloc[-2])*100), 1),
                'irx': round(float(irx.iloc[-1]), 3), 'tyx': round(float(C['^TYX'].dropna().iloc[-1]), 3),
                'tnx_4d_bp': round(float((tnx.iloc[-1]-tnx.loc['2026-12-15'])*100), 1),
                'fvx_4d_bp': round(float((fvx.iloc[-1]-fvx.loc['2026-12-15'])*100), 1),
                'spx_4d': r(spx.iloc[-1], spx.loc['2026-12-15'])}
y26 = tnx[tnx.index.year == 2026]
out['rates']['days_ge5_2026'] = int((y26 >= 5).sum()); out['rates']['days_2026'] = int(len(y26))
out['rates']['tnx_2026_max'] = [str(y26.idxmax().date()), round(float(y26.max()), 3)]
# 4日続伸 かつ 同じ4日で10年金利+10bp以上 (2000年以降)
df = pd.DataFrame({'s': spx, 't': tnx}).dropna()
ret = df.s.pct_change()
up4 = (ret > 0).rolling(4).sum() == 4
dt4 = df.t.diff(4) * 100
sig = df[up4 & (dt4 >= 10)].index
ev = []; last = None
for d in sig:
    if last is not None and (d - last).days < 30: continue
    last = d; i = df.index.get_loc(d)
    f20 = (df.s.iloc[i+20] / df.s.iloc[i] - 1) * 100 if i + 20 < len(df) else None
    t20 = (df.t.iloc[i+20] - df.t.iloc[i]) * 100 if i + 20 < len(df) else None
    ev.append({'date': str(d.date()), 'spx4d': round(float((df.s.iloc[i]/df.s.iloc[i-4]-1)*100), 2), 'tnx4d_bp': round(float(dt4.loc[d]), 1),
               'tnx': round(float(df.t.iloc[i]), 2),
               'spx_f20': None if f20 is None else round(float(f20), 2), 'tnx_f20_bp': None if t20 is None else round(float(t20), 1)})
E = pd.DataFrame(ev); Ec = E.dropna()
out['rates']['up4_rates_up10'] = {'n': len(Ec), 'f20_median': round(float(Ec.spx_f20.median()), 2), 'f20_up': int((Ec.spx_f20 > 0).sum()),
                                  'tnx_f20_median_bp': round(float(Ec.tnx_f20_bp.median()), 1), 'events': ev}
# 比較: 4日続伸すべて
sig_all = df[up4].index; ev2 = []; last = None
for d in sig_all:
    if last is not None and (d - last).days < 30: continue
    last = d; i = df.index.get_loc(d)
    if i + 20 < len(df): ev2.append((df.s.iloc[i+20] / df.s.iloc[i] - 1) * 100)
ev2 = pd.Series(ev2)
out['rates']['up4_all'] = {'n': len(ev2), 'f20_median': round(float(ev2.median()), 2), 'f20_up': int((ev2 > 0).sum())}
# 10年5%以上の日のS&P 日次騰落(2026)
s26 = ret[ret.index.year == 2026]; t26 = df.t[df.t.index.year == 2026]
out['rates']['spx_daily_when_ge5_2026'] = round(float(s26[t26.shift(0) >= 5].mean() * 100), 3)
out['rates']['spx_daily_when_lt5_2026'] = round(float(s26[t26 < 5].mean() * 100), 3)

# 4) ハイパースケーラー vs 半導体
hs = ['MSFT', 'GOOGL', 'AMZN', 'META', 'ORCL']
CE = C[C['SPY'].notna()]
R = CE.pct_change() * 100
hs_d = R[hs].mean(axis=1); sox_d = R['^SOX']
out['hyper'] = {'1221': {t: round(float(R[t].iloc[-1]), 2) for t in hs + ['NVDA', 'AVGO', 'AMD', 'MU', 'SNDK', 'WDC', '^SOX', 'SMH', 'TSM', 'ASML', 'NET', 'RSP', 'SPY']},
                'hs_avg_1221': round(float(hs_d.iloc[-1]), 2)}
cond = (hs_d >= 1.0) & (sox_d <= -0.5)
idx = R.index[cond.fillna(False)]
idx = idx[idx >= '2010-01-01']
rows = []
hsI = (1 + R[hs].mean(axis=1).fillna(0) / 100).cumprod(); soxI = CE['^SOX'].ffill()
for d in idx[:-1]:
    i = R.index.get_loc(d)
    if i + 20 >= len(R): continue
    rel = ((hsI.iloc[i+20] / hsI.iloc[i]) - (soxI.iloc[i+20] / soxI.iloc[i])) * 100
    rows.append({'date': str(d.date()), 'rel20': round(float(rel), 2), 'sox20': round(float((soxI.iloc[i+20]/soxI.iloc[i]-1)*100), 2)})
H = pd.DataFrame(rows)
out['hyper']['split_days_since2010'] = {'n': len(H), 'rel20_median': round(float(H.rel20.median()), 2), 'hs_beat': int((H.rel20 > 0).sum()),
                                        'sox20_median': round(float(H.sox20.median()), 2), 'recent': rows[-6:],
                                        'count_2026': int(sum(1 for x in idx if x.year == 2026))}
# 期間比較: 12/15以降, 1か月, 3か月, 年初来
def per(start):
    a = round(float((hsI.iloc[-1] / hsI.loc[start:].iloc[0] - 1) * 100), 2)
    b = r(soxI.iloc[-1], soxI.loc[start:].iloc[0]); return [a, b]
out['hyper']['periods'] = {'since_1215': per('2026-12-15'), '1m(11/20)': per('2026-11-20'), '3m(9/21)': per('2026-09-21'), 'ytd(12/31)': per('2025-12-31')}
# 個別の期間
out['hyper']['since_1215_each'] = {t: r(C[t].iloc[-1], C[t].loc['2026-12-15']) for t in hs + ['NVDA', 'AVGO', 'AMD', 'MU', '^SOX']}
out['hyper']['from_2026high'] = {t: r(C[t].iloc[-1], C[t].loc['2026'].max()) for t in hs + ['NVDA', 'MU', '^SOX']}
# 60日相関 ハイパースケーラー平均とSOX
out['hyper']['corr60'] = round(float(hs_d.tail(60).corr(sox_d.tail(60))), 2)
out['hyper']['corr60_3m_ago'] = round(float(hs_d.iloc[-123:-63].corr(sox_d.iloc[-123:-63])), 2)

# 5) ビットコインと株
btc = C['BTC-USD'].dropna()
out['btc'] = {'close': round(float(btc.iloc[-1]), 0), 'chg_1d': r(btc.iloc[-1], btc.iloc[-2]),
              'chg_since_1218': r(btc.iloc[-1], btc.loc['2026-12-18']),
              'from_2026high': r(btc.iloc[-1], btc.loc['2026'].max()), 'high_date': str(btc.loc['2026'].idxmax().date()),
              'mstr_1221': round(float(R['MSTR'].iloc[-1]), 2), 'ibit_1221': round(float(R['IBIT'].iloc[-1]), 2)}
tr = pd.DataFrame({'b': C['BTC-USD'], 'q': C['QQQ']}).dropna().pct_change().dropna()
out['btc']['corr60_qqq'] = round(float(tr.tail(60).corr().iloc[0, 1]), 2)
out['btc']['corr60_qqq_3m_ago'] = round(float(tr.iloc[-123:-63].corr().iloc[0, 1]), 2)
# 株とBTCの方向が逆の日 (QQQ>+0.2%, BTC<-3%) 2018年以降
x = tr[tr.index >= '2018-01-01']
cnd = x[(x.q > 0.002) & (x.b < -0.03)]
out['btc']['qqq_up_btc_down3_since2018'] = int(len(cnd))
out['btc']['qqq_up_btc_down3_2026'] = int((cnd.index.year == 2026).sum())

# スナップショット用
def chg(t):
    s = C[t].dropna(); return round(float(s.iloc[-1]), 3), r(s.iloc[-1], s.iloc[-2])
out['snap'] = {t: chg(t) for t in ['^GSPC', '^DJI', '^NDX', '^SOX', 'RSP', '^RUT', 'NVDA', 'ANT', 'MU', '^VIX', 'JPY=X', 'DX-Y.NYB', 'CL=F', 'BZ=F', 'GC=F', 'BTC-USD', 'NKD=F', '^VIX3M']}
out['snap']['spx_from_high'] = r(spx.iloc[-1], spx.loc['2026'].max()); out['snap']['spx_high'] = [str(spx.loc['2026'].idxmax().date()), round(float(spx.loc['2026'].max()), 2)]
out['snap']['spx_low_since_high'] = [str(spx.loc['2026-10-06':].idxmin().date()), round(float(spx.loc['2026-10-06':].min()), 2)]
out['snap']['spx_ytd'] = r(spx.iloc[-1], spx.loc['2025-12-31'])
out['snap']['spx_intraday_low'] = round(float(D[(D.ticker=='^GSPC')&(D.date>='2026-10-06')].low.min()), 2)
json.dump(out, open('/home/user/market-hp/insights/data/analysis/2026-12-22.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, default=str))
