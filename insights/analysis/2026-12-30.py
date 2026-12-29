"""分析の視点 2026-12-30 号の検証(米国 2026-12-29 引けまで)"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
P = D.pivot(index='date', columns='ticker', values='close').sort_index()
P.index = pd.to_datetime(P.index)
ASOF = pd.Timestamp('2026-12-29')
out = {}
def r(x, n=2): return None if x is None or pd.isna(x) else round(float(x), n)
def fwd(s, i, n):
    j = i + n
    return (s.iloc[j] / s.iloc[i] - 1) * 100 if j < len(s) else np.nan
def stats(v):
    v = pd.Series(v).dropna()
    return dict(n=int(len(v)), up=int((v > 0).sum()), med=r(v.median()), mean=r(v.mean()))

# ---- 1. マイクロンの連続安 ----
mu = P['MU'].dropna(); mu = mu[mu.index <= ASOF]
ret = mu.pct_change() * 100
down = (ret < 0).astype(int)
streak = down.groupby((down == 0).cumsum()).cumsum()
cur = int(streak.iloc[-1])
peak = mu[mu.index >= '2026-01-01'].max(); peakd = mu[mu.index >= '2026-01-01'].idxmax()
start_val = mu.iloc[-1 - cur]
res = {'streak': cur, 'close': r(mu.iloc[-1]), 'chg_1d': r(ret.iloc[-1]),
       'streak_total': r((mu.iloc[-1] / start_val - 1) * 100), 'peak_2026': r(peak), 'peak_date': str(peakd.date()),
       'from_peak': r((mu.iloc[-1] / peak - 1) * 100)}
# 過去の n日以上連続安(初めて到達した日)の後
ev = [i for i in range(len(mu)) if streak.iloc[i] == cur and mu.index[i] < ASOF]
f5 = [fwd(mu, i, 5) for i in ev]; f20 = [fwd(mu, i, 20) for i in ev]
res['hist_events'] = len(ev)
res['fwd5'] = stats(f5); res['fwd20'] = stats(f20)
res['event_dates_recent'] = [str(mu.index[i].date()) for i in ev[-6:]]
# 全日の比較
all5 = [fwd(mu, i, 5) for i in range(len(mu) - 5)]
all20 = [fwd(mu, i, 20) for i in range(len(mu) - 20)]
res['all_fwd5'] = stats(all5); res['all_fwd20'] = stats(all20)
# 2020年以降のみ
ev2 = [i for i in ev if mu.index[i] >= pd.Timestamp('2015-01-01')]
res['since2015_fwd20'] = stats([fwd(mu, i, 20) for i in ev2])
# 同期間の他のメモリ・半導体
per = {}
s0 = mu.index[-1 - cur]
for t in ['MU', 'SNDK', 'WDC', 'STX', 'NVDA', 'AVGO', '^SOX', '^NDX', 'CIBR', 'PANW', 'CRWD']:
    s = P[t].dropna()
    per[t] = r((s.loc[:ASOF].iloc[-1] / s.loc[:s0].iloc[-1] - 1) * 100)
res['since_streak_start'] = {'start': str(s0.date()), 'chg': per}
# 日本: キオクシア、アドテスト(12/29 東京)
jp = {}
for t in ['285A.T', '6857.T', '8035.T']:
    s = P[t].dropna()
    jp[t] = {'last_date': str(s.index[-1].date()), 'chg_1d': r((s.iloc[-1] / s.iloc[-2] - 1) * 100)}
res['japan_1229'] = jp
# マイクロン当日 -4%以下の翌日のキオクシア(2025年以降、上場後)
k = P['285A.T'].dropna()
rows = []
for dt in ret.index[(ret <= -4) & (ret.index >= k.index[0])]:
    nxt = k.index[k.index > dt]
    if len(nxt):
        a = k.loc[nxt[0]]; b = k.loc[:dt].iloc[-1]
        rows.append((a / b - 1) * 100)
res['kioxia_next_after_mu_le_-4'] = stats(rows)
out['micron'] = res

# ---- 2. 入札の不調と10年5%台: 株と債券が同じ向きに動く ----
spy = P['^GSPC'].dropna(); tnx = P['^TNX'].dropna()
df = pd.concat([spy.pct_change() * 100, tnx.diff() * 100], axis=1, keys=['eq', 'dy']).dropna()
df = df[df.index <= ASOF]
yr = df.groupby(df.index.year).apply(lambda x: x['eq'].corr(x['dy']))
res = {'tnx': r(tnx.loc[ASOF], 3), 'tnx_chg_bp': r((tnx.loc[ASOF] - tnx.loc[:ASOF].iloc[-2]) * 100, 1)}
res['corr_eq_vs_dy_by_year'] = {int(k): r(v, 2) for k, v in yr.items() if k >= 2015}
c60 = df['eq'].rolling(60).corr(df['dy'])
res['corr60_now'] = r(c60.iloc[-1], 2)
res['corr60_month_end_2026'] = {str(k.date()): r(v, 2) for k, v in c60[c60.index >= '2026-01-01'].resample('ME').last().items()}
res['corr60_min_2026'] = r(c60[c60.index >= '2026-01-01'].min(), 2)
# 10年の高さ(2007年以降の高値)
t2 = tnx[tnx.index <= ASOF]
above = t2[t2 >= t2.loc[ASOF]]
res['tnx_max_2026'] = r(t2[t2.index >= '2026-01-01'].max(), 3)
res['tnx_last_higher_date'] = str(above.index[-2].date()) if len(above) > 1 else None
# 金利が+2.5bp以上の日のS&P500
for lab, msk in [('2026', df.index.year == 2026), ('2003_2025', (df.index.year >= 2003) & (df.index.year <= 2025))]:
    x = df[msk]
    up = x[x['dy'] >= 2.5]['eq']
    res[f'eq_on_dy_ge2.5_{lab}'] = stats(up)
    res[f'eq_all_{lab}'] = stats(x['eq'])
# 10年が5%以上で引けた日の後20日(2000年以降)
fw = []
idx = list(spy.index)
for dt in t2.index[(t2 >= 5.0) & (t2.index >= '2000-01-01') & (t2.index < ASOF)]:
    if dt in spy.index:
        i = idx.index(dt); fw.append(fwd(spy, i, 20))
res['spx_fwd20_when_tnx_ge5'] = stats(fw)
res['tnx_ge5_days_2026'] = int(((t2 >= 5.0) & (t2.index >= '2026-01-01')).sum())
res['tnx_ge5_days_2000_2007'] = int(((t2 >= 5.0) & (t2.index < '2008-01-01')).sum())
res['spx_fwd20_all'] = stats([fwd(spy, i, 20) for i in range(len(spy) - 20) if spy.index[i] >= pd.Timestamp('2000-01-01')])
# ドル円と金利
jpy = P['JPY=X'].dropna()
j = pd.concat([jpy.pct_change() * 100, tnx.diff() * 100], axis=1, keys=['fx', 'dy']).dropna()
j26 = j[j.index.year == 2026]
res['usdjpy'] = r(jpy.loc[ASOF], 3); res['usdjpy_chg'] = r((jpy.loc[ASOF] / jpy.loc[:ASOF].iloc[-2] - 1) * 100)
res['usdjpy_max_2026'] = r(jpy[jpy.index >= '2026-01-01'].max(), 3)
res['usdjpy_max_date'] = str(jpy[jpy.index >= '2026-01-01'].idxmax().date())
res['corr_usdjpy_dy_2026'] = r(j26['fx'].corr(j26['dy']), 2)
b = np.polyfit(j26['dy'], j26['fx'], 1)
res['usdjpy_beta_pct_per_bp_2026'] = r(b[0], 3)
dx = P['DX-Y.NYB'].dropna(); eu = P['EURUSD=X'].dropna()
res['dxy'] = r(dx.loc[ASOF], 2); res['eurusd'] = r(eu.loc[ASOF], 4)
gc = P['GC=F'].dropna(); res['gold'] = r(gc.loc[ASOF], 1); res['gold_chg'] = r((gc.loc[ASOF] / gc.loc[:ASOF].iloc[-2] - 1) * 100)
ief = P['IEF'].dropna(); res['ief_chg'] = r((ief.loc[ASOF] / ief.loc[:ASOF].iloc[-2] - 1) * 100)
out['rates'] = res

# ---- 3. サイバーセキュリティと半導体の差 ----
ci = P['CIBR'].dropna(); sx = P['SOXX'].dropna()
pair = pd.concat([ci, sx], axis=1, keys=['c', 's']).dropna()
pair = pair[pair.index <= ASOF]
sp21 = (pair['c'].pct_change(21) - pair['s'].pct_change(21)) * 100
res = {'cibr_21d': r(pair['c'].pct_change(21).iloc[-1] * 100), 'soxx_21d': r(pair['s'].pct_change(21).iloc[-1] * 100),
       'spread_21d': r(sp21.iloc[-1]), 'spread_pct_rank': r((sp21 <= sp21.iloc[-1]).mean() * 100, 1),
       'history_from': str(pair.index[0].date())}
thr = sp21.quantile(0.97)
res['thr_97pct'] = r(thr)
# 閾値超え(20日以内の重複を除く)の後の21日
ev = []; last = None
for i, (dt, v) in enumerate(sp21.items()):
    if v >= thr and (last is None or i - last > 20) and dt < ASOF:
        ev.append(i); last = i
nxt = []
for i in ev:
    if i + 21 < len(pair):
        a = pair['c'].iloc[i + 21] / pair['c'].iloc[i] - 1; bb = pair['s'].iloc[i + 21] / pair['s'].iloc[i] - 1
        nxt.append(((a - bb) * 100, a * 100))
res['events'] = [str(pair.index[i].date()) for i in ev]
res['next21_spread'] = stats([x[0] for x in nxt])
res['next21_cibr'] = stats([x[1] for x in nxt])
for t in ['CIBR', 'PANW', 'CRWD', 'NET']:
    s = P[t].dropna(); s = s[s.index <= ASOF]
    y0 = s[s.index <= '2025-12-31'].iloc[-1]
    res[t] = {'close': r(s.iloc[-1]), 'ytd': r((s.iloc[-1] / y0 - 1) * 100), 'chg_1d': r((s.iloc[-1] / s.iloc[-2] - 1) * 100),
              'is_record': bool(s.iloc[-1] >= s.max() - 1e-9)}
for t in ['SOXX', '^NDX', 'IGV']:
    s = P[t].dropna(); s = s[s.index <= ASOF]
    res[t + '_1d'] = r((s.iloc[-1] / s.iloc[-2] - 1) * 100)
out['cyber'] = res

# ---- 4. サンタラリー(12月最後の5営業日+1月最初の2営業日) ----
rows = []
for y in range(2000, 2026):
    s = spy
    dec = s[(s.index.year == y) & (s.index.month == 12)]
    jan = s[(s.index.year == y + 1) & (s.index.month == 1)]
    if len(dec) < 6 or len(jan) < 2: continue
    base = dec.iloc[-6]; end = jan.iloc[1]
    santa = (end / base - 1) * 100
    # その後: 1月2営業日目→1月末、→3月末
    janend = jan.iloc[-1]
    mar = s[(s.index.year == y + 1) & (s.index.month == 3)]
    q1 = (mar.iloc[-1] / end - 1) * 100 if len(mar) else np.nan
    yr_end = s[s.index.year == y + 1]
    full = (yr_end.iloc[-1] / dec.iloc[-1] - 1) * 100
    # 最初の3日(12/29相当の時点)
    first3 = (dec.iloc[-3] / base - 1) * 100
    rows.append(dict(year=y, santa=r(santa), first3=r(first3), jan_rest=r((janend / end - 1) * 100), q1_rest=r(q1), next_year=r(full)))
sr = pd.DataFrame(rows)
res = {'n': len(sr), 'santa_up': int((sr.santa > 0).sum()), 'santa_med': r(sr.santa.median())}
neg = sr[sr.santa <= 0]; pos = sr[sr.santa > 0]
for lab, x in [('neg', neg), ('pos', pos)]:
    res[lab] = dict(n=len(x), years=x.year.tolist(), jan_rest=stats(x.jan_rest), q1_rest=stats(x.q1_rest), next_year=stats(x.next_year))
# 最初の3日がマイナスだった年のサンタ期間全体
f3n = sr[sr.first3 < 0]
res['first3_neg'] = dict(n=len(f3n), years=f3n.year.tolist(), santa_up=int((f3n.santa > 0).sum()), santa_med=r(f3n.santa.median()))
res['recent'] = sr.tail(4).to_dict('records')
dec26 = spy[(spy.index.year == 2026) & (spy.index.month == 12)]
base = spy[spy.index <= '2026-12-23'].iloc[-1]
res['2026_so_far'] = r((spy.loc[ASOF] / base - 1) * 100)
res['2026_base'] = r(base)
res['spx_dec_mtd'] = r((spy.loc[ASOF] / spy[spy.index <= '2026-11-30'].iloc[-1] - 1) * 100)
res['spx_ytd'] = r((spy.loc[ASOF] / spy[spy.index <= '2025-12-31'].iloc[-1] - 1) * 100)
out['santa'] = res
# 均等加重と時価総額加重
rs = P['RSP'].dropna(); sp = P['SPY'].dropna()
out['breadth'] = {'rsp_1d': r((rs.loc[ASOF] / rs.loc[:ASOF].iloc[-2] - 1) * 100), 'spy_1d': r((sp.loc[ASOF] / sp.loc[:ASOF].iloc[-2] - 1) * 100)}
# S&P500採用の値下がり比率(daily-review、12/29があれば)
try:
    sp5 = pd.read_parquet('daily-review/data/prices.parquet')
    sp5['date'] = pd.to_datetime(sp5['date'])
    out['breadth']['sp500_lastdate'] = str(sp5.date.max().date())
except Exception as ex:
    out['breadth']['err'] = str(ex)

json.dump(out, open('insights/data/analysis/2026-12-30.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
