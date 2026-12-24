"""分析の視点 2026-12-25 (対象: 2026-12-24 米国の半日取引)"""
import json, numpy as np, pandas as pd
D = pd.read_parquet('/tmp/market-data/daily.parquet')
D['date'] = pd.to_datetime(D['date'])
px = D.pivot_table(index='date', columns='ticker', values='close').sort_index()
vol = D.pivot_table(index='date', columns='ticker', values='volume').sort_index()
F = pd.read_parquet('/tmp/market-data/fred.parquet'); F['date'] = pd.to_datetime(F['date'])
fred = F.pivot_table(index='date', columns='series', values='value').sort_index()
ASOF = pd.Timestamp('2026-12-24')
out = {}
r2 = lambda x: None if x is None or pd.isna(x) else round(float(x), 2)

def ret(t, a, b):
    s = px[t].dropna(); return (s.asof(b) / s.asof(a) - 1) * 100

# ---------- 1. サンタラリー期間(12月最後の5営業日+1月の最初の2営業日) ----------
spx = px['^GSPC'].dropna()
dgs2 = fred['DGS2'].dropna()
rows = []
for y in range(2000, 2026):
    dec = spx[(spx.index.year == y) & (spx.index.month == 12)]
    jan = spx[(spx.index.year == y + 1) & (spx.index.month == 1)]
    start_day = dec.index[-6]  # 最後の5営業日の前日
    end_day = jan.index[1]
    s0, s1 = spx[start_day], spx[end_day]
    santa = (s1 / s0 - 1) * 100
    first = (spx[dec.index[-5]] / s0 - 1) * 100
    jan_end = jan.index[-1]
    jan_ret = (spx[jan_end] / spx[dec.index[-1]] - 1) * 100
    nxt = spx[spx.index.year == y + 1]
    yr_ret = (nxt.iloc[-1] / spx[dec.index[-1]] - 1) * 100 if y + 1 <= 2025 else None
    hi = spx[:start_day].tail(252).max()
    dd = (s0 / hi - 1) * 100
    d2 = dgs2.asof(start_day) - dgs2.asof(start_day - pd.Timedelta(days=91))
    mtd = (s0 / spx[spx.index < dec.index[0]].iloc[-1] - 1) * 100
    rows.append(dict(year=y, start=str(start_day.date()), santa=santa, first_day=first, jan=jan_ret,
                     next_year=yr_ret, dd_from_high=dd, dgs2_3m_bp=d2 * 100, dec_mtd_at_start=mtd))
S = pd.DataFrame(rows)
def summ(df):
    return dict(n=int(len(df)), up=int((df.santa > 0).sum()), median=r2(df.santa.median()), mean=r2(df.santa.mean()))
cur_start = pd.Timestamp('2026-12-23')
cur = dict(start=str(cur_start.date()), start_close=r2(spx[cur_start]), d1=r2((spx[ASOF] / spx[cur_start] - 1) * 100),
           dd_from_high=r2((spx[cur_start] / spx[:cur_start].tail(252).max() - 1) * 100),
           dgs2_3m_bp=r2((dgs2.iloc[-1] - dgs2.asof(dgs2.index[-1] - pd.Timedelta(days=91))) * 100),
           dgs2_last=r2(dgs2.iloc[-1]), dgs2_date=str(dgs2.index[-1].date()),
           high_252=r2(spx[:ASOF].tail(252).max()), high_date=str(spx[:ASOF].tail(252).idxmax().date()),
           to_high=r2((spx[:ASOF].tail(252).max() / spx[ASOF] - 1) * 100))
out['santa'] = dict(current=cur, all=summ(S),
    first_day_up=summ(S[S.first_day > 0]), first_day_down=summ(S[S.first_day <= 0]),
    dgs2_up50=summ(S[S.dgs2_3m_bp >= 50]), dgs2_up50_years=S[S.dgs2_3m_bp >= 50].year.tolist(),
    below_high_3pct=summ(S[S.dd_from_high <= -3]),
    santa_neg=dict(n=int((S.santa <= 0).sum()), jan_median=r2(S[S.santa <= 0].jan.median()),
                   jan_up=int((S[S.santa <= 0].jan > 0).sum()),
                   next_year_median=r2(S[(S.santa <= 0) & S.next_year.notna()].next_year.median()),
                   next_year_up=int((S[(S.santa <= 0) & S.next_year.notna()].next_year > 0).sum()),
                   next_year_n=int(((S.santa <= 0) & S.next_year.notna()).sum())),
    santa_pos=dict(n=int((S.santa > 0).sum()), jan_median=r2(S[S.santa > 0].jan.median()),
                   jan_up=int((S[S.santa > 0].jan > 0).sum()),
                   next_year_median=r2(S[(S.santa > 0) & S.next_year.notna()].next_year.median()),
                   next_year_up=int((S[(S.santa > 0) & S.next_year.notna()].next_year > 0).sum()),
                   next_year_n=int(((S.santa > 0) & S.next_year.notna()).sum())),
    table=[{k: (r2(v) if isinstance(v, float) else v) for k, v in r.items()} for r in S.to_dict('records')])
# クリスマスイブの出来高(SPY、20日平均比)
spyv = vol['SPY'].dropna()
xv = []
for y in range(2005, 2027):
    d = pd.Timestamp(f'{y}-12-24')
    if d in spyv.index:
        xv.append(dict(year=y, ratio=r2(spyv[d] / spyv[:d].iloc[-21:-1].mean())))
out['xmas_eve_volume'] = dict(rows=xv, median_past=r2(np.median([x['ratio'] for x in xv if x['year'] < 2026])),
                              cur=[x for x in xv if x['year'] == 2026])

# ---------- 2. 週間で S&P500 上昇・SOX 下落の割れ ----------
w0 = pd.Timestamp('2026-12-18')
week = {t: r2(ret(t, w0, ASOF)) for t in ['^GSPC', '^DJI', '^NDX', '^SOX', 'RSP', 'IWM', 'XLC', 'XLK', 'SMH', 'NVDA', 'MU', 'AVGO', 'AMD', 'TSM', 'ASML', 'MRVL', 'META', 'GOOGL', 'MSFT', 'AMZN', 'ORCL', 'ANT', 'CIBR', 'IGV', '8035.T', '6857.T', '000660.KS', '005930.KS'] if t in px}
week['8035.T'] = r2(ret('8035.T', w0, pd.Timestamp('2026-12-24')))
day = {t: r2((px[t].dropna().asof(ASOF) / px[t].dropna()[:ASOF].iloc[-2] - 1) * 100) for t in ['^GSPC', '^DJI', '^NDX', '^SOX', 'RSP', 'IWM', 'NVDA', 'MU', 'META', 'GOOGL', 'XLC', 'ANT', 'BTC-USD', 'CL=F', 'GC=F', '^VIX', 'CIBR', 'AMZN', 'MSFT', 'AVGO', 'TSM', 'ORCL']}
sox = px['^SOX'].dropna(); sp = spx.reindex(sox.index)
r5s, r5p = sox.pct_change(5) * 100, sp.pct_change(5) * 100
f20s, f20p = (sox.shift(-20) / sox - 1) * 100, (sp.shift(-20) / sp - 1) * 100
cond = (r5p >= 1.5) & (r5s <= -3)
ev, last = [], None
for d in cond[cond].index:
    if d >= ASOF: continue
    if last is None or (d - last).days > 20:
        ev.append(d); last = d
E = pd.DataFrame(dict(date=ev, spx5=r5p[ev].values, sox5=r5s[ev].values, sox20=f20s[ev].values, spx20=f20p[ev].values)).dropna()
E['rel'] = E.sox20 - E.spx20
base = pd.DataFrame(dict(rel=(f20s - f20p))).dropna()
out['divergence'] = dict(week=week, day=day, n=int(len(E)), sox_up=int((E.sox20 > 0).sum()), sox20_median=r2(E.sox20.median()),
    rel_median=r2(E.rel.median()), rel_pos=int((E.rel > 0).sum()), base_rel_median=r2(base.rel.median()),
    base_rel_pos_pct=r2((base.rel > 0).mean() * 100),
    events=[dict(date=str(r.date.date()), spx5=r2(r.spx5), sox5=r2(r.sox5), sox20=r2(r.sox20), spx20=r2(r.spx20), rel=r2(r.rel)) for r in E.itertuples()],
    sox_ytd=r2(ret('^SOX', pd.Timestamp('2025-12-31'), ASOF)), spx_ytd=r2(ret('^GSPC', pd.Timestamp('2025-12-31'), ASOF)),
    sox_from_high=r2((sox[ASOF] / sox[:ASOF].tail(252).max() - 1) * 100), sox_high_date=str(sox[:ASOF].tail(252).idxmax().date()))

# ---------- 3. サイバーセキュリティの急騰 ----------
cy = {}
for t in ['CIBR', 'PANW', 'CRWD', 'NET', 'IGV', 'XLK', 'MU', 'SNDK', 'SMH']:
    s = px[t].dropna()
    cy[t] = dict(r21=r2((s[ASOF] / s[:ASOF].iloc[-22] - 1) * 100), ytd=r2(ret(t, pd.Timestamp('2025-12-31'), ASOF)),
                 last=r2(s[ASOF]), from_high=r2((s[ASOF] / s[:ASOF].max() - 1) * 100))
c = px['CIBR'].dropna(); r21 = c.pct_change(21) * 100
f20 = (c.shift(-20) / c - 1) * 100; f60 = (c.shift(-60) / c - 1) * 100
pct = (r21.dropna() < r21[ASOF]).mean() * 100
# 他のセクターETF(2000年以降)で、21日+20%以上(かつ過去5年の上位1%)の後
ets = ['XLK', 'XLE', 'XLB', 'XLI', 'XLF', 'XLY', 'XLV', 'XLP', 'XLU', 'SMH', 'IGV', 'CIBR', 'XBI', 'KRE', 'ITB', 'GDX', 'URA', 'TAN', 'LIT', 'COPX', 'ARKK']
ev3 = []
for t in ets:
    s = px[t].dropna()
    if len(s) < 300: continue
    rr = s.pct_change(21) * 100
    g20 = (s.shift(-20) / s - 1) * 100; g60 = (s.shift(-60) / s - 1) * 100
    last = None
    for d in rr[rr >= 20].index:
        if d >= ASOF - pd.Timedelta(days=1): continue
        if last is None or (d - last).days > 60:
            if not pd.isna(g20.get(d)):
                ev3.append(dict(t=t, date=str(d.date()), r21=r2(rr[d]), f20=r2(g20[d]), f60=r2(g60.get(d))))
            last = d
E3 = pd.DataFrame(ev3)
# 金融危機・コロナ後の戻り(2009/2020前半)を除く
ex = E3[~E3.date.str[:4].isin(['2009']) & ~E3.date.str[:7].isin(['2020-04', '2020-05', '2020-06'])]
out['cyber'] = dict(stocks=cy, cibr_r21_pct=r2(pct), cibr_start=str(c.index[0].date()),
    cibr_prior=[dict(date=str(d.date()), r21=r2(r21[d]), f20=r2(f20.get(d)), f60=r2(f60.get(d))) for d in r21[r21 >= 15].index if d < ASOF][:60],
    ev_n=int(len(E3)), ev_f20_median=r2(E3.f20.median()), ev_f20_up=int((E3.f20 > 0).sum()),
    ev_f60_median=r2(E3.f60.dropna().median()), ev_f60_up=int((E3.f60.dropna() > 0).sum()), ev_f60_n=int(E3.f60.notna().sum()),
    ex_n=int(len(ex)), ex_f20_median=r2(ex.f20.median()), ex_f20_up=int((ex.f20 > 0).sum()),
    ex_f60_median=r2(ex.f60.dropna().median()), ex_f60_up=int((ex.f60.dropna() > 0).sum()), ex_f60_n=int(ex.f60.notna().sum()),
    events=ev3)
# CIBR の初回の21日+20%イベント
# ---------- 4. 年間の負けセクターの1月 ----------
secs = ['XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY']
rows4 = []
for y in range(2000, 2026):
    yend_prev = px.index[px.index.year == y - 1][-1] if y > 2000 else px.index[px.index.year == 1999][-1] if (px.index.year == 1999).any() else None
    if yend_prev is None: continue
    decd = px.index[(px.index.year == y) & (px.index.month == 12)]
    t0 = decd[decd.day <= 23][-1]
    jan = px.index[(px.index.year == y + 1) & (px.index.month == 1)]
    t1 = jan[-1]
    ytd = {s: (px[s].asof(t0) / px[s].asof(yend_prev) - 1) * 100 for s in secs}
    fwd = {s: (px[s].asof(t1) / px[s].asof(t0) - 1) * 100 for s in secs}
    order = sorted(secs, key=lambda s: ytd[s])
    lo, hi = order[:3], order[-3:]
    rows4.append(dict(year=y, losers=lo, winners=hi, lo_fwd=np.mean([fwd[s] for s in lo]), hi_fwd=np.mean([fwd[s] for s in hi]),
                      worst=order[0], worst_fwd=fwd[order[0]], best=order[-1], best_fwd=fwd[order[-1]]))
R4 = pd.DataFrame(rows4); R4['spread'] = R4.lo_fwd - R4.hi_fwd
ytd26 = {s: r2(ret(s, pd.Timestamp('2025-12-31'), ASOF)) for s in secs + ['XLC', 'XLRE', 'IGV', 'SMH', 'CIBR', 'IWM', 'RSP', 'SPY', 'BTC-USD', 'GLD']}
out['tax_loss'] = dict(n=int(len(R4)), lo_beats=int((R4.spread > 0).sum()), spread_median=r2(R4.spread.median()),
    spread_mean=r2(R4.spread.mean()), last10_lo_beats=int((R4.tail(10).spread > 0).sum()), last10_spread_median=r2(R4.tail(10).spread.median()),
    worst_beats_best=int((R4.worst_fwd > R4.best_fwd).sum()), ytd26=ytd26,
    rows=[dict(year=int(r.year), losers=r.losers, winners=r.winners, lo=r2(r.lo_fwd), hi=r2(r.hi_fwd), spread=r2(r.spread)) for r in R4.itertuples()])
# S&P500採用銘柄(2024年・2025年): 12/23時点で年初来の下位10%と上位10%の、1月末までの騰落
P = pd.read_parquet('daily-review/data/prices.parquet'); P['date'] = pd.to_datetime(P['date'])
pa = P.pivot_table(index='date', columns='ticker', values='adj_close').sort_index()
cs = []
for y in [2024, 2025]:
    y0 = pa.index[pa.index.year == y - 1][-1]
    t0 = pa.index[(pa.index.year == y) & (pa.index.month == 12) & (pa.index.day <= 23)][-1]
    t1 = pa.index[(pa.index.year == y + 1) & (pa.index.month == 1)][-1]
    yt = (pa.loc[t0] / pa.loc[y0] - 1).dropna(); fw = (pa.loc[t1] / pa.loc[t0] - 1).reindex(yt.index).dropna(); yt = yt[fw.index]
    q = yt.quantile([0.1, 0.9])
    cs.append(dict(year=y, n=int(len(yt)), lo_fwd=r2(fw[yt <= q[0.1]].median() * 100), hi_fwd=r2(fw[yt >= q[0.9]].median() * 100),
                   all_fwd=r2(fw.median() * 100)))
y0 = pa.index[pa.index.year == 2025][-1]; tl = pa.index[-1]
yt26 = (pa.loc[tl] / pa.loc[y0] - 1).dropna() * 100
out['tax_loss']['sp500'] = cs
out['tax_loss']['sp500_2026_worst'] = [dict(t=k, ytd=r2(v)) for k, v in yt26.nsmallest(12).items()]
out['tax_loss']['sp500_2026_asof'] = str(tl.date())
out['tax_loss']['sp500_2026_ndown'] = int((yt26 < 0).sum()); out['tax_loss']['sp500_2026_n'] = int(len(yt26))
out['tax_loss']['sp500_2026_ndown20'] = int((yt26 <= -20).sum())

json.dump(out, open('insights/data/analysis/2026-12-25.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: (v if k != 'santa' else {kk: vv for kk, vv in v.items() if kk != 'table'}) for k, v in out.items() if k not in ('cyber',)}, ensure_ascii=False, default=str)[:7000])
print(json.dumps({k: v for k, v in out['cyber'].items() if k not in ('events', 'cibr_prior')}, ensure_ascii=False))
