"""分析の視点 2026-12-01 号(対象: 2026-11-30 米国引け)。"""
import json, pandas as pd, numpy as np
D = pd.read_parquet('/tmp/market-data/daily.parquet'); D['date'] = pd.to_datetime(D.date)
P = D.pivot_table(index='date', columns='ticker', values='close', aggfunc='last')
V = D.pivot_table(index='date', columns='ticker', values='volume', aggfunc='last')
ASOF = pd.Timestamp('2026-11-30')
US = P['SPY'].dropna().index
P = P.loc[:ASOF]
def ret(t, idx=US):
    s = P[t].reindex(idx).ffill()
    return s.pct_change(fill_method=None) * 100
def fwd(t, n, idx=US):
    s = P[t].reindex(idx).ffill()
    return (s.shift(-n) / s - 1) * 100
out = {}

# 1. メガキャップ内の分散: GOOGL vs MSFT/AAPL
g, m, a = ret('GOOGL'), ret('MSFT'), ret('AAPL')
spread = (g - m).dropna()
last_sp = spread.iloc[-1]
big = spread[spread.abs() >= abs(last_sp)]
both = ((g >= 7) & (m < 0) & (a < 0)).dropna()
g7 = g[g >= 7].dropna()
f20 = fwd('GOOGL', 20)
prior = g7.index[g7.index < ASOF]
lo = P['GOOGL'].loc['2025-11-30':].min(); lo_d = P['GOOGL'].loc['2025-11-30':].idxmin()
hi = P['GOOGL'].loc['2026-01-01':].max(); hi_d = P['GOOGL'].loc['2026-01-01':].idxmax()
hs = {t: round(ret(t).loc[ASOF], 2) for t in ['GOOGL','MSFT','AAPL','AMZN','META','NVDA','ORCL','AVGO' if 'AVGO' in P else 'NVDA']}
hs_vol = {t: round(V[t].loc[ASOF] / V[t].loc[:ASOF].iloc[-21:-1].mean(), 2) for t in ['GOOGL','MSFT','AAPL','AMZN','META']}
out['megacap'] = dict(
    day=hs, vol_vs_20d=hs_vol, googl_msft_spread=round(last_sp, 2),
    n_spread_ge=int(len(big)), spread_ge_dates=[str(x.date()) for x in big.index[-6:]],
    n_googl_ge7=int(len(g7)), googl7_since=str(g7.index[0].date()),
    googl7_fwd20_median=round(float(f20.reindex(prior).dropna().median()), 2),
    googl7_fwd20_up=int((f20.reindex(prior).dropna() > 0).sum()), googl7_fwd20_n=int(f20.reindex(prior).dropna().shape[0]),
    n_googl7_msft_aapl_down=int(both.sum()), dates_googl7_msft_aapl_down=[str(x.date()) for x in both[both].index],
    googl_low=[str(lo_d.date()), round(lo, 2)], googl_high_2026=[str(hi_d.date()), round(hi, 2)],
    googl_from_low=round((P['GOOGL'].loc[ASOF] / lo - 1) * 100, 2), googl_from_high=round((P['GOOGL'].loc[ASOF] / hi - 1) * 100, 2),
    googl_ytd=round((P['GOOGL'].loc[ASOF] / P['GOOGL'].loc[:'2025-12-31'].iloc[-1] - 1) * 100, 2),
)

# 2. メモリ・ストレージ(受け取る側) vs 買い手(払う側)
mem = ['MU','WDC','STX','000660.KS','005930.KS','285A.T']
buy = ['DELL','HPQ','AAPL']
rows = {}
for t in mem + buy:
    s = P[t].dropna()
    hi_ = s.loc['2026-09-01':].max(); hid = s.loc['2026-09-01':].idxmax()
    lo_ = s.loc[hid:].min(); lod = s.loc[hid:].idxmin()
    rows[t] = dict(d1=round((s.iloc[-1]/s.iloc[-2]-1)*100,2), last_date=str(s.index[-1].date()),
                   hi=str(hid.date()), lo=str(lod.date()), dd=round((lo_/hi_-1)*100,1),
                   retrace=round((s.iloc[-1]-lo_)/(hi_-lo_)*100,1) if hi_>lo_ else None,
                   from_lo=round((s.iloc[-1]/lo_-1)*100,1))
mu, hpq, dell = ret('MU'), ret('HPQ'), ret('DELL')
c60 = mu.rolling(60).corr(hpq); c60d = mu.rolling(60).corr(dell)
cs = pd.concat([mu, hpq, dell], axis=1).dropna()
yr1 = cs.loc['2025-12-01':]; yr0 = cs.loc['2023-12-01':'2025-11-30']
opp = ((mu >= 5) & (hpq <= -3)).dropna()
out['memory'] = dict(rows=rows,
    corr60_mu_hpq=round(float(c60.loc[ASOF]),2), corr60_mu_dell=round(float(c60d.loc[ASOF]),2),
    corr_mu_hpq_last12m=round(float(yr1.iloc[:,0].corr(yr1.iloc[:,1])),2), corr_mu_hpq_prev2y=round(float(yr0.iloc[:,0].corr(yr0.iloc[:,1])),2),
    corr_mu_dell_last12m=round(float(yr1.iloc[:,0].corr(yr1.iloc[:,2])),2), corr_mu_dell_prev2y=round(float(yr0.iloc[:,0].corr(yr0.iloc[:,2])),2),
    n_mu5_hpq_m3=int(opp.sum()), n_mu5=int((mu>=5).sum()), first_mu=str(mu.dropna().index[0].date()),
    dates_mu5_hpq_m3=[str(x.date()) for x in opp[opp].index][-8:],
    mu5_hpq_mean=round(float(hpq[mu>=5].mean()),2), mu5_hpq_up=int((hpq[mu>=5]>0).sum()))

# 3. 指数は上げ、等加重とディフェンシブは下げ
spy, rsp, xlp = ret('SPY'), ret('RSP'), ret('XLP')
idx = rsp.dropna().index
cond = ((spy >= 0.5) & (rsp < 0)).reindex(idx).fillna(False)
cond2 = cond & (xlp <= -1.5).reindex(idx).fillna(False)
f5, f20s = fwd('SPY', 5), fwd('SPY', 20)
f20r = fwd('RSP', 20)
pr = cond[cond].index[cond[cond].index < ASOF]
pr = pr[pr <= US[-21]]
gap = (spy - rsp).reindex(idx)
yr = cond[cond]
out['breadth'] = dict(spy=round(spy.loc[ASOF],2), rsp=round(rsp.loc[ASOF],2), xlp=round(xlp.loc[ASOF],2),
    sectors={t: round(ret(t).loc[ASOF],2) for t in ['XLK','XLC','XLY','XLI','XLE','XLF','XLV','XLU','XLRE','XLB','XLP','ITB','XRT','KRE','IWM']},
    n_cond=int(cond.sum()), since=str(idx[0].date()), n_cond2=int(cond2.sum()), dates_cond2=[str(x.date()) for x in cond2[cond2].index],
    recent=[str(x.date()) for x in yr.index[-8:]], n_2026=int(cond.loc['2026'].sum()),
    by_year={str(k): int(v) for k, v in cond.groupby(cond.index.year).sum().items() if v > 0},
    fwd20_spy_median=round(float(f20s.reindex(pr).median()),2), fwd20_spy_up=int((f20s.reindex(pr)>0).sum()), fwd20_n=int(len(pr)),
    fwd20_rsp_median=round(float(f20r.reindex(pr).median()),2),
    all_fwd20_spy_median=round(float(f20s.reindex(idx).dropna().median()),2),
    all_fwd20_up_pct=round(float((f20s.reindex(idx).dropna()>0).mean()*100),1),
    gap_pct_rank=round(float((gap.dropna() <= gap.loc[ASOF]).mean()*100),1), gap=round(float(gap.loc[ASOF]),2))

# 4. 金利: 利上げ織り込みと曲線
tnx, fvx, irx = P['^TNX'].dropna(), P['^FVX'].dropna(), P['^IRX'].dropna()
F = pd.read_parquet('/tmp/market-data/fred.parquet'); F['date'] = pd.to_datetime(F.date)
fr = F.pivot_table(index='date', columns='series', values='value')
dgs2 = fr['DGS2'].dropna() if 'DGS2' in fr else None
curve = (tnx - fvx).dropna()
c_chg_1m = curve.iloc[-1] - curve.loc[:ASOF - pd.Timedelta(days=30)].iloc[-1]
out['rates'] = dict(tnx=[round(tnx.iloc[-2],3), round(tnx.iloc[-1],3)], fvx=[round(fvx.iloc[-2],3), round(fvx.iloc[-1],3)], irx=[round(irx.iloc[-2],3), round(irx.iloc[-1],3)],
    t10_minus_5=round(float(curve.iloc[-1])*100,1), t10_5_1m_chg_bp=round(float(c_chg_1m)*100,1),
    t10_5_pctile_since2000=round(float((curve <= curve.iloc[-1]).mean()*100),1),
    tnx_1m_bp=round(float(tnx.iloc[-1]-tnx.loc[:ASOF-pd.Timedelta(days=30)].iloc[-1])*100,1),
    fvx_1m_bp=round(float(fvx.iloc[-1]-fvx.loc[:ASOF-pd.Timedelta(days=30)].iloc[-1])*100,1),
    irx_1m_bp=round(float(irx.iloc[-1]-irx.loc[:ASOF-pd.Timedelta(days=30)].iloc[-1])*100,1),
    dgs2_last=[str(dgs2.index[-1].date()), float(dgs2.iloc[-1])] if dgs2 is not None else None,
    dgs2_1m_bp=round(float(dgs2.iloc[-1]-dgs2.loc[:dgs2.index[-1]-pd.Timedelta(days=30)].iloc[-1])*100,1) if dgs2 is not None else None,
    dxy=[round(P['DX-Y.NYB'].dropna().iloc[-2],3), round(P['DX-Y.NYB'].dropna().iloc[-1],3)],
    usdjpy=round(P['JPY=X'].dropna().iloc[-1],2), usdjpy_d=round(ret('JPY=X', P['JPY=X'].dropna().index).iloc[-1],2))
# 過去の利上げ開始(2004-06-30, 2015-12-16, 2022-03-16): 決定20営業日前から決定後60営業日のS&P500とQQQ
eps = {}
for dt in ['2004-06-30','2015-12-16','2022-03-16']:
    t0 = US[US.get_indexer([pd.Timestamp(dt)], method='bfill')[0]]
    i = US.get_loc(t0)
    s = P['SPY'].reindex(US).ffill(); q = P['QQQ'].reindex(US).ffill(); tn = P['^TNX'].reindex(US).ffill(); fv = P['^FVX'].reindex(US).ffill()
    eps[dt] = dict(spy_pre20=round((s.iloc[i]/s.iloc[i-20]-1)*100,2), spy_post20=round((s.iloc[i+20]/s.iloc[i]-1)*100,2), spy_post60=round((s.iloc[i+60]/s.iloc[i]-1)*100,2),
                   qqq_post60=round((q.iloc[i+60]/q.iloc[i]-1)*100,2),
                   curve_10_5_change_post60_bp=round(((tn.iloc[i+60]-fv.iloc[i+60])-(tn.iloc[i]-fv.iloc[i]))*100,1))
out['rates']['hike_starts'] = eps
spy = P['SPY'].reindex(US).ffill()
out['rates']['spy_20d_to_now'] = round((spy.iloc[-1]/spy.iloc[-21]-1)*100,2)

# 5. MSCI入れ替えの日: ANT と MSTR の出来高
for t in ['ANT','MSTR','IBIT']:
    v = V[t].dropna(); s = P[t].dropna()
    out.setdefault('msci', {})[t] = dict(close=round(float(s.iloc[-1]),2), d1=round((s.iloc[-1]/s.iloc[-2]-1)*100,2),
        vol=int(v.iloc[-1]), vol_vs_prev5=round(float(v.iloc[-1]/v.iloc[-6:-1].mean()),2),
        n_days=int(len(s)), first=str(s.index[0].date()), first_close=round(float(s.iloc[0]),2), min_close=round(float(s.min()),2), max_close=round(float(s.max()),2))
out['msci']['ANT_series'] = [[str(i.date()), round(float(x),2), int(V['ANT'].loc[i])] for i, x in P['ANT'].dropna().items()]

# データ確認: 限月交代・誤値
out['data_check'] = dict(
    BZF=[[str(i.date()), round(float(x),2)] for i, x in P['BZ=F'].dropna().iloc[-4:].items()],
    IDR=[[str(i.date()), round(float(x),1)] for i, x in P['IDR=X'].dropna().iloc[-5:].items()],
    HEF=[[str(i.date()), round(float(x),3)] for i, x in P['HE=F'].dropna().iloc[-4:].items()])

json.dump(out, open('insights/data/analysis/2026-12-01.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=0, default=float)[:9000])

# 追加: 「メモリ+5%・HPQ-3%」の時期の偏りと、指数上げ・等加重下げの日の月末比率
opp_d = opp[opp].index
out['memory']['n_mu5_hpq_m3_since_2025_12'] = int((opp_d >= '2025-12-01').sum())
out['memory']['n_mu5_since_2025_12'] = int(((mu >= 5) & (mu.index >= '2025-12-01')).sum())
me = pd.Series(US, index=US).groupby([US.year, US.month]).max().values
cd = cond[cond].index
out['breadth']['n_cond_month_end'] = int(sum(d in set(me) for d in cd))
out['breadth']['month_end_dates'] = [str(d.date()) for d in cd if d in set(me)]
out['breadth']['share_month_end_all_days_pct'] = round(len(me) / len(US) * 100, 1)
json.dump(out, open('insights/data/analysis/2026-12-01.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(out['memory']['n_mu5_hpq_m3_since_2025_12'], out['memory']['n_mu5_since_2025_12'], out['breadth']['n_cond_month_end'], out['breadth']['month_end_dates'], out['breadth']['share_month_end_all_days_pct'])
