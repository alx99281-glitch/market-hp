"""2026-12-08号の分析(対象: 2026-12-07の米国市場)"""
import json, numpy as np, pandas as pd
D = "/tmp/market-data/"
d = pd.read_parquet(D + "daily.parquet")
p = d.pivot(index="date", columns="ticker", values="close").sort_index()
p = p.loc[:"2026-12-07"]
p = p[p["SPY"].notna()]  # 米国の営業日のみ(暗号資産の週末行を除く)
T, F = pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-04")
out = {}
def ret(t, a=F, b=T): return round((p.at[b, t] / p.at[a, t] - 1) * 100, 2)

# 1. NVDA 2日下落とSOX比
n = p["NVDA"].dropna(); s = p["^SOX"].dropna()
r1 = n.pct_change()*100; r2 = (n / n.shift(2) - 1) * 100
rel2 = r2 - (s / s.shift(2) - 1).reindex(n.index) * 100
two = round(r2.loc[T], 2); rel_now = round(rel2.loc[T], 2)
fwd20 = (n.shift(-20) / n - 1) * 100
ev = r2[(r2 <= two + 0.0001)].index
# 重複除外(10日以内)
evs = []
for x in ev:
    if x == T: continue
    if not evs or (x - evs[-1]).days > 14: evs.append(x)
f = fwd20.reindex(evs).dropna()
out["nvda"] = dict(ret_1d=round(r1.loc[T], 2), ret_2d=two, rel_sox_2d=rel_now,
    sox_2d=round(((s.loc[T]/s.loc[F])*(s.loc[F]/s.shift(1).loc[F])-1)*100, 2),
    n_events=len(evs), events=[str(x.date()) for x in evs][-8:], n_fwd=len(f),
    fwd20_up=int((f > 0).sum()), fwd20_median=round(f.median(), 2),
    events_since2015=[str(x.date()) for x in evs if x.year >= 2015],
    from_high=round((n.loc[T] / n.loc[:T].max() - 1) * 100, 2), high_date=str(n.loc[:T].idxmax().date()))
rel = (r2 - (s/s.shift(2)-1).reindex(n.index)*100).dropna()
out["nvda"]["rel_sox_2d_pctile"] = round((rel < rel_now).mean() * 100, 1)

# 2. 支払う側(プラットフォーム)と受け取る側(メモリ・AIインフラ)
pay = ["META", "MSFT", "GOOGL", "AMZN", "AAPL"]
mem = ["SNDK", "MU", "STX", "WDC"]
infra = ["NVDA", "AMD", "AVGO", "ARM", "DELL", "ORCL", "CRWV", "NBIS"]
r = p.pct_change() * 100
out["groups"] = {k: {t: round(r.at[T, t], 2) for t in g} for k, g in
                 [("pay", pay), ("mem", mem), ("infra", infra)]}
for k, g in [("pay", pay), ("mem", mem), ("infra", infra)]:
    out["groups"][k + "_avg"] = round(r.loc[T, g].mean(), 2)
# 歴史: 5プラットフォーム平均 > 0 かつ MU,WDC,STX 平均 <= -5%
memh = ["MU", "WDC", "STX"]
pa = r[pay].mean(axis=1, skipna=False); ma = r[memh].mean(axis=1, skipna=False)
cond = (pa > 0) & (ma <= ma.loc[T] + 0.0001)
ev2 = [x for x in cond[cond].index if x != T]
smh = p["SMH"].dropna(); f2 = ((smh.shift(-20) / smh - 1) * 100).reindex(ev2).dropna()
memf = (p[memh].shift(-20) / p[memh] - 1).mean(axis=1) * 100
f2m = memf.reindex(ev2).dropna()
out["groups"]["mem3_avg"] = round(ma.loc[T], 2); out["groups"]["pay_avg_check"] = round(pa.loc[T], 2)
out["groups"]["hist"] = dict(n=len(ev2), dates=[str(x.date()) for x in ev2], first_valid=str(pa.dropna().index[0].date()),
    smh_fwd20_up=int((f2 > 0).sum()), smh_fwd20_n=len(f2), smh_fwd20_med=round(f2.median(), 2) if len(f2) else None,
    mem_fwd20_up=int((f2m > 0).sum()), mem_fwd20_med=round(f2m.median(), 2) if len(f2m) else None)
# 1か月
out["groups"]["m21"] = {t: round((p.at[T, t] / p[t].dropna().loc[:T].iloc[-22] - 1) * 100, 2) for t in pay + mem + ["SMH"]}
# 前号フォロー(ANT)
out["ant"] = dict(ret_1d=round(r.at[T, "ANT"], 2), ret_2d=ret("ANT", p.index[p.index < F][-1]) if not np.isnan(p["ANT"].loc[p.index < F].iloc[-1]) else None,
                  googl_2d=None)
pv = p.index[p.index < F][-1]
out["ant"]["ant_2d"] = round((p.at[T,"ANT"]/p.at[pv,"ANT"]-1)*100,2)
out["ant"]["googl_2d"] = round((p.at[T,"GOOGL"]/p.at[pv,"GOOGL"]-1)*100,2)
out["ant"]["amzn_2d"] = round((p.at[T,"AMZN"]/p.at[pv,"AMZN"]-1)*100,2)
oai = ["ORCL","CRWV","NBIS","ARM","AMD","AVGO","NVDA","DELL","MSFT"]
out["ant"]["openai9_1d"] = round(r.loc[T, oai].mean(), 2)
out["ant"]["openai9_2d"] = round(((p.loc[T, oai]/p.loc[pv, oai])-1).mean()*100, 2)
out["ant"]["crwd"] = round(r.at[T,"CRWD"],2); out["ant"]["net"] = round(r.at[T,"NET"],2); out["ant"]["panw"]=round(r.at[T,"PANW"],2)

# 3. VIX期間構造(FOMC前)
v = p[["^VIX9D", "^VIX", "^VIX3M"]].dropna()
r9 = v["^VIX9D"] / v["^VIX"]; r3 = v["^VIX"] / v["^VIX3M"]
out["vix"] = dict(vix9d=round(v.at[T, "^VIX9D"], 2), vix=round(v.at[T, "^VIX"], 2), vix3m=round(v.at[T, "^VIX3M"], 2),
    r9=round(r9.loc[T], 3), r3=round(r3.loc[T], 3), r9_prev=round(r9.loc[F], 3),
    r9_pctile=round((r9 < r9.loc[T]).mean() * 100, 1), since=str(v.index[0].date()),
    spx_1d=ret("^GSPC"), spx_2d=round((p.at[T,"^GSPC"]/p.at[pv,"^GSPC"]-1)*100,2))
# 過去: VIX9D/VIX>=今回 かつ VIX/VIX3M<1 の日、S&P5日後・20日後
spx = p["^GSPC"].dropna()
f5 = (spx.shift(-5) / spx - 1) * 100; f20 = (spx.shift(-20) / spx - 1) * 100
c = (r9 >= r9.loc[T]) & (r3 < 1)
ev3 = [x for x in c[c].index if x != T]
evd = []
for x in ev3:
    if not evd or (x - evd[-1]).days > 10: evd.append(x)
a5 = f5.reindex(evd).dropna(); a20 = f20.reindex(evd).dropna()
out["vix"]["hist"] = dict(n_days=len(ev3), n_episodes=len(evd), f5_up=int((a5>0).sum()), f5_n=len(a5), f5_med=round(a5.median(),2),
    f20_up=int((a20>0).sum()), f20_n=len(a20), f20_med=round(a20.median(),2),
    base_f20_up_pct=round((f20.dropna()>0).mean()*100,1), recent=[str(x.date()) for x in evd][-6:])
mv = p["^MOVE"].dropna()
out["vix"]["move"] = round(mv.loc[T], 2); out["vix"]["move_1d"] = round((mv.loc[T]/mv.loc[F]-1)*100, 2)

# 4. 東京への含意: NKD vs 日経終値、台湾・韓国
nk = p["^N225"].dropna()
out["tokyo"] = dict(nkd=float(p.at[T, "NKD=F"]), n225_last=round(float(nk.iloc[-1]), 2), n225_date=str(nk.index[-1].date()),
    nkd_vs_n225=round((p.at[T, "NKD=F"] / nk.iloc[-1] - 1) * 100, 2), ewt=ret("EWT"), ewy=ret("EWY"), ewj=ret("EWJ"),
    tsm=ret("TSM"), j8035=ret("8035.T"), j285A=ret("285A.T") if not np.isnan(p.at[T,"285A.T"]) else None)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
json.dump(out, open("insights/data/analysis/2026-12-08.json", "w"), ensure_ascii=False, indent=1, default=float)
