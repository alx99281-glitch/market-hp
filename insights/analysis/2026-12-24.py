"""分析の視点 2026-12-24 (対象: 2026-12-23 NY引け)
注意: 今回の取得では米国株・指数・ETFの 2026-12-22 の行が欠けていた。
12/23の1日騰落は、前号(2026-12-23号)が12/22の取得データで記録した終値を補って計算する。
それ以外は 12/21→12/23 の2日騰落として扱う。
"""
import json, numpy as np, pandas as pd
D='/tmp/market-data/'
d=pd.read_parquet(D+'daily.parquet')
P=d.pivot(index='date',columns='ticker',values='close').sort_index()
fred=pd.read_parquet(D+'fred.parquet')
out={}
T=pd.Timestamp('2026-12-23'); T21=pd.Timestamp('2026-12-21')
# 12/22 close from previous edition (taken from 12/22 22:13 UTC data)
prev1222={'^GSPC':7318.07,'^NDX':27528.26,'^SOX':9662.64,'^VIX':17.35,'NVDA':134.93,'MRVL':161.53,'MU':773.92,'ANT':137.85,'^TNX':5.011,'^DJI':49781.23}
day={}
for t,v in prev1222.items():
    c=P.loc[T,t]
    day[t]=round((c-v)*100,1) if t=='^TNX' else round((c/v-1)*100,2)
day['^TNX_unit']='bp'
out['day_1223_vs_prev_edition']=day
two={}
for t in ['SPY','RSP','QQQ','SMH','SOXX','XLK','XLE','XLF','XLI','XLP','XLU','XLV','XLRE','XLB','XLC','XLY','IWM','FXI','KWEB','MCHI','ASHR','EWT','EWY','EWG','EWJ','ASML','TSM','AMD','ARM','NBIS','ORCL','META','AMZN','MSFT','GOOGL','AVGO','IBIT','MSTR','REMX','COPX','EEM','ACWI','^GDAXI','^STOXX50E','^FTSE']:
    s=P[t].dropna()
    if T in s.index and T21 in s.index: two[t]=round((s[T]/s[T21]-1)*100,2)
out['two_day_1221_1223']=two
# Tokyo / futures 1-day (rows exist)
for t in ['6857.T','8035.T','2330.TW','000660.KS','005930.KS','HG=F','CL=F','BZ=F','NG=F','GC=F','SI=F','PL=F','BTC-USD','NKD=F','JPY=X','KC=F']:
    s=P[t].dropna(); out.setdefault('one_day',{})[t]=round((s.iloc[-1]/s.iloc[-2]-1)*100,2)

# ---- 1. holiday vol: VIX around Dec 23 -> mid Jan
vix=P['^VIX'].dropna(); v9=P['^VIX9D'].dropna(); spx=P['^GSPC'].dropna()
rows=[]
for y in range(2000,2026):
    s=vix[(vix.index<=f'{y}-12-23')]
    if s.empty: continue
    d0=s.index[-1]; i=vix.index.get_loc(d0)
    if i+15>=len(vix): continue
    d10=vix.index[i+10]; d15=vix.index[i+15]
    rows.append(dict(year=y,date=str(d0.date()),vix=round(s.iloc[-1],2),vix_10d=round(vix.iloc[i+10],2),chg10=round(vix.iloc[i+10]-s.iloc[-1],2),
        max15=round(vix.iloc[i+1:i+16].max(),2),spx10=round((spx.loc[d10]/spx.loc[d0]-1)*100,2),
        ratio9=round(v9.loc[d0]/s.iloc[-1],3) if d0 in v9.index else None))
h=pd.DataFrame(rows)
out['holiday_vix']=dict(n=len(h),vix_up_10d=int((h.chg10>0).sum()),median_chg10=round(h.chg10.median(),2),
    median_max15_minus_start=round((h.max15-h.vix).median(),2),
    spx10_median=round(h.spx10.median(),2),spx10_up=int((h.spx10>0).sum()),
    low_vix=dict(cond='VIX<17', n=int((h.vix<17).sum()), vix_up=int(((h.vix<17)&(h.chg10>0)).sum()),
                 median_chg10=round(h[h.vix<17].chg10.median(),2), spx10_median=round(h[h.vix<17].spx10.median(),2)),
    recent=h.tail(8).to_dict('records'))
r9=(v9/vix).dropna()
cur=r9.iloc[-1]
out['vix9d_ratio']=dict(today=round(cur,3),pct_rank_since2011=round((r9<cur).mean()*100,1),n=len(r9),vix=float(vix.iloc[-1]),vix9d=float(v9.iloc[-1]),vix3m=float(P['^VIX3M'].dropna().iloc[-1]))
# after very low 9d ratio (<0.82), VIX 10d later
idx=r9[r9<0.82].index; ch=[]; last=None
for dd in idx:
    if last is not None and (vix.index.get_loc(dd)-vix.index.get_loc(last))<10: continue
    i=vix.index.get_loc(dd)
    if i+10<len(vix): ch.append(vix.iloc[i+10]/vix.iloc[i]-1); last=dd
ch=np.array(ch)*100
out['low_ratio_after']=dict(n=len(ch),vix10_median_pct=round(float(np.median(ch)),1),up=int((ch>0).sum()))
# core PCE yoy
x=fred[fred.series=='PCEPILFE'].set_index('date').value; yy=(x.pct_change(12)*100).dropna()
out['core_pce']=dict(latest=str(yy.index[-1].date()),yoy=round(yy.iloc[-1],2),prev=round(yy.iloc[-2],2),
    last_higher=str(yy[yy>=yy.iloc[-1]].index[-2].date()) if (yy>=yy.iloc[-1]).sum()>1 else None,
    six_months_ago=round(yy.iloc[-7],2))
# ---- 2. truce events
ev={'2025-05-12':'ジュネーブ合意(関税を90日間引き下げ)','2025-08-11':'休戦を90日延長','2025-10-30':'釜山の米中首脳会談','2026-09-23':'休戦を1/10まで2か月延長(報道日)'}
evr=[]
for dt,lab in ev.items():
    dt=pd.Timestamp(dt); row=dict(date=str(dt.date()),label=lab)
    for t in ['FXI','KWEB','HG=F','^SOX','SPY','REMX']:
        s=P[t].dropna()
        if dt not in s.index: row[t+'_1d']=None; continue
        i=s.index.get_loc(dt)
        row[t+'_1d']=round((s.iloc[i]/s.iloc[i-1]-1)*100,2)
        row[t+'_20d']=round((s.iloc[i+20]/s.iloc[i]-1)*100,2) if i+20<len(s) else None
    evr.append(row)
out['truce_events']=evr
# YTD
for t in ['FXI','KWEB','^SOX','SPY','REMX','HG=F','EWT','ASML','NVDA','ORCL','META','RSP']:
    s=P[t].dropna(); b=s[s.index<'2026-01-01'].iloc[-1]
    out.setdefault('ytd',{})[t]=round((s.iloc[-1]/b-1)*100,2)
# ---- 3. issuance: issuers since dates
def since(t,dt):
    s=P[t].dropna(); b=s[s.index<dt].iloc[-1]; return round((s.iloc[-1]/b-1)*100,2)
out['issuers']={'ORCL_ytd':since('ORCL','2026-01-01'),'META_since_1001':since('META','2026-10-01'),'SPY_since_1001':since('SPY','2026-10-01'),
  'SPY_ytd':since('SPY','2026-01-01'),'RSP_ytd':since('RSP','2026-01-01'),'ORCL_since_1001':since('ORCL','2026-10-01'),
  'hyperscaler_ytd':round(np.mean([since(t,'2026-01-01') for t in ['MSFT','GOOGL','AMZN','META','ORCL']]),2),
  'each_ytd':{t:since(t,'2026-01-01') for t in ['MSFT','GOOGL','AMZN','META','ORCL']},
  'ANT_since_ipo_first':None}
# S&P annual returns 2000-2025 for context: year after strong years
yr=spx.resample('YE').last().pct_change()*100
out['spx_annual']={str(k.year):round(v,2) for k,v in yr.dropna().items()}
# ---- 4. oil spike reversal
cl=P['CL=F'].dropna(); r5=cl.pct_change(5)*100; r1=cl.pct_change()*100
eps=[]; last=None
for dd in r5[r5>=10].index:
    if last is not None and cl.index.get_loc(dd)-cl.index.get_loc(last)<20: continue
    last=dd; i=cl.index.get_loc(dd)
    if i+20>=len(cl): continue
    nxt=r1.iloc[i+1]; f20=(cl.iloc[i+20]/cl.iloc[i]-1)*100
    eps.append(dict(date=str(dd.date()),r5=round(r5.iloc[i],2),next1=round(nxt,2),f20=round(f20,2)))
e=pd.DataFrame(eps)
out['oil_spike']=dict(n=len(e),next_le_m3=int((e.next1<=-3).sum()),f20_median=round(e.f20.median(),2),f20_down=int((e.f20<0).sum()),
   after_drop=dict(n=int((e.next1<=-3).sum()),f20_median=round(e[e.next1<=-3].f20.median(),2) if (e.next1<=-3).any() else None,
   f20_down=int((e[e.next1<=-3].f20<0).sum())),
   today=dict(r5_to_1222=round((cl.loc['2026-12-22']/cl.loc['2026-12-15']-1)*100,2),r1=round(r1.iloc[-1],2),
   brent_wti=round(P.loc[T,'BZ=F']-P.loc[T,'CL=F'],2),ovx=float(P['^OVX'].dropna().iloc[-1])),
   recent=e.tail(6).to_dict('records'))
json.dump(out,open('/home/user/market-hp/insights/data/analysis/2026-12-24.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(out,ensure_ascii=False,default=str)[:6000])

# 4b. measure from the drop day (next day <= -3%)
rows=[]; last=None
for dd in r5[r5>=10].index:
    if last is not None and cl.index.get_loc(dd)-cl.index.get_loc(last)<20: continue
    last=dd; i=cl.index.get_loc(dd)
    if i+21>=len(cl) or r1.iloc[i+1]>-3: continue
    rows.append(dict(date=str(dd.date()),r5=round(r5.iloc[i],1),drop=round(r1.iloc[i+1],1),
        f20_from_drop=round((cl.iloc[i+21]/cl.iloc[i+1]-1)*100,1),
        giveback=round((cl.iloc[i]-cl.iloc[i+1])/(cl.iloc[i]-cl.iloc[i-5])*100)))
g=pd.DataFrame(rows); crisis=g.date.str[:4].isin(['2008','2020'])
i=cl.index.get_loc(pd.Timestamp('2026-12-22'))
out['oil_drop_day']=dict(n=len(g),median=round(g.f20_from_drop.median(),1),down=int((g.f20_from_drop<0).sum()),
  ex_crisis=dict(n=int((~crisis).sum()),median=round(g[~crisis].f20_from_drop.median(),1),down=int((g[~crisis].f20_from_drop<0).sum())),
  today_giveback=round((cl.iloc[i]-cl.iloc[i+1])/(cl.iloc[i]-cl.iloc[i-5])*100),rows=rows)
json.dump(out,open('/home/user/market-hp/insights/data/analysis/2026-12-24.json','w'),ensure_ascii=False,indent=1,default=str)
print(out['oil_drop_day'])
