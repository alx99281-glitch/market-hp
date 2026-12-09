"""分析の視点 2026-12-10 号の検証 (12/9 NY引けまで)"""
import json, numpy as np, pandas as pd
D='/tmp/market-data/'
d=pd.read_parquet(D+'daily.parquet'); p=d.pivot(index='date',columns='ticker',values='close').sort_index()
vol=d.pivot(index='date',columns='ticker',values='volume').sort_index()
f=pd.read_parquet(D+'fred.parquet'); fr=f.pivot(index='date',columns='series',values='value').sort_index()
fund=json.load(open(D+'fundamentals.json'))
r=p.pct_change(fill_method=None)*100
T=pd.Timestamp('2026-12-09'); out={}
def fwd(s,dt,n):
    i=s.index.get_loc(dt); 
    return None if i+n>=len(s) else round((s.iloc[i+n]/s.iloc[i]-1)*100,2)
def sep(dates,gap):
    o=[];last=None
    for x in dates:
        if last is None or (x-last).days>=gap: o.append(x); last=x
    return o
# 1 Micron
mu=p['MU'].dropna(); hi=mu.rolling(252,min_periods=200).max(); dd=(mu/hi-1)*100
peers=['SNDK','WDC','STX']
c1={'mu_1d':round(r.loc[T,'MU'],2),'peers_1d':{k:round(r.loc[T,k],2) for k in peers},
    'peers_avg':round(r.loc[T,peers].mean(),2),'mu_excess':round(r.loc[T,'MU']-r.loc[T,peers].mean(),2),
    'mu_dd_from_1y_high':round(dd.loc[T],2),'mu_close':round(mu.loc[T],2),
    'mu_vol_ratio20':round(vol['MU'].loc[T]/vol['MU'].loc[:T].iloc[-21:-1].mean(),2),
    'mu_3d':round((mu.loc[T]/mu.shift(3).loc[T]-1)*100,2),'sox_1d':round(r.loc[T,'^SOX'],2)}
mc=fund.get('MU',{}).get('marketCap'); c1['mu_mktcap_bn']=round(mc/1e9,1) if mc else None
if mc: c1['buyback_35_16bn_pct_mcap']=round(35.16e9/mc*100,2)
c1['mu_adv20_usd_bn']=round((vol['MU']*p['MU']).loc[:T].iloc[-21:-1].mean()/1e9,2)
ev=[x for x in r.index[(r['MU']>=10)&(dd<=-35)] if x<T]; ev=sep(ev,20)
rows=[(str(x.date()),round(r.loc[x,'MU'],2),fwd(mu,x,20),fwd(mu,x,60)) for x in ev]
f20=[x[2] for x in rows if x[2] is not None]; f60=[x[3] for x in rows if x[3] is not None]
c1['hist_mu_10pct_day_in_35dd']={'n':len(rows),'rows':rows,'f20_up':sum(v>0 for v in f20),'f20_n':len(f20),'f20_med':float(np.median(f20)) if f20 else None,'f60_up':sum(v>0 for v in f60),'f60_n':len(f60),'f60_med':float(np.median(f60)) if f60 else None}
out['micron_buyback']=c1
# 2 software whipsaw
g=r['IGV']-r['^SOX']
c2={'igv_sox_1209':round(g.loc[T],2),'igv_sox_1208':round(g.loc[pd.Timestamp('2026-12-08')],2),
    'moves':{k:round(r.loc[T,k],2) for k in ['IGV','CIBR','MSFT','NET','CRWD','PANW','ORCL','NVDA','AMD','AVGO']},
    'msft_2d':round((p['MSFT'].loc[T]/p['MSFT'].shift(2).loc[T]-1)*100,2)}
prev=g.shift(1); m=(prev>=4)&(g<=-4); ev=[x for x in g.index[m] if x<T]
c2['whipsaw_n']=len(ev); c2['whipsaw_2026']=sum(x.year==2026 for x in ev); c2['whipsaw_dates']=[str(x.date()) for x in ev[-8:]]
allp=[x for x in g.index[prev>=4] if x<T]
c2['after_big_igv_win_next_day']={'n':len(allp),'next_neg_gap':int(sum(g.loc[x]<0 for x in allp)),'next_le_-4':len(ev)}
ms=r['MSFT']; m2=(ms.shift(1)>=3.5)&(ms<=-3.5); c2['msft_up3.5_then_down3.5']=[str(x.date()) for x in ms.index[m2]]
cib=p['CIBR'].dropna(); c2['cibr_from_high']=round((cib.loc[T]/cib.loc[:T].max()-1)*100,2)
out['software_whipsaw']=c2
# 3 curve: hike + bull flattening
s=fr['T10Y2Y'].dropna(); c3={'t10y2y_last':(str(s.index[-1].date()),float(s.iloc[-1])),'t10y2y_1m_chg_bp':round((s.iloc[-1]-s.iloc[-22])*100,1)}
prior=s[s<=s.iloc[-1]]; prior=prior[prior.index<s.index[-1]]; c3['last_time_at_or_below']=str(prior.index[-1].date()) if len(prior) else None
tnx=p["^TNX"].dropna(); fvx=p["^FVX"].dropna(); irx=p["^IRX"].dropna()
c3['tnx']=[round(tnx.loc[T],3),round((tnx.loc[T]-tnx.shift(1).loc[T])*100,1)]
c3['fvx']=[round(fvx.loc[T],3),round((fvx.loc[T]-fvx.shift(1).loc[T])*100,1)]
c3['irx']=[round(irx.loc[T],3),round((irx.loc[T]-irx.shift(1).loc[T])*100,1)]
c3['tyx']=[round(p['^TYX'].loc[T],3),round((p['^TYX'].loc[T]-p['^TYX'].shift(1).loc[T])*100,1)]
# episodes: 10y-3m (from yahoo) compress >=20bp in 21d while 3m up >=15bp in 63d
sp=(tnx-irx).dropna(); irx=irx.reindex(sp.index); chg21=(sp-sp.shift(21))*100; irx63=(irx-irx.shift(63))*100
c3['tnx_irx_spread']=round(sp.loc[T]*100,1); c3['tnx_irx_21d_bp']=round(chg21.loc[T],1); c3['irx_63d_bp']=round(irx63.loc[T],1)
m=((chg21<=-20)&(irx63>=15)).reindex(sp.index).fillna(False); ev=sep([x for x in sp.index[m.values] if x<T],60)
gs=p['^GSPC'].dropna(); rows=[]
for x in ev:
    xx=gs.index[gs.index>=x][0]; rows.append((str(x.date()),fwd(gs,xx,20),fwd(gs,xx,60)))
f60=[v[2] for v in rows if v[2] is not None]
c3['hist_flatten_while_tightening']={'n':len(rows),'rows':rows,'f60_up':sum(v>0 for v in f60),'f60_n':len(f60),'f60_med':float(np.median(f60)) if f60 else None}
c3['dxy_1d']=round(r.loc[T,'DX-Y.NYB'],2); c3['gold_1d']=round(r.loc[T,'GC=F'],2); c3['silver_1d']=round(r.loc[T,'SI=F'],2)
c3['kre_1d']=round(r.loc[T,'KRE'],2); c3['xlf_1d']=round(r.loc[T,'XLF'],2)
out['curve']=c3
# 4 event passage: vol
v=p[['^VIX','^VIX9D','^VIX3M','^MOVE','^VVIX','^SKEW']]
c4={k:[round(v.loc[T,k],2),round(r.loc[T,k],2)] for k in v.columns}
ratio=(p['^VIX9D']/p['^VIX']).dropna(); c4['vix9d_vix']={str(x.date()):round(ratio.loc[x],3) for x in ratio.index[-4:]}
c4['vix_vix3m']=round(p['^VIX'].loc[T]/p['^VIX3M'].loc[T],3)
c4['moves']={k:round(r.loc[T,k],2) for k in ['^GSPC','^NDX','^SOX','RSP','^RUT','NVDA','AVGO','MU','AMD','SMH']}
# history: VIX -5% or more with SPX abs<0.25%
m=(r['^VIX']<=-5)&(r['^GSPC'].abs()<0.25); ev=[x for x in r.index[m] if x<T]
c4['vix_drop_flat_spx']={'n':len(ev),'n_2026':sum(x.year==2026 for x in ev)}
ev2=sep(ev,20); f20=[fwd(gs,x,20) for x in ev2]; f20=[x for x in f20 if x is not None]
c4['vix_drop_flat_spx']['f20_up']=sum(x>0 for x in f20); c4['vix_drop_flat_spx']['f20_n']=len(f20); c4['vix_drop_flat_spx']['f20_med']=float(np.median(f20))
c4['nvda_3d']=round((p['NVDA'].loc[T]/p['NVDA'].shift(3).loc[T]-1)*100,2)
c4['nvda_since_1111']=round((p['NVDA'].loc[T]/p['NVDA'].loc[pd.Timestamp('2026-11-11')]-1)*100,2)
c4['sox_3d']=round((p['^SOX'].loc[T]/p['^SOX'].shift(3).loc[T]-1)*100,2)
out['event_passage']=c4
# bitcoin
c5={'btc':[round(p['BTC-USD'].loc[T],0),round(r.loc[T,'BTC-USD'],2)],'mstr':round(r.loc[T,'MSTR'],2),'ibit':round(r.loc[T,'IBIT'],2)}
out['crypto']=c5
json.dump(out,open('insights/data/analysis/2026-12-10.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(out,ensure_ascii=False,indent=1,default=str))
# 追加: 営業日ベースの3日変化(暗号資産の週末行を除く)
eq=p[['NVDA','^SOX','AVGO','MU']].dropna()
out['event_passage']['nvda_3d']=round((eq['NVDA'].iloc[-1]/eq['NVDA'].iloc[-4]-1)*100,2)
out['event_passage']['sox_3d']=round((eq['^SOX'].iloc[-1]/eq['^SOX'].iloc[-4]-1)*100,2)
out['event_passage']['avgo_close']=round(eq['AVGO'].iloc[-1],2)
out['micron_buyback']['mu_3d']=round((eq['MU'].iloc[-1]/eq['MU'].iloc[-4]-1)*100,2)
json.dump(out,open('insights/data/analysis/2026-12-10.json','w'),ensure_ascii=False,indent=1,default=str)
print(out['event_passage']['nvda_3d'],out['event_passage']['sox_3d'],out['event_passage']['avgo_close'],out['micron_buyback']['mu_3d'])
