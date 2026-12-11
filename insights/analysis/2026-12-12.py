"""分析の視点 2026-12-12 号(対象: 2026-12-11 米国取引日)"""
import json, numpy as np, pandas as pd
D='/tmp/market-data/'
d=pd.read_parquet(D+'daily.parquet'); p=d.pivot(index='date',columns='ticker',values='close').sort_index()
p.index=pd.to_datetime(p.index)
f=pd.read_parquet(D+'fred.parquet'); f['date']=pd.to_datetime(f['date']); fr=f.pivot(index='date',columns='series',values='value').sort_index()
T=pd.Timestamp('2026-12-11'); r=p.pct_change(fill_method=None)*100
out={}
def fwd(s,n): return (s.shift(-n)/s-1)*100
def chg(t,n=1): s=p[t].dropna(); return round((s.iloc[-1]/s.iloc[-1-n]-1)*100,2)
# A: oil plunge
wti=p['CL=F'].where(p['CL=F']>5); rw=wti.pct_change(fill_method=None)*100
tnx=p['^TNX'].diff()*100  # bp
spx=r['^GSPC']
A={}
A['today']={k:round(float(r[k].loc[T]),2) for k in ['CL=F','BZ=F','XLE','JETS','^GSPC','GC=F','^OVX']}
A['today']['tnx_bp']=round(float(tnx.loc[T]),1)
be=fr['T10YIE'].dropna(); A['t10yie']=[str(be.index[-2].date()),float(be.iloc[-2]),str(be.index[-1].date()),float(be.iloc[-1])]
ev=rw[(rw<=-6)&(rw.index<T)].dropna()
ev=ev[ev.index>='2000-01-01']
A['n_events']=int(len(ev))
A['tnx_bp_median']=round(float(tnx.reindex(ev.index).median()),1)
A['tnx_down_share']=round(float((tnx.reindex(ev.index)<0).mean()*100),1)
A['tnx_within1bp_share']=round(float((tnx.reindex(ev.index).abs()<=1).mean()*100),1)
f20=fwd(wti,20).reindex(ev.index).dropna()
A['wti_fwd20_median']=round(float(f20.median()),2); A['wti_fwd20_up']=int((f20>0).sum()); A['wti_fwd20_n']=int(len(f20))
fs=fwd(p['^GSPC'],20).reindex(ev.index).dropna(); A['spx_fwd20_median']=round(float(fs.median()),2); A['spx_fwd20_up']=int((fs>0).sum()); A['spx_fwd20_n']=int(len(fs))
# 'geopolitical' subset: oil plunge while S&P up
sub=ev[spx.reindex(ev.index)>0]; A['n_spx_up']=int(len(sub))
fs2=fwd(wti,20).reindex(sub.index).dropna(); A['sub_wti_fwd20_median']=round(float(fs2.median()),2); A['sub_wti_fwd20_up']=int((fs2>0).sum()); A['sub_n']=int(len(fs2))
A['sub_dates_recent']=[str(x.date()) for x in sub.index[-8:]]
# JETS vs XLE spread
sp=(r['JETS']-r['XLE']).dropna(); A['jets_minus_xle']=round(float(sp.loc[T]),2); A['jets_xle_rank_pct']=round(float((sp<sp.loc[T]).mean()*100),2); A['jets_xle_n_bigger']=int((sp>=sp.loc[T]).sum()-1)
# WTI vs 3m ago, 1y
A['wti_1m']=chg('CL=F',21); A['wti_3m']=chg('CL=F',63)
A['brent_low_since']=str(p['BZ=F'][p['BZ=F']<=p['BZ=F'].loc[T]].index[-2].date())
A['wti_low_since']=str(p['CL=F'][p['CL=F']<=p['CL=F'].loc[T]].index[-2].date())
A['ovx']=round(float(p['^OVX'].loc[T]),2)
out['oil']=A
# B: AI split
B={}
B['today']={k:round(float(r[k].loc[T]),2) for k in ['^SOX','AVGO','MU','NVDA','AMD','TSM','MRVL','CRWV','NBIS','ORCL','META','MSFT','GOOGL','AMZN','ANT','SNDK','WDC','STX']}
B['week']={k:chg(k,5) for k in ['^SOX','AVGO','MU','NVDA','CRWV','NBIS','ORCL','^NDX','^GSPC','RSP']}
c=pd.concat([r['SOX'] if 'SOX' in r else r['^SOX'], r['CRWV']],axis=1,keys=['s','c']).dropna()
m=(c.s>=3)&(c.c<=-5); B['n_sox3_crwv-5']=int(m.sum()); B['dates']=[str(x.date()) for x in c.index[m]]
B['crwv_since']=str(c.index[0].date()); B['n_days']=int(len(c))
cor=c.s.rolling(60).corr(c.c); B['corr60_now']=round(float(cor.iloc[-1]),2); B['corr60_median']=round(float(cor.median()),2); B['corr60_min']=round(float(cor.min()),2)
cor20=c.s.rolling(20).corr(c.c); B['corr20_now']=round(float(cor20.iloc[-1]),2); B['corr20_min_date']=str(cor20.idxmin().date()); B['corr20_min']=round(float(cor20.min()),2)
gap=(c.s-c.c); B['gap_today']=round(float(gap.loc[T]),2); B['gap_rank_n_bigger']=int((gap>=gap.loc[T]).sum()-1)
# NBIS too
c2=pd.concat([r['^SOX'],r['NBIS']],axis=1,keys=['s','n']).dropna()
B['nbis_corr60_now']=round(float(c2.s.rolling(60).corr(c2.n).iloc[-1]),2)
# AVGO 2-day vs SOX
B['avgo_2d']=chg('AVGO',2); B['sox_2d']=chg('^SOX',2)
B['avgo_high_dist']=round(float((p['AVGO'].loc[T]/p['AVGO'].loc['2025-12-01':].max()-1)*100),2)
B['crwv_high_dist']=round(float((p['CRWV'].loc[T]/p['CRWV'].loc['2025-12-01':].max()-1)*100),2)
out['ai_split']=B
# C: narrow rebound
C={}
C['today']={k:round(float(r[k].loc[T]),2) for k in ['^NDX','^GSPC','RSP','^DJI','^RUT','IWM','XLK','XLE','XLU','XLP','XLV','XLF','XLI','XLY','XLC','XLB','XLRE','KRE','ITB']}
x=pd.concat([r['^NDX'],r['RSP'],r['^VIX'].shift(0)],axis=1,keys=['n','e','v']).dropna()
x=x[x.index>='2003-06-01']
m=(x.n>=1)&(x.e<=0); C['n']=int(m.sum()-1); C['share_pct']=round(float(m.mean()*100),2)
evd=x.index[m & (x.index<T)]
C['recent']=[str(z.date()) for z in evd[-6:]]
C['n_2026']=int(((x.index>='2026-01-01')&m&(x.index<T)).sum())
fN=fwd(p['^NDX'],20).reindex(evd).dropna(); fE=fwd(p['RSP'],20).reindex(evd).dropna()
C['ndx_fwd20_up']=int((fN>0).sum()); C['fwd_n']=int(len(fN)); C['ndx_fwd20_median']=round(float(fN.median()),2)
C['ndx_beats_rsp_fwd20']=int(((fN-fE.reindex(fN.index))>0).sum())
# previous day S&P <= -2.5 and today NDX>=1 & RSP<=0
prev=r['^GSPC'].shift(1).reindex(x.index)
mm=m&(prev<=-2.5); C['after_big_drop_n']=int(mm.sum()-1); C['after_big_drop_dates']=[str(z.date()) for z in x.index[mm] if z<T]
C['week']={k:chg(k,5) for k in ['^GSPC','^NDX','RSP','^DJI','^RUT']}
C['spx_from_high']=round(float((p['^GSPC'].loc[T]/p['^GSPC'].loc['2026-01-01':].max()-1)*100),2)
C['vix']=round(float(p['^VIX'].loc[T]),2); C['vix_term']=round(float(p['^VIX'].loc[T]/p['^VIX3M'].loc[T]),3)
out['narrow']=C
# D: utilities
Dd={}
u=r['XLU']; Dd['today']=round(float(u.loc[T]),2); Dd['2d']=chg('XLU',2); Dd['week']=chg('XLU',5); Dd['1m']=chg('XLU',21)
yy=pd.concat([u,r['^GSPC'],tnx],axis=1,keys=['u','s','t']).dropna(); yy=yy[yy.index>='2000-01-01']
m=(yy.u<=-2.45)&(yy.s>=0)&(yy.t<=0); Dd["n"]=int(m.sum()-1); Dd['dates']=[str(z.date()) for z in yy.index[m] if z<T]
m2=(yy.u<=-2.45)&(yy.s>=0); Dd["n_spxup"]=int(m2.sum()-1); Dd["dates_spxup"]=[str(z.date()) for z in yy.index[m2] if z<T]
sig=u.loc[:T].iloc[-251:-1].std(); Dd['sigma']=round(float(u.loc[T]/sig),2)
# beta of XLU to SMH vs TNX recent 60d
z=pd.concat([u,r['SMH'],tnx,r['^GSPC']],axis=1,keys=['u','smh','t','s']).dropna()
for w,lab in [(60,'60d'),(250,'250d')]:
    zz=z.iloc[-w:]; Dd['corr_xlu_smh_'+lab]=round(float(zz.u.corr(zz.smh)),2); Dd['corr_xlu_tnx_'+lab]=round(float(zz.u.corr(zz.t)),2)
zz=z.loc['2019-01-01':'2023-12-31']; Dd['corr_xlu_smh_2019_23']=round(float(zz.u.corr(zz.smh)),2); Dd['corr_xlu_tnx_2019_23']=round(float(zz.u.corr(zz.t)),2)
# XLU vs CRWV on 12/10-11
Dd['xlu_12_10']=round(float(u.loc['2026-12-10']),2)
Dd['ura']=round(float(r['URA'].loc[T]),2); Dd['ura_2d']=chg('URA',2)
Dd['xlu_from_high']=round(float((p['XLU'].loc[T]/p['XLU'].loc['2025-12-01':].max()-1)*100),2)
out['utilities']=Dd
# snapshot extras
out['misc']={k:round(float(p[k].loc[T]),3) for k in ['^GSPC','^DJI','^NDX','^SOX','^VIX','^VIX3M','^TNX','JPY=X','DX-Y.NYB','GC=F','BTC-USD','NKD=F','CL=F','BZ=F','^MOVE']}
out['misc_chg']={k:round(float(r[k].loc[T]),2) for k in out['misc']}
json.dump(out,open('/home/user/market-hp/insights/data/analysis/2026-12-12.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=0))
