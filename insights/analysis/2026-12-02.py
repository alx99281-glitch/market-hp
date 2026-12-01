"""分析の視点 2026-12-02: 対象は 2026-12-01(火)の米国市場"""
import json, numpy as np, pandas as pd
D='/tmp/market-data/'
d=pd.read_parquet(D+'daily.parquet'); d['date']=pd.to_datetime(d['date'])
P=d.pivot(index='date',columns='ticker',values='close')
O=d.pivot(index='date',columns='ticker',values='open')
ASOF=pd.Timestamp('2026-12-01')
def s(t):
    x=P[t].dropna(); return x[x.index<=ASOF]
def r(t): return s(t).pct_change()*100
out={}
# 0. Nov monthly returns of S&P500
sp=s('^GSPC'); m=sp.resample('ME').last().pct_change()*100
nov=m[m.index.month==11].round(2)
out['nov_sp']={str(k.year):v for k,v in nov.items()}
# A. 10y +10bp or more & S&P up & VIX down 10%+
tny=s('^TNX'); dy=(tny.diff()*100)  # bp (TNX is yield in %)
spr=r('^GSPC'); vx=r('^VIX')
df=pd.concat([dy.rename('dy'),spr.rename('sp'),vx.rename('vix')],axis=1).dropna()
df=df[df.index>='2000-01-01']
last=df.iloc[-1].round(2).to_dict(); out['A_today']=last
c=df[(df.dy>=10)&(df.sp>0)&(df.vix<=-10)]
fwd={}
for h in [5,20]:
    f=(sp.shift(-h)/sp-1)*100
    fwd[h]=f
evs=[]
for dt in c.index:
    if dt==ASOF: continue
    evs.append({'date':str(dt.date()),'dy':round(c.loc[dt,'dy'],1),'sp':round(c.loc[dt,'sp'],2),'vix':round(c.loc[dt,'vix'],1),'f5':round(fwd[5].get(dt,np.nan),2),'f20':round(fwd[20].get(dt,np.nan),2)})
out['A_events']=evs
f20=[e['f20'] for e in evs if not np.isnan(e['f20'])]
out['A_f20']={'n':len(f20),'median':round(float(np.median(f20)),2) if f20 else None,'up':int(sum(x>0 for x in f20))}
c2=df[(df.dy>=10)]; out['A_dy10_n']=int(len(c2)); out['A_dy10_spup']=int((c2.sp>0).sum())
out['A_dy_rank']=int((df.dy>=last['dy']).sum())
# all-days base f20
b=fwd[20].reindex(df.index).dropna(); out['A_base_f20']={'median':round(b.median(),2),'up_pct':round((b>0).mean()*100,1)}
# 2y via FRED? use ^FVX 5y, ^IRX
out['A_rates']={t:{'level':round(s(t).iloc[-1],3),'chg_bp':round((s(t).iloc[-1]-s(t).iloc[-2])*100,1)} for t in ['^TNX','^FVX','^IRX','^TYX']}
# B. SOX vs RSP, semis members
tick=['^SOX','SMH','NVDA','AMD','MU','TSM','AVGO','ASML','ARM','SNDK','WDC','STX','RSP','SPY','^NDX','XLU','ITB','XLP','IWM','KRE','XLE','TLT','GLD']
out['B_moves']={t:round(r(t).iloc[-1],2) for t in tick if t in P}
sox=s('^SOX'); hi=sox[sox.index>='2026-09-01'].max(); hid=sox[sox.index>='2026-09-01'].idxmax()
lo=sox[sox.index>hid].min(); lod=sox[sox.index>hid].idxmin()
out['B_sox']={'high':round(hi,1),'high_date':str(hid.date()),'low':round(lo,1),'low_date':str(lod.date()),'last':round(sox.iloc[-1],1),'retrace_pct':round((sox.iloc[-1]-lo)/(hi-lo)*100,1),'from_high':round((sox.iloc[-1]/hi-1)*100,1)}
nv=s('NVDA'); h=nv[nv.index>='2026-09-01']; out['B_nvda']={'high':round(h.max(),2),'high_date':str(h.idxmax().date()),'last':round(nv.iloc[-1],2),'from_high':round((nv.iloc[-1]/h.max()-1)*100,1),'low_after':round(h[h.index>h.idxmax()].min(),2)}
# NVDA vs SOX relative over 1m
rel=(s('NVDA')/s('^SOX')); out['B_nvda_vs_sox_1m']=round((rel.iloc[-1]/rel.iloc[-22]-1)*100,1)
# SOX up 4%+ with 10y +10bp
ss=r('^SOX'); dd=pd.concat([ss.rename('sox'),dy.rename('dy')],axis=1).dropna()
cc=dd[(dd.sox>=4)&(dd.dy>=10)]; out['B_sox4_dy10']=[str(x.date()) for x in cc.index]
# SOX 3-day
out['B_sox_3d']=round((sox.iloc[-1]/sox.iloc[-4]-1)*100,2)
# corr SOX vs 10y change 60d
out['B_corr60_sox_dy']=round(dd.tail(60).corr().loc['sox','dy'],2)
out['B_corr_2025']=round(dd[(dd.index>='2025-01-01')&(dd.index<'2026-01-01')].corr().loc['sox','dy'],2)
# D. USDJPY
jp=s('JPY=X'); out['D_jpy']={'last':round(jp.iloc[-1],3),'chg':round(r('JPY=X').iloc[-1],2)}
out['D_days_above_160_since1990']=int((jp>=160).sum()); out['D_first_date']=str(jp.index[0].date())
ab=jp[jp>=160]; out['D_above160_dates_first_last']=[str(ab.index[0].date()),str(ab.index[-1].date())] if len(ab) else None
out['D_max']={'val':round(jp.max(),2),'date':str(jp.idxmax().date())}
dj=jp.pct_change()*100; x=pd.concat([dj.rename('jpy'),dy.rename('dy')],axis=1).dropna()
out['D_beta_60d']=round(np.polyfit(x.tail(60).dy,x.tail(60).jpy,1)[0]*10,3)  # % per 10bp
out['D_corr_60d']=round(x.tail(60).corr().loc['jpy','dy'],2)
out['D_corr_1y']=round(x.tail(250).corr().loc['jpy','dy'],2)
out['D_1m']={'jpy':round((jp.iloc[-1]/jp.iloc[-22]-1)*100,2),'tny_bp':round((tny.iloc[-1]-tny.iloc[-22])*100,1)}
# E. Oil
wti=s('CL=F'); wr=wti.pct_change()*100
out['E_wti']={'last':round(wti.iloc[-1],2),'chg':round(wr.iloc[-1],2),'sigma':round(wr.iloc[-1]/wr.iloc[-251:-1].std(),2)}
wm=wti.resample('ME').last().pct_change()*100
out['E_nov']=round(wm.loc['2026-11'].iloc[0],2)
# months with <=-15%, first trading day return and that month return
ev=[]
for mdt,v in wm.items():
    if v<=-15 and mdt<pd.Timestamp('2026-11-01'):
        nxt=wti[(wti.index>mdt)]
        if len(nxt)<2: continue
        first=wr.loc[nxt.index[0]]
        mend=wti[(wti.index.to_period('M')==nxt.index[0].to_period('M'))].iloc[-1]
        ev.append({'month':str(mdt.date())[:7],'mret':round(v,1),'first_day':round(first,2),'next_month':round((mend/wti.loc[mdt.strftime('%Y-%m')].iloc[-1]-1)*100,1)})
out['E_events']=ev
big=[e for e in ev if e['first_day']>=3]; out['E_big_first']=big
# oil vs SP correlation 60d
o=pd.concat([wr.rename('wti'),spr.rename('sp')],axis=1).dropna()
out['E_corr60']=round(o.tail(60).corr().loc['wti','sp'],2); out['E_corr_250']=round(o.tail(250).corr().loc['wti','sp'],2)
# F. 23h trading: SPY overnight vs intraday share over ~2y
spy_c=s('SPY'); spy_o=O['SPY'].dropna(); spy_o=spy_o[spy_o.index<=ASOF]
on=(spy_o/spy_c.shift(1)-1)*100; intra=(spy_c/spy_o-1)*100
z=pd.concat([on.rename('on'),intra.rename('in')],axis=1).dropna().tail(504)
out['F_spy']={'n':len(z),'on_cum':round(((1+z.on/100).prod()-1)*100,1),'in_cum':round(((1+z['in']/100).prod()-1)*100,1),'on_var_share':round(z.on.var()/(z.on.var()+z['in'].var())*100,1),'on_abs_gt1':int((z.on.abs()>1).sum())}
# NKD vs N225: CME Nikkei futures vs cash
n=s('^N225'); nk=s('NKD=F')
# intraday 1306 & SPY 60m availability
i=pd.read_parquet(D+'intraday_60m.parquet'); out['F_intraday_range']=[str(i.iloc[:,0].min()) if 'datetime' not in i else str(i['datetime'].min())]
# VIX
v=s('^VIX'); out['VIX']={'last':round(v.iloc[-1],2),'chg':round(vx.iloc[-1],2)}
below=v[v<20]; prev=v[v.index<ASOF]; lastbelow=prev[prev<20]
out['VIX_last_below20_before']=str(lastbelow.index[-1].date()) if len(lastbelow) else None
json.dump(out,open('/home/user/market-hp/insights/data/analysis/2026-12-02.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(out,ensure_ascii=False,indent=1,default=str))
# 追加: A を S&P500 +2%未満に絞る / SOX条件の20日後
sub=[e for e in evs if e['sp']<2]
out['A_small']={'n':len(sub),'up20':sum(e['f20']>0 for e in sub),'median20':round(float(np.median([e['f20'] for e in sub])),2),'dates':[e['date'] for e in sub]}
sf=(sox.shift(-20)/sox-1)*100
ev2=[x for x in cc.index if x<ASOF]
v2=sf.reindex(ev2).dropna()
out['B_sox_cond_f20']={'n':len(v2),'up':int((v2>0).sum()),'median':round(v2.median(),2),'n_since2012':int(sum(x>=pd.Timestamp('2012-01-01') for x in ev2))}
json.dump(out,open('/home/user/market-hp/insights/data/analysis/2026-12-02.json','w'),ensure_ascii=False,indent=1,default=str)
print(out['A_small'],out['B_sox_cond_f20'])
