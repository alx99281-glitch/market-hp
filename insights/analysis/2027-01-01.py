"""分析の視点 2027-01-01 (米国 2026-12-31 終値まで)"""
import warnings; warnings.filterwarnings('ignore')
import json, numpy as np, pandas as pd
D='/tmp/market-data/'
d=pd.read_parquet(D+'daily.parquet'); d['date']=pd.to_datetime(d['date'])
P=d.pivot(index='date',columns='ticker',values='close').sort_index()
J=pd.read_parquet('daily-review/data/prices_jp.parquet'); J['date']=pd.to_datetime(J['date'])
PJ=J.pivot(index='date',columns='ticker',values='close').sort_index()
AS='2026-12-31'; out={}
def r(x,n=2): return None if pd.isna(x) else round(float(x),n)
def fwd(s,dates,k):
    s=s.dropna(); res=[]
    for t in dates:
        i=s.index.searchsorted(t)
        if i<len(s) and s.index[i]==t and i+k<len(s): res.append(s.iloc[i+k]/s.iloc[i]-1)
    return np.array(res)*100
def nextday_jp(tk,dates):
    s=PJ[tk].dropna() if tk in PJ else P[tk].dropna(); res=[]
    for t in dates:
        i=s.index.searchsorted(t+pd.Timedelta(days=1))
        if i<len(s) and i>0: res.append(s.iloc[i]/s.iloc[i-1]-1)
    return np.array(res)*100

# 1 原油急騰とエネルギー株
cl=P['CL=F'].dropna(); xle=P['XLE'].dropna(); spx=P['^GSPC'].dropna()
rc=cl.pct_change()*100; rx=xle.pct_change()*100; rs=spx.pct_change()*100
df=pd.concat([rc,rx,rs],axis=1,keys=['cl','xle','spx']).dropna()
df=df[df.index>='2000-01-01']
big=df[(df.cl>=5)&(df.index<AS)]
o={'cl_1d':r(rc[AS]),'xle_1d':r(rx[AS]),'spx_1d':r(rs[AS]),'brent_1d':r(P['BZ=F'].pct_change()[AS]*100),
   'cl_last':r(cl[AS]),'n_cl5':len(big),'xle_median_on_cl5':r(big.xle.median()),
   'n_xle_le_0_5':int((big.xle<=0.5).sum()),
   'cl_ytd':r((cl[AS]/cl[:'2025-12-31'].iloc[-1]-1)*100),'xle_ytd':r((xle[AS]/xle[:'2025-12-31'].iloc[-1]-1)*100),
   'cl_2026_high':r(cl['2026'].max()),'cl_2026_high_date':str(cl['2026'].idxmax().date())}
# beta 60d
b=df[-61:-1]; o['beta_xle_cl_60d']=r(np.polyfit(b.cl,b.xle,1)[0],3); o['corr_xle_cl_60d']=r(b.cl.corr(b.xle))
b2=df.loc['2015':'2025']; o['beta_xle_cl_2015_2025']=r(np.polyfit(b2.cl.clip(-30,30),b2.xle,1)[0],3)
weak=big[big.xle<=0.5]; strong=big[big.xle>0.5]
for nm,sub in [('weak',weak),('strong',strong),('all',big)]:
    for k in (5,20):
        f=fwd(cl,sub.index,k); o[f'cl_fwd{k}_{nm}_med']=r(np.median(f)); o[f'cl_fwd{k}_{nm}_up']=f'{int((f>0).sum())}/{len(f)}'
        g=fwd(spx,sub.index,k); o[f'spx_fwd{k}_{nm}_med']=r(np.median(g))
o['weak_dates_recent']=[str(x.date()) for x in weak.index[-6:]]
nk=nextday_jp('^N225',big.index); o['n225_next_med']=r(np.median(nk)); o['n225_next_up']=f'{int((nk>0).sum())}/{len(nk)}'
for tk in ['1605.T','5020.T']:
    if tk in PJ: v=nextday_jp(tk,big[big.index>='2024-01-01'].index); o[f'{tk}_next_med_2024']=r(np.median(v)) if len(v) else None; o[f'{tk}_next_n']=len(v)
o['ovx']=r(P['^OVX'][AS]); o['ovx_1d']=r(P['^OVX'].pct_change()[AS]*100)
out['oil']=o

# 2 金利急騰とMOVE
tnx=P['^TNX'].dropna(); fvx=P['^FVX'].dropna(); mv=P['^MOVE'].dropna()
dt=tnx.diff()*100
o={'tnx':r(tnx[AS],3),'tnx_1d_bp':r(dt[AS],1),'fvx_1d_bp':r(fvx.diff()[AS]*100,1),'tyx_1d_bp':r(P['^TYX'].diff()[AS]*100,1),'irx_1d_bp':r(P['^IRX'].diff()[AS]*100,1),
   'move':r(mv[AS]),'move_1d':r(mv.pct_change()[AS]*100)}
ye=tnx.groupby(tnx.index.year).last()
o['year_end_10y']={int(k):r(v,3) for k,v in ye.items()}
o['tnx_2026_chg_bp']=r((tnx[AS]-ye[2025])*100,0)
o['higher_yearend_since']=[int(k) for k,v in ye.items() if v>=tnx[AS] and k<2026]
o['tnx_2026_max']=r(tnx['2026'].max(),3); o['tnx_2026_max_date']=str(tnx['2026'].idxmax().date())
o['tnx_high_since']=str(tnx[tnx>=tnx[AS]].index[-2].date()) if (tnx[tnx>=tnx[AS]].index[:-1]).size else None
X=pd.concat([dt,rs,rc],axis=1,keys=['dt','spx','cl']).dropna(); X=X[X.index>='2000-01-01']
ev=X[(X.dt>=12)&(X.spx<=-0.7)&(X.index<AS)]
o['n_10y12_spx']=len(ev)
for k in (5,20,60):
    f=fwd(spx,ev.index,k); o[f'spx_fwd{k}_med']=r(np.median(f)); o[f'spx_fwd{k}_up']=f'{int((f>0).sum())}/{len(f)}'
    f2=fwd(tnx*1,ev.index,k); 
allf=fwd(spx,X.index[X.index<'2026-10-01'],20); o['spx_fwd20_all_med']=r(np.median(allf))
ev2=X[(X.dt>=10)&(X.cl>=4)&(X.index<AS)]; o['n_10y10_cl4']=len(ev2); o['dates_10y10_cl4']=[str(x.date()) for x in ev2.index]
# 株と金利の相関(60日)
c=pd.concat([rs,dt],axis=1).dropna()[-60:]; o['corr_spx_dt_60d']=r(c.iloc[:,0].corr(c.iloc[:,1]))
# 10年とドル円
jp=P['JPY=X'].dropna(); o['usdjpy']=r(jp[AS],3); o['usdjpy_1d']=r(jp.pct_change()[AS]*100)
cc=pd.concat([jp.pct_change()*100,dt],axis=1).dropna().loc['2026']; o['corr_usdjpy_dt_2026']=r(cc.iloc[:,0].corr(cc.iloc[:,1]))
out['rates']=o

# 3 銅関税
hg=P['HG=F'].dropna(); rh=hg.pct_change()*100; cp=P['COPX'].dropna()
o={'hg':r(hg[AS],4),'hg_1d':r(rh[AS]),'copx_1d':r(cp.pct_change()[AS]*100),'hg_prev':r(hg.iloc[-2],4),
   'n_ge_10':int((rh[rh.index<AS]>=10).sum()),'dates_ge_8':[str(x.date()) for x in rh[(rh>=8)&(rh.index<AS)].index],
   'hg_alltime_max_before':r(hg[:'2026-12-30'].max(),4),'hg_alltime_max_date':str(hg[:'2026-12-30'].idxmax().date())}
# 2025年7月の類似局面: 7/8の急騰後のパス
t0=pd.Timestamp('2025-07-08'); s=hg[hg.index>=t0-pd.Timedelta(days=3)]
o['jul2025_path']={str(k.date()):r(v,4) for k,v in hg['2025-07-03':'2025-08-08'].items()}
o['jul2025_1d']=r(rh[t0]); o['jul2025_peak']=r(hg['2025-07-08':'2025-07-31'].max(),4); o['jul2025_peak_date']=str(hg['2025-07-08':'2025-07-31'].idxmax().date())
o['jul2025_after_drop_1d']=r(rh['2025-07-31']) if pd.Timestamp('2025-07-31') in rh.index else None
o['jul2025_min_rh']=r(rh['2025-07-25':'2025-08-05'].min()); o['jul2025_min_date']=str(rh['2025-07-25':'2025-08-05'].idxmin().date())
for k in (5,20,40):
    o[f'jul2025_fwd{k}']=r((hg.iloc[hg.index.get_loc(t0)+k]/hg[t0]-1)*100)
    o[f'jul2025_copx_fwd{k}']=r((cp.iloc[cp.index.get_loc(t0)+k]/cp[t0]-1)*100)
o['copx_jul2025_1d']=r(cp.pct_change()[t0]*100)
# 日本の非鉄・電線
jpn={'5713.T':'住友金属鉱山','5711.T':'三菱マテリアル','5706.T':'三井金属','5801.T':'古河電工','5802.T':'住友電工','5803.T':'フジクラ'}
o['jp_jul2025_nextday']={}
for tk,nm in jpn.items():
    if tk in PJ:
        s=PJ[tk].dropna(); i=s.index.searchsorted(t0+pd.Timedelta(days=1)); o['jp_jul2025_nextday'][nm]=r((s.iloc[i]/s.iloc[i-1]-1)*100)
        j=s.index.searchsorted(pd.Timestamp('2025-07-31')+pd.Timedelta(days=1)); o['jp_jul2025_nextday'][nm+'(7/31の翌日)']=r((s.iloc[j]/s.iloc[j-1]-1)*100)
out['copper']=o

# 4 エヌビディア 2026年
mag=['AAPL','MSFT','GOOGL','AMZN','META','NVDA','TSLA']; e25='2025-12-31'
ytd={t:r((P[t].dropna().iloc[-1]/P[t].dropna()[:e25].iloc[-1]-1)*100) for t in mag+['^SOX','SMH','MU','AVGO','AMD','^GSPC','^NDX','TSM','8035.T','6857.T','9984.T']}
o={'ytd':ytd}
nv=P['NVDA'].dropna(); ann=nv.groupby(nv.index.year).last().pct_change()*100
o['nvda_annual']={int(k):r(v) for k,v in ann.dropna().items()}
dn=[k for k,v in ann.items() if v<=-20 and k<2026]; o['nvda_down20_years']=dn; o['nvda_next']={int(k):o['nvda_annual'].get(k+1) for k in dn}
# Mag7 最下位の翌年(取得データでそろう年: 2013〜。META 2012上場、TSLA 2010)
pm=P[mag].dropna(); a=pm.groupby(pm.index.year).last().pct_change()*100; a=a.dropna()
worst={}
for y in a.index:
    if y<2026 and y+1 in a.index:
        w=a.loc[y].idxmin(); worst[int(y)]={'worst':w,'ret':r(a.loc[y,w]),'next':r(a.loc[y+1,w]),'next_avg_mag7':r(a.loc[y+1].mean()),'rank_next':int(a.loc[y+1].rank(ascending=False)[w])}
o['mag7_worst']=worst; o['mag7_worst_2026']=a.loc[2026].idxmin() if 2026 in a.index else None
nx=[v['next'] for v in worst.values()]; o['worst_next_med']=r(np.median(nx)); o['worst_next_beat_avg']=f"{sum(v['next']>v['next_avg_mag7'] for v in worst.values())}/{len(worst)}"
# 半導体との差
rel=(nv/P['^SOX']).dropna(); o['nvda_vs_sox_2026']=r((rel[AS]/rel[:e25].iloc[-1]-1)*100)
ra=(nv.groupby(nv.index.year).last().pct_change()-P['^SOX'].dropna().groupby(P['^SOX'].dropna().index.year).last().pct_change())*100
o['nvda_minus_sox_by_year']={int(k):r(v) for k,v in ra.dropna().items()}
o['nvda_from_high']=r((nv[AS]/nv[:AS].max()-1)*100); o['nvda_high_date']=str(nv[:AS].idxmax().date())
o['nvda_dec']=r((nv[AS]/nv[:'2026-11-30'].iloc[-1]-1)*100); o['nvda_q4']=r((nv[AS]/nv[:'2026-09-30'].iloc[-1]-1)*100)
# マイクロン連続安
mu=P['MU'].dropna(); dn_=(mu.diff()<0).astype(int); st=0
for v in dn_[::-1]:
    if v: st+=1
    else: break
o['mu_streak']=st; o['mu_1d']=r(mu.pct_change()[AS]*100); o['mu_since_1217']=r((mu[AS]/mu['2026-12-17']-1)*100)
runs=[]; c_=0; 
for t,v in dn_.items():
    c_=c_+1 if v else 0
    if c_>=9: runs.append(str(t.date()))
o['mu_9plus_dates']=runs
out['nvda']=o

# 5 2027年の目標とS&P500の年次分布
ys=spx.groupby(spx.index.year).last(); ar=(ys.pct_change()*100).dropna(); ar=ar[ar.index>=2001]
o={'spx':r(spx[AS]),'spx_2026':r(ar[2026]),'ndx_2026':r((P['^NDX'][AS]/P['^NDX'][:e25].iloc[-1]-1)*100),'rut_2026':r((P['^RUT'][AS]/P['^RUT'][:e25].iloc[-1]-1)*100),
   'rsp_2026':r((P['RSP'][AS]/P['RSP'][:e25].iloc[-1]-1)*100),'spy_2026':r((P['SPY'][AS]/P['SPY'][:e25].iloc[-1]-1)*100)}
tg={'avg_kalkine':8423,'median_kalkine':8550,'median_12':8600,'jpm':7700,'ms_gs':8700,'ubs':8900}
o['implied']={k:r((v/spx[AS]-1)*100,1) for k,v in tg.items()}
hist=ar[ar.index<=2025]; o['n_years']=len(hist)
for th in (6,13,16,18):
    o[f'share_ge_{th}']=f'{int((hist>=th).sum())}/{len(hist)}'
o['share_neg']=f'{int((hist<0).sum())}/{len(hist)}'
o['median_year']=r(hist.median())
# 10年金利が年間+50bp以上上昇した年の翌年
dy=(ye.diff()*100).dropna()
up=[int(y) for y,v in dy.items() if v>=50 and y<2026 and y>=2001]
o['tnx_up50_years']={y:{'d10y_bp':r(dy[y],0),'spx_same':r(ar.get(y)),'spx_next':r(ar.get(y+1))} for y in up}
# 年末4連敗
ld=rs[rs.index.year<2026]; streak_years=[]
for y in range(2001,2026):
    s=rs.loc[str(y)]
    if len(s)>=4 and (s.iloc[-4:]<0).all(): streak_years.append(y)
o['last4_down_years']={y:r(ar.get(y+1)) for y in streak_years}
s=rs.loc['2026']; o['last4_down_2026']=bool((s.iloc[-4:]<0).all())
# サンタラリー最終日数の途中
o['santa_5days']=r((spx[AS]/spx[:'2026-12-23'].iloc[-1]-1)*100)
out['outlook']=o
json.dump(out,open('insights/data/analysis/2027-01-01.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(out,ensure_ascii=False,indent=1,default=str))

# 追加: 原油急騰の日のXLE弱さ(2008-09、2020を除く)、S&P500で調整した残差
ex=big[~big.index.year.isin([2008,2009,2020])]
bb=df.loc['2015':'2025']; A=np.c_[bb.cl.clip(-30,30),bb.spx,np.ones(len(bb))]; coef=np.linalg.lstsq(A,bb.xle,rcond=None)[0]
pred=coef[0]*rc[AS]+coef[1]*rs[AS]+coef[2]
add={'ex_crisis_n':len(ex),'ex_crisis_weak_n':int((ex.xle<=0.5).sum()),
 'ex_weak_cl_fwd20_med':r(np.median(fwd(cl,ex[ex.xle<=0.5].index,20))),'ex_weak_cl_fwd20_up':f"{int((fwd(cl,ex[ex.xle<=0.5].index,20)>0).sum())}/{int((ex.xle<=0.5).sum())}",
 'ex_strong_cl_fwd20_med':r(np.median(fwd(cl,ex[ex.xle>0.5].index,20))),
 'coef_cl_spx':[r(coef[0],3),r(coef[1],3)],'xle_pred_1231':r(pred),'xle_resid_1231':r(rx[AS]-pred),
 'xom_like':None}
resid=df.xle-(coef[0]*df.cl.clip(-30,30)+coef[1]*df.spx+coef[2]); sd=resid.loc['2025':'2026-12-30'].std()
add['resid_sigma']=r((rx[AS]-pred)/sd,1)
# 2026年の原油+5%の日
y26=big[big.index.year==2026]; add['n_2026']=len(y26); add['y26']={str(k.date()):[r(v.cl),r(v.xle)] for k,v in y26.iterrows()}
add['y26_cl_fwd20']=[r(x) for x in fwd(cl,y26.index,20)]
out['oil_extra']=add
json.dump(out,open('insights/data/analysis/2027-01-01.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(add,ensure_ascii=False,indent=1))
