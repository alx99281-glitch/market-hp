"""分析の視点 2026-12-15 号(対象: 2026-12-14 米国取引日)"""
import json, numpy as np, pandas as pd
D='/tmp/market-data/'
d=pd.read_parquet(D+'daily.parquet'); d['date']=pd.to_datetime(d['date'])
p=d.pivot(index='date',columns='ticker',values='close').sort_index()
op=d.pivot(index='date',columns='ticker',values='open').sort_index()
hi=d.pivot(index='date',columns='ticker',values='high').sort_index()
vo=d.pivot(index='date',columns='ticker',values='volume').sort_index()
T=pd.Timestamp('2026-12-14'); P=pd.Timestamp('2026-12-11')
def R(x,n=2): return None if x is None or (isinstance(x,float) and np.isnan(x)) else round(float(x),n)
def ret(t,a=P,b=T): return R((p[t].loc[b]/p[t].loc[a]-1)*100)
def fwd(s,n): return (s.shift(-n)/s-1)*100
out={}
# ---------- A: Oracle ----------
ev=json.load(open('insights/data/analysis/2026-12-14.json'))['oracle']['events']
orcl=p['ORCL'].dropna(); A={'today':ret('ORCL'),'close':R(orcl.loc[T])}
rows=[]
for e in ev:
    dt=pd.Timestamp(e['date']); i=orcl.index.get_loc(dt)
    rows.append({'date':e['date'],'gap':e['gap'],'ret':e['ret'],
                 'fwd5_from_close':R((orcl.iloc[i+5]/orcl.iloc[i]-1)*100) if i+5<len(orcl) else None,
                 'fwd20_from_close':R((orcl.iloc[i+20]/orcl.iloc[i]-1)*100) if i+20<len(orcl) else None})
A['events']=rows
pos=[x for x in rows if x['gap']>0]
A['n_pos_gap']=len(pos); A['pos_gap_held']=sum(1 for x in pos if x['ret']>0)
A['pos_gap_close_ge_gap']=sum(1 for x in pos if x['ret']>=x['gap'])
A['pos_fwd5_up']=sum(1 for x in pos if x['fwd5_from_close'] and x['fwd5_from_close']>0)
A['pos_fwd20_up']=sum(1 for x in pos if x['fwd20_from_close'] and x['fwd20_from_close']>0)
A['from_peak']=R((orcl.loc[T]/orcl.max()-1)*100); A['peak_date']=str(orcl.idxmax().date())
A['ytd']=R((orcl.loc[T]/orcl.loc[:'2025-12-31'].iloc[-1]-1)*100)
rr=p[['ORCL','CRWV','HYG','^SOX']].pct_change(fill_method=None).iloc[-60:]
A['corr60']={k:R(v) for k,v in rr.corr()['ORCL'].drop('ORCL').items()}
A['peers_today']={k:ret(k) for k in ['CRWV','NBIS','ANT','NVDA','AVGO','MSFT','META','GOOGL','AMZN','^SOX']}
out['oracle']=A
# ---------- B: Banks ----------
B={}
for t in ['XLF','KRE','^GSPC']:
    s=p[t].dropna(); hi252=s.rolling(252,min_periods=200).max()
    B[t]={'today':ret(t),'dd_252':R((s.loc[T]/hi252.loc[T]-1)*100),'high_date':str(s.loc[T-pd.Timedelta(days=365):T].idxmax().date())}
B['tnx_bp']=R((p['^TNX'].loc[T]-p['^TNX'].loc[P])*100,1); B['irx_bp']=R((p['^IRX'].loc[T]-p['^IRX'].loc[P])*100,1)
curve=(p['^TNX']-p['^IRX']).dropna()
B['curve_10y_3m_bp']=R(curve.loc[T]*100,0); B['curve_chg_1d_bp']=R((curve.loc[T]-curve.loc[P])*100,1)
B['curve_chg_since_aug']=R((curve.loc[T]-curve.loc['2026-08-01':'2026-08-31'].mean())*100,0)
# correlation of bank returns to 10y changes, 60d now vs history (since 2010)
kk=p['KRE'].dropna(); tt=p['^TNX'].reindex(kk.index); cv=curve.reindex(kk.index)
x=pd.concat([kk.pct_change()*100,tt.diff()*100,cv.diff()*100],axis=1,keys=['kre','tnx','curve']).dropna()
x=x[x.index>='2010-01-01']
c=x.kre.rolling(60).corr(x.tnx); B['kre_tnx_corr60_now']=R(c.iloc[-1]); B['kre_tnx_corr60_median']=R(c.median())
c2=x.kre.rolling(60).corr(x.curve); B['kre_curve_corr60_now']=R(c2.iloc[-1]); B['kre_curve_corr60_median']=R(c2.median())
# historical: XLF >=20% below 252d high while S&P within 12% of 252d high
s=p['XLF'].dropna(); g=p['^GSPC'].reindex(s.index)
xdd=(s/s.rolling(252,min_periods=200).max()-1)*100; gdd=(g/g.rolling(252,min_periods=200).max()-1)*100
cond=(xdd<=-20)&(gdd>-12)
# episodes: first day of a run after >=60 trading days without condition
idx=list(cond[cond].index); eps=[]; last=None
for dt in idx:
    if last is None or (s.index.get_loc(dt)-s.index.get_loc(last))>60: eps.append(dt)
    last=dt
eps=[e for e in eps if e<T-pd.Timedelta(days=5)]
B['episodes']=[]
for e in eps:
    B['episodes'].append({'date':str(e.date()),'xlf_dd':R(xdd.loc[e]),'spx_dd':R(gdd.loc[e]),
        'xlf_fwd60':R(fwd(s,60).loc[e]),'spx_fwd60':R(fwd(g,60).loc[e])})
B['now_cond']=bool(cond.loc[T]); B['now_xlf_dd']=R(xdd.loc[T]); B['now_spx_dd']=R(gdd.loc[T])
# S&P500 bank constituents (to 12/11)
sp=pd.read_parquet('daily-review/data/prices.parquet'); sp['date']=pd.to_datetime(sp['date'])
spp=sp.pivot(index='date',columns='ticker',values='close').sort_index()
banks=['JPM','BAC','WFC','C','GS','MS','USB','PNC','TFC','COF','BK','SCHW']
B['bank_dd_from_2026_high']={}
for t in banks:
    if t in spp:
        z=spp[t].loc['2026-01-01':].dropna(); B['bank_dd_from_2026_high'][t]={'dd':R((z.iloc[-1]/z.max()-1)*100),'high':str(z.idxmax().date()),'asof':str(z.index[-1].date())}
B['n_banks_le_-20']=sum(1 for v in B['bank_dd_from_2026_high'].values() if v['dd']<=-20)
out['banks']=B
# ---------- C: intraday reversal ----------
C={}
spy=p['SPY'].dropna(); so=op['SPY'].reindex(spy.index); sh=hi['SPY'].reindex(spy.index)
C['today']={'open_gap':R((so.loc[T]/spy.loc[P]-1)*100),'high_vs_prev':R((sh.loc[T]/spy.loc[P]-1)*100),'close':ret('SPY'),'close_vs_open':R((spy.loc[T]/so.loc[T]-1)*100)}
prev=spy.shift(1)
m=((sh/prev-1)*100>=0.3)&((spy/prev-1)*100<=-1.0)&(spy.index>='2000-01-01')&(spy.index<T)
ev2=spy.index[m]
C['n']=int(len(ev2)); C['share_pct']=R(len(ev2)/int(((spy.index>='2000-01-01')&(spy.index<T)).sum())*100)
f5=fwd(spy,5).reindex(ev2).dropna(); f20=fwd(spy,20).reindex(ev2).dropna()
base5=fwd(spy,5)[spy.index>='2000-01-01'].dropna(); base20=fwd(spy,20)[spy.index>='2000-01-01'].dropna()
C['fwd5']={'n':int(len(f5)),'median':R(f5.median()),'up':int((f5>0).sum())}
C['fwd20']={'n':int(len(f20)),'median':R(f20.median()),'up':int((f20>0).sum())}
C['base']={'fwd5_median':R(base5.median()),'fwd5_up_pct':R((base5>0).mean()*100),'fwd20_median':R(base20.median()),'fwd20_up_pct':R((base20>0).mean()*100)}
C['n_2026']=int((ev2>='2026-01-01').sum()); C['recent']=[str(x.date()) for x in ev2[-6:]]
# subset: when S&P within 8-12% of high
gs=p['^GSPC'].dropna(); gd=(gs/gs.rolling(252,min_periods=200).max()-1)*100
sub=[x for x in ev2 if -12<=gd.get(x,np.nan)<=-7]
fs=fwd(spy,20).reindex(sub).dropna(); C['sub_corr']={'n':int(len(fs)),'fwd20_median':R(fs.median()),'up':int((fs>0).sum())}
# intraday 60m path today
it=pd.read_parquet(D+'intraday_60m.parquet')
tc='datetime' if 'datetime' in it.columns else it.columns[0]
it[tc]=pd.to_datetime(it[tc],utc=True)
q=it[(it['ticker']=='SPY')&(it[tc].dt.tz_convert('America/New_York').dt.date==T.date())].sort_values(tc)
C['spy_60m']=[[str(a.tz_convert('America/New_York').strftime('%H:%M')),R(b)] for a,b in zip(q[tc],q['close'])]
for t in ['QQQ','SMH']:
    q2=it[(it['ticker']==t)&(it[tc].dt.tz_convert('America/New_York').dt.date==T.date())].sort_values(tc)
    if len(q2): C[t+'_first_hour_vs_prev']=R((q2['close'].iloc[0]/p[t].loc[P]-1)*100); C[t+'_hi_vs_prev']=R((q2['high'].max()/p[t].loc[P]-1)*100)
C['memory']={t:{'close':ret(t),'high_vs_prev':R((hi[t].loc[T]/p[t].loc[P]-1)*100)} for t in ['MU','SNDK','WDC','STX','NVDA','^SOX','ANT','ORCL','META','MSFT','TSLA']}
out['reversal']=C
# ---------- D: Oil / mine claims ----------
Dd={}
for t in ['CL=F','BZ=F']:
    Dd[t]={'fri':R(p[t].loc[P]),'mon_open':R(op[t].loc[T]),'mon_close':R(p[t].loc[T]),'open_gap':R((op[t].loc[T]/p[t].loc[P]-1)*100),'close':ret(t),'high_vs_fri':R((hi[t].loc[T]/p[t].loc[P]-1)*100)}
Dd['dec1']={t:ret(t,pd.Timestamp('2026-11-30'),pd.Timestamp('2026-12-01')) for t in ['CL=F','BZ=F']}
Dd['ovx']={'mon':R(p['^OVX'].loc[T]),'chg':ret('^OVX')}
Dd['xle']=ret('XLE'); Dd['jets']=ret('JETS'); Dd['t10yie']=None
f=pd.read_parquet(D+'fred.parquet'); f['date']=pd.to_datetime(f['date']); fr=f.pivot(index='date',columns='series',values='value').sort_index()
be=fr['T10YIE'].dropna(); Dd['t10yie']=[str(be.index[-1].date()),R(be.iloc[-1]),str(be.index[-2].date()),R(be.iloc[-2])]
out['oil']=Dd
# ---------- E: Anthropic / Nasdaq-100 ----------
E={}
a=p['ANT'].dropna(); av=vo['ANT'].dropna()
E['close']=R(a.loc[T]); E['today']=ret('ANT'); E['high_vs_prev']=R((hi['ANT'].loc[T]/a.loc[P]-1)*100); E['open_gap']=R((op['ANT'].loc[T]/a.loc[P]-1)*100)
E['vol_today_m']=R(av.loc[T]/1e6,1); E['vol_avg10_m']=R(av.iloc[-11:-1].mean()/1e6,1)
E['lockup_value_bn']=R(303e6*a.loc[T]/1e9,1); E['lockup_days_vol']=R(303e6/av.iloc[-11:-1].mean(),2)
E['jpm_est_bn']=12.7; E['ratio_index_to_lockup']=R(12.7/(303e6*a.loc[T]/1e9),2)
E['ant_2d']=ret('ANT',p.index[p.index.get_loc(P)-1],T)
E['crwv']={'today':ret('CRWV'),'2d':ret('CRWV',p.index[p.index.get_loc(P)-1],T),'vol_x':R(vo['CRWV'].loc[T]/vo['CRWV'].iloc[-11:-1].mean())}
E['ipo_price']=83; E['vs_ipo']=R((a.loc[T]/83-1)*100)
out['anthropic']=E
# ---------- snapshot ----------
S={k:{'close':R(p[k].loc[T]),'chg':ret(k)} for k in ['^GSPC','^DJI','^NDX','^SOX','RSP','^RUT','^VIX','^VIX3M','DX-Y.NYB','JPY=X','GC=F','BTC-USD','CL=F','BZ=F','XLF','KRE','XLU','TLT','NKD=F','ES=F','NQ=F']}
S['^TNX']={'close':R(p['^TNX'].loc[T],3),'bp':R((p['^TNX'].loc[T]-p['^TNX'].loc[P])*100,1)}
S['^IRX']={'close':R(p['^IRX'].loc[T],3),'bp':R((p['^IRX'].loc[T]-p['^IRX'].loc[P])*100,1)}
secs=['XLB','XLC','XLE','XLF','XLI','XLK','XLP','XLRE','XLU','XLV','XLY']
S['sectors']={k:ret(k) for k in secs}
out['snapshot']=S
json.dump(out,open('insights/data/analysis/2026-12-15.json','w'),ensure_ascii=False,indent=1,default=str)

# ---------- B2: KRE episodes (KRE <=-20% from 252d high while S&P > -12%) ----------
k=p['KRE'].dropna(); g=p['^GSPC'].reindex(k.index)
kdd=(k/k.rolling(252,min_periods=200).max()-1)*100; gdd=(g/g.rolling(252,min_periods=200).max()-1)*100
cond=(kdd<=-20)&(gdd>-12)&(k.index<T)
eps=[];last=None
for dt in cond[cond].index:
    if last is None or (k.index.get_loc(dt)-k.index.get_loc(last))>60: eps.append(dt)
    last=dt
B2=[]
for e in eps:
    B2.append({'date':str(e.date()),'kre_dd':R(kdd.loc[e]),'spx_dd':R(gdd.loc[e]),'kre_fwd60':R(fwd(k,60).loc[e]),'spx_fwd60':R(fwd(g,60).loc[e]),'kre_rel60':R(fwd(k,60).loc[e]-fwd(g,60).loc[e])})
out['banks']['kre_episodes']=B2
fv=[x['kre_rel60'] for x in B2 if x['kre_rel60'] is not None]
out['banks']['kre_ep_summary']={'n':len(fv),'rel60_median':R(np.median(fv)) if fv else None,'kre_beat':sum(1 for v in fv if v>0)}
json.dump(out,open('insights/data/analysis/2026-12-15.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(out['banks']['kre_episodes'],ensure_ascii=False),out['banks']['kre_ep_summary'])
c=x.kre.rolling(60).corr(x.tnx).dropna()
out['banks']['kre_tnx_corr60_neg_share_pct']=R((c<0).mean()*100,1)
out['banks']['kre_tnx_corr60_le_now_share_pct']=R((c<=c.iloc[-1]).mean()*100,1)
neg=c[c<0]; out['banks']['kre_tnx_corr60_neg_periods']=sorted(set(str(z.year) for z in neg.index))
json.dump(out,open('insights/data/analysis/2026-12-15.json','w'),ensure_ascii=False,indent=1,default=str)
print({k:out['banks'][k] for k in ['kre_tnx_corr60_neg_share_pct','kre_tnx_corr60_le_now_share_pct','kre_tnx_corr60_neg_periods']})
