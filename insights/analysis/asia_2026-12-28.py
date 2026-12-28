"""Japan & Asia edition 2026-12-28 (Mon): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-28 10:13 UTC, manually triggered because the latest data
was from 12/26 01:46 UTC). Open today: Tokyo, Korea, Taiwan, Hong Kong, Shanghai, India, Singapore, Indonesia. Closed: Australia
(Boxing Day observed). US last traded 12/24 (half day); 12/25 closed. So there is no new US cash session behind today's Asian moves:
the news over the weekend was (1) Trump said on 12/27 he would not sign the chip export bill but let it become law (1/1),
(2) the US strike on Cuba (12/28, Asia afternoon), (3) BoJ 'summary of opinions' (12/28 08:50 JST).
daily-review/data/prices_jp.parquet ends 12/25, so today's constituent breadth is the reported value
(Fisco/kabutan: Nikkei 225 constituents 125 up / 94 down / 6 unch; Prime 931 up / 552 down). TOPIX reported 3,916.57 (+0.14%).
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-28")
JPPREV = pd.Timestamp("2026-12-25")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-28.json"
TOPIX = {"2026-12-24": 3925.33, "2026-12-25": 3910.96, "2026-12-28": 3916.57}
out = {}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


daily = pd.read_parquet(D + "daily.parquet")
daily["date"] = pd.to_datetime(daily["date"])
px = daily.pivot_table(index="date", columns="ticker", values="close")
op = daily.pivot_table(index="date", columns="ticker", values="open")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
intr = pd.read_parquet(D + "intraday_60m.parquet")
intr["date"] = pd.to_datetime(intr["date"], utc=True)
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jp["date"] = pd.to_datetime(jp["date"])
jpx = jp.pivot_table(index="date", columns="ticker", values="close")
out["prices_jp_last_date"] = str(jp["date"].max().date())
out["open_today"] = sorted(daily[daily.date == ASOF].ticker.tolist())

idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合", "000300.SS": "CSI300",
       "^NSEI": "Nifty50", "^STI": "STI", "^JKSE": "インドネシア", "^KLSE": "マレーシア",
       "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "2330.TW": "TSMC",
       "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "285A.T": "キオクシア", "4062.T": "イビデン", "9984.T": "ソフトバンクG",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF", "3350.T": "メタプラネット", "2558.T": "S&P500ETF(東証)",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "CNY=X": "ドル人民元", "INR=X": "ドルルピー", "IDR=X": "ドルルピア",
       "CHF=X": "ドルスイスフラン", "DX-Y.NYB": "ドル指数", "AUDUSD=X": "豪ドル",
       "NKD=F": "CME日経先物", "ES=F": "S&P500先物", "NQ=F": "ナスダック100先物", "GC=F": "金先物", "CL=F": "WTI", "BZ=F": "ブレント",
       "NG=F": "天然ガス", "BTC-USD": "ビットコイン", "^VIX": "VIX"}
snap = {}
for t, name in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    if len(s) < 30 or s.index[-1] != ASOF:
        snap[t] = dict(name=name, note="no 12/28 row", last=str(s.index[-1].date()) if len(s) else None)
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    snap[t] = dict(name=name, prev_date=str(s.index[-2].date()), close=r2(s.iloc[-1]), prev_close=r2(s.iloc[-2]), d1=r2(cur), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
    if t in op and not np.isnan(op[t].get(ASOF, np.nan)):
        snap[t].update(open_pct=r2((op[t].loc[ASOF] / s.iloc[-2] - 1) * 100), high_pct=r2((hi[t].loc[ASOF] / s.iloc[-2] - 1) * 100),
                       low_pct=r2((lo[t].loc[ASOF] / s.iloc[-2] - 1) * 100), open_to_close=r2((s.iloc[-1] / op[t].loc[ASOF] - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Chips: 'won't sign but let it become law' with no US session in between. Who sold more: Tokyo, Seoul, Taipei, HK?
# (a) cumulative from 12/19 (Friday before the House vote) for chip names, (b) today's move vs each name's own daily sd
chips = ["6857.T", "8035.T", "285A.T", "4062.T", "9984.T", "000660.KS", "005930.KS", "2330.TW", "^KS11", "^TWII", "^N225", "^HSI", "^SOX"]
cum = {}
for t in chips:
    s = px[t].dropna()
    base = s[s.index <= "2026-12-19"].iloc[-1]
    cum[t] = dict(name=idx.get(t, t), last_date=str(s.index[-1].date()), from_1219=r2((s.iloc[-1] / base - 1) * 100),
                  d1=snap.get(t, {}).get("d1"), sigma=snap.get(t, {}).get("sigma"),
                  path=[[str(d.date()), r2(v)] for d, v in ((s[s.index >= "2026-12-19"].pct_change() * 100).dropna()).items()])
out["chips_cum"] = cum
# Today, Korea chips vs Tokyo chips: relation in history. Regress each Tokyo chip name's daily return on same-day SK hynix return.
skh = px["000660.KS"].dropna().pct_change() * 100
rel = {}
for t in ["6857.T", "8035.T", "285A.T", "4062.T"]:
    r = px[t].dropna().pct_change() * 100
    M = pd.DataFrame(dict(r=r, k=skh)).dropna()
    M = M[M.index >= START]
    H = M[M.index < ASOF]
    b = np.polyfit(H.k, H.r, 1)
    res = H.r - (b[0] * H.k + b[1])
    td = M.loc[ASOF]
    exp = b[0] * td.k + b[1]
    rel[t] = dict(beta=r2(b[0]), corr=r2(H.r.corr(H.k)), expected=r2(exp), actual=r2(td.r), resid=r2(td.r - exp),
                  resid_sigma=r2((td.r - exp) / float(res.iloc[-250:].std())), n=int(len(H)),
                  n_resid_ge=int((res >= td.r - exp).sum()))
out["tokyo_vs_skhynix"] = rel

# ---------- 2. Index vs breadth: Nikkei -0.49% while TOPIX +0.14% and 125/225 constituents up (reported)
n = px["^N225"].dropna(); nr = n.pct_change() * 100
# TOPIX proxy history: 1306.T daily from prices_jp (to 12/25), and today from the 60m bars
t1306 = jpx["1306.T"].dropna()
x = intr[intr.ticker == "1306.T"].set_index("date").sort_index()
lastbar = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
t1306.loc[ASOF] = float(lastbar.close.iloc[-1])
tr = t1306.pct_change() * 100
NT = pd.DataFrame(dict(n=nr, t=tr)).dropna()
NT = NT[NT.index >= "2005-01-01"]
H = NT[NT.index < ASOF]
td = NT.loc[ASOF]
diff = H.n - H.t
cond = (H.n < 0) & (H.t > 0)
cond2 = (H.n <= td.n) & (H.t >= td.t)
out["nt"] = dict(nt_prev=round(float(n.loc[JPPREV]) / TOPIX["2026-12-25"], 3), nt_today=round(float(n.loc[ASOF]) / TOPIX["2026-12-28"], 3),
                 topix_pct=r2((TOPIX["2026-12-28"] / TOPIX["2026-12-25"] - 1) * 100), n225_pct=r2(nr.loc[ASOF]),
                 n225_chg=r2(n.loc[ASOF] - n.loc[JPPREV]), etf1306_pct_today=r2(td.t),
                 gap_today=r2(td.n - td.t), hist_first=str(H.index[0].date()), n_hist=int(len(H)),
                 n_gap_le_today=int((diff <= td.n - td.t).sum()),
                 n_n_down_t_up=int(cond.sum()), share_n_down_t_up=r2(cond.mean() * 100),
                 n_combo_as_extreme=int(cond2.sum()), last_combo_dates=[str(d.date()) for d in H[cond2].index][-8:],
                 top2_share=r2(165 / -(n.loc[ASOF] - n.loc[JPPREV]) * 100),
                 ex_top2_pct=r2(((n.loc[ASOF] - n.loc[JPPREV]) + 165) / n.loc[JPPREV] * 100),
                 ex_top5_pct=r2(((n.loc[ASOF] - n.loc[JPPREV]) + 274) / n.loc[JPPREV] * 100))
# NT ratio history (Nikkei / 1306 scaled to TOPIX): use the reported TOPIX for today and the 1306 ratio for history
scale = TOPIX["2026-12-25"] / float(t1306.loc[JPPREV])
ntser = (n / (t1306 * scale)).dropna()
ntser = ntser[ntser.index >= "2023-01-01"]
out["nt"]["nt_5d_chg"] = r2(ntser.iloc[-1] - ntser.iloc[-6])


# Breadth: Nikkei down with >50% of constituents up - how common (constituent data to 12/25)
cons = sorted(c for c in jpx.columns if c.endswith(".T") and not c.startswith(("13", "14", "15", "16")) and c not in ("2516.T", "2517.T"))
cr = jpx[cons].pct_change() * 100
cnt = cr.notna().sum(axis=1)
upshare = (cr > 0).sum(axis=1) / cnt * 100
B = pd.DataFrame(dict(up=upshare, n=nr, cnt=cnt)).dropna()
B = B[(B.cnt >= 200) & (B.index >= START)]
today_up = 125 / 225 * 100
sel = B[B.n <= -0.3]
out["breadth"] = dict(today_up_pct=r2(today_up), n_cons=len(cons), n_hist=int(len(B)), first=str(B.index[0].date()),
                      n_down_03=int(len(sel)), n_down_03_up_ge_today=int((sel.up >= today_up).sum()),
                      dates=[str(d.date()) for d in sel[sel.up >= today_up].index][-8:])
# 1306 / 1321 60-minute bars today
bars = {}
for tk in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == tk].set_index("date").sort_index()
    day = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
    pc = float(jpx[tk].dropna().loc[JPPREV])
    bars[tk] = dict(prev_close=r2(pc), open_pct=r2((float(day.open.iloc[0]) / pc - 1) * 100),
                    high_pct=r2((float(day.high.max()) / pc - 1) * 100), low_pct=r2((float(day.low.min()) / pc - 1) * 100),
                    path=[[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2((float(v) / pc - 1) * 100)] for i, v in day.close.items()],
                    vol_day=int(day.volume.sum()))
    dv = x.groupby(x.index.normalize()).volume.sum()
    hist = dv[dv.index < pd.Timestamp(ASOF.date(), tz="UTC")]
    bars[tk]["vol_med20"] = int(hist.iloc[-20:].median())
    bars[tk]["vol_ratio_med20"] = r2(bars[tk]["vol_day"] / bars[tk]["vol_med20"] * 100)
out["bars"] = bars
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_prev=r2(nkd.iloc[-2]), cme_prev_date=str(nkd.index[-2].date()), cme_last=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]),
                  gap=r2(nkd.iloc[-1] - n.loc[ASOF]), open=r2(op["^N225"].loc[ASOF]),
                  open_vs_cme_prev=r2(op["^N225"].loc[ASOF] - nkd.iloc[-2]))
# today's moves for names whose 12/28 close is in margin_report (MUFG, SMFG, Mizuho, MHI, Fujikura, Furukawa) vs 12/25 in prices_jp
mr = json.load(open(D + "margin_report.json"))
mm = {}
for x in mr["top"]:
    t = x["code"] + ".T"
    if t in jpx and JPPREV in jpx[t].dropna().index:
        mm[x["name"]] = r2((x["close"] / jpx[t].loc[JPPREV] - 1) * 100)
out["top_margin_names_d1"] = mm

# ---------- 3. Yen at ~162.9 and the Cuba strike: was it 'risk-off'? Compare haven assets
fx = {}
for t in ["JPY=X", "CHF=X", "DX-Y.NYB", "GC=F", "CL=F", "BZ=F", "ES=F", "NQ=F", "KRW=X", "CNY=X", "TWD=X", "BTC-USD", "^VIX"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    fx[t] = dict(name=idx.get(t, t), date=str(s.index[-1].date()), prev=str(s.index[-2].date()), last=round(float(s.iloc[-1]), 4),
                 d1=r2(r.iloc[-1]), sigma=r2(r.iloc[-1] / r.iloc[-251:-1].std()))
out["haven"] = fx
jy = px["JPY=X"].dropna()
prior = jy[jy.index < ASOF]
higher = prior[prior >= jy.iloc[-1]]
out["yen"] = dict(last=r2(jy.iloc[-1]), last_higher_date=str(higher.index[-1].date()) if len(higher) else None,
                  max_2026=r2(jy[jy.index.year == 2026].max()), max_2026_date=str(jy[jy.index.year == 2026].idxmax().date()),
                  d21=r2((jy.iloc[-1] / jy.iloc[-22] - 1) * 100),
                  around_jul=[[str(d.date()), r2(v)] for d, v in jy[(jy.index >= "2026-07-24") & (jy.index <= "2026-08-07")].items()])
# yen vs Nikkei correlation (same day) last 250 days: does a weaker yen usually lift the Nikkei?
Y = pd.DataFrame(dict(y=jy.pct_change() * 100, n=nr)).dropna()
Y = Y[Y.index < ASOF].iloc[-250:]
b = np.polyfit(Y.y, Y.n, 1)
out["yen"]["corr_250"] = r2(Y.y.corr(Y.n)); out["yen"]["beta_250"] = r2(b[0])
out["yen"]["n225_expected_from_yen"] = r2(b[0] * float((jy.iloc[-1] / jy.iloc[-2] - 1) * 100) + b[1])

# ---------- 4. Korea: KOSPI -2.05% (reported: individuals net sold >2 trn won, foreigners net bought). How unusual is the KOSPI-Nikkei gap?
k = px["^KS11"].dropna(); kr = k.pct_change() * 100
K = pd.DataFrame(dict(k=kr, n=nr)).dropna()
K = K[K.index >= "2015-01-01"]
H = K[K.index < ASOF]
td = K.loc[ASOF]
g = H.k - H.n
out["korea"] = dict(k_d1=r2(td.k), n_d1=r2(td.n), gap=r2(td.k - td.n), n_hist=int(len(H)), n_gap_le=int((g <= td.k - td.n).sum()),
                    gap_sigma=r2((td.k - td.n) / float(g.iloc[-250:].std())),
                    k_from_1219=cum["^KS11"]["from_1219"], k_21d=snap["^KS11"]["d21"],
                    k_open_pct=snap["^KS11"].get("open_pct"), k_low_pct=snap["^KS11"].get("low_pct"))
# ---------- 5. Defensive rotation: high-dividend vs growth in Tokyo (HK reported: tech -3.48%, dividend names up)
mix = {}
for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1545.T", "2558.T", "3350.T", "1570.T", "1357.T"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    if s.index[-1] == ASOF and s.index[-2] == JPPREV:
        mix[t] = dict(name=idx[t], d1=r2(r.loc[ASOF]), vs_topix=r2(r.loc[ASOF] - out["nt"]["topix_pct"]), sigma=r2(r.loc[ASOF] / r.iloc[-251:-1].std()),
                      d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100))
out["risk_mix"] = mix
# high-dividend minus growth spread: how often >= today's spread in history
s1 = px["1489.T"].dropna().pct_change() * 100; s2 = px["2516.T"].dropna().pct_change() * 100
S = (s1 - s2).dropna(); S = S[S.index >= START]
out["risk_mix_spread"] = dict(today=r2(S.iloc[-1]), n_hist=int(len(S) - 1), n_ge=int((S.iloc[:-1] >= S.iloc[-1]).sum()),
                              sigma=r2(S.iloc[-1] / S.iloc[-251:-1].std()))

# ---------- 6. Year-end: 2 sessions left (12/29, 12/30). Nikkei from the 3rd-to-last session close to the last session (2000-2025)
ye = []
for y in range(2000, 2026):
    s = n[n.index.year == y]
    if len(s) < 3:
        continue
    a = s.iloc[-3]; e = s.iloc[-1]
    d0 = (s.iloc[-3] / s.iloc[-4] - 1) * 100
    ye.append([y, str(s.index[-3].date()), r2(d0), r2((e / a - 1) * 100)])
Y = pd.DataFrame(ye, columns=["y", "d0", "d0_ret", "last2"])
out["year_end"] = dict(rows=ye, n=len(Y), n_pos=int((Y.last2 > 0).sum()), median=r2(Y.last2.median()),
                       n_d0_down=int((Y.d0_ret < 0).sum()), n_pos_after_down=int(((Y.d0_ret < 0) & (Y.last2 > 0)).sum()))
s26 = n[n.index.year == 2026]
n25 = n[n.index.year == 2025].iloc[-1]
out["year_end"].update(ytd_2026=r2((n.loc[ASOF] / n25 - 1) * 100), n25_close=r2(n25), high_2026=r2(s26.max()),
                       high_2026_date=str(s26.idxmax().date()), from_high=r2((n.loc[ASOF] / s26.max() - 1) * 100),
                       below_60000_last=str(n[(n.index < ASOF) & (n < 60000)].index[-1].date()))
# three consecutive lower highs/lows/closes (reported 'black three crows')
last4 = pd.DataFrame(dict(o=op["^N225"], h=hi["^N225"], l=lo["^N225"], c=px["^N225"])).dropna().iloc[-4:]
out["year_end"]["last4_ohlc"] = [[str(d.date()), r2(r.o), r2(r.h), r2(r.l), r2(r.c)] for d, r in last4.iterrows()]

# ---------- 7. Margin (stock-level 12/25 application; valuation at 12/28 close)
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
dates = sorted(ms.date.unique())
mh = []
for i in range(max(1, len(dates) - 6), len(dates)):
    a = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    bprev = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(a.index)
    tx, ty = float(a.sum()), float(ms[ms.date == dates[i - 1]]["buy_shs"].sum())
    vx = float(ms[ms.date == dates[i]]["buy_val"].sum()); vy = float(ms[ms.date == dates[i - 1]]["buy_val"].sum())
    mh.append([str(pd.Timestamp(dates[i]).date()), int((a > bprev).sum()), int((a < bprev).sum()), r2((tx / ty - 1) * 100), r2((vx / vy - 1) * 100),
               r2(nr.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = mh
out["margin_top"] = [[x["name"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"], x["close"], x["est_cost"], x["est_pnl_pct"],
                      r2((x["est_cost"] / x["close"] - 1) * 100)] for x in mr["top"]]
out["margin_top_agg"] = mr["top_agg"]
paths = {}
for code, t in [("6857", "6857.T"), ("285A", "285A.T"), ("8035", "8035.T"), ("9984", "9984.T")]:
    kx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").tail(7)
    paths[t] = [[str(d.date()), int(bs), int(ss), r2(px[t].get(d))] for d, bs, ss in kx[["date", "buy_shs", "sell_shs"]].values]
out["margin_paths"] = paths

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
for k_, v_ in out.items():
    if k_ in ("open_today",):
        continue
    print(k_, json.dumps(v_, ensure_ascii=False, default=str)[:3000])
