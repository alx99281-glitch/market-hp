"""Japan & Asia edition 2026-12-30 (Wed, 大納会 = last Tokyo session of 2026): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-30 10:12 UTC, manually triggered because the
scheduled data was from 02:14 UTC, i.e. before the Tokyo close). Open today: Tokyo (last day of the year), Korea (last day of
the year), Taiwan, Hong Kong, Shanghai, India, Singapore, Australia, Indonesia, Malaysia, Thailand.
US 12/29 (Tue): Dow -25.98 to 50,455.94, Nasdaq -0.61% to 24,936.33, Micron -4.54% (reported) - higher long rates, AI/export-control worries.
Reported today: Nikkei +304.65 to 61,060.46, TOPIX +24.83 to 3,981.45 (+0.63%), Prime 748 up / 739 down / 61 unch,
turnover ~6.013 trn yen, Growth 250 712.52 (+3.03pt); constituents 149 up / 74 down / 2 unch; Fast Retailing ~+31,
Recruit ~+29 index points, TEL ~-42 (kabutan / Fisco). Top sectors: marine transport, transport equipment, info & comm.
daily-review/data/prices_jp.parquet ends 12/29, so constituent-level analysis of today is limited to the reported breadth and to the
names carried in daily.parquet / margin_report.json (whose 'close' is the 12/30 close). Margin by stock: 12/29 application date.
CNY=X is flat 12/18-12/29 in the data and then jumps on 12/30, so it is not used.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-30")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-30.json"
TOPIX = {"2026-12-29": 3956.62, "2026-12-30": 3981.45}
NIKKEI_2025_CLOSE = 50339.48  # reported (Reuters via nippon.com search result) - cross-checked with data below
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

idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合", "000300.SS": "CSI300",
       "^NSEI": "Nifty50", "^BSESN": "SENSEX", "^STI": "STI", "^JKSE": "インドネシア", "^KLSE": "マレーシア", "^AXJO": "ASX200",
       "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "2330.TW": "TSMC",
       "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "285A.T": "キオクシア", "4062.T": "イビデン", "9984.T": "ソフトバンクG",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "3350.T": "メタプラネット",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア",
       "DX-Y.NYB": "ドル指数", "EURUSD=X": "ユーロドル", "AUDUSD=X": "豪ドル",
       "NKD=F": "CME日経先物", "ES=F": "S&P500先物", "NQ=F": "ナスダック100先物", "GC=F": "金先物", "SI=F": "銀先物", "PL=F": "プラチナ先物",
       "HG=F": "銅先物", "CL=F": "WTI", "NG=F": "天然ガス", "BTC-USD": "ビットコイン", "^VIX": "VIX", "^SOX": "SOX", "MU": "マイクロン",
       "SNDK": "サンディスク", "WDC": "WD", "^TNX": "米10年金利"}
snap = {}
for t, name in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    if len(s) < 30:
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    snap[t] = dict(name=name, last_date=str(s.index[-1].date()), prev_date=str(s.index[-2].date()), close=r2(s.iloc[-1]),
                   prev_close=r2(s.iloc[-2]), d1=r2(cur), prev_d1=r2(r.iloc[-2]), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
    d = s.index[-1]
    if t in op and d in op[t].index and not np.isnan(op[t].get(d, np.nan)):
        snap[t].update(open_pct=r2((op[t].loc[d] / s.iloc[-2] - 1) * 100), high_pct=r2((hi[t].loc[d] / s.iloc[-2] - 1) * 100),
                       low_pct=r2((lo[t].loc[d] / s.iloc[-2] - 1) * 100), open_to_close=r2((s.iloc[-1] / op[t].loc[d] - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Memory split: Kioxia up vs SK hynix / Samsung / Micron down. How unusual, by same-day regression?
mem = {}
k = (px["285A.T"].pct_change() * 100)
for ref in ["000660.KS", "005930.KS", "MU", "SNDK"]:
    rr = px[ref].pct_change() * 100
    if ref in ("MU", "SNDK"):
        # align Tokyo day t with the last US session strictly before t
        us = rr.dropna()
        al = pd.Series({dt: us[us.index < dt].iloc[-1] if (us.index < dt).any() else np.nan for dt in k.dropna().index})
    else:
        al = rr.reindex(k.index)
    df = pd.concat([k, al], axis=1, keys=["k", "x"]).dropna()
    hist = df[df.index < ASOF]
    b, a = np.polyfit(hist["x"], hist["k"], 1)
    resid = hist["k"] - (a + b * hist["x"])
    today = df.loc[ASOF] if ASOF in df.index else None
    if today is None:
        continue
    pred = a + b * today["x"]
    mem[ref] = dict(n=int(len(hist)), beta=r2(b), corr=r2(hist[["k", "x"]].corr().iloc[0, 1]), ref_today=r2(today["x"]),
                    kioxia_today=r2(today["k"]), pred=r2(pred), resid=r2(today["k"] - pred),
                    resid_sigma=r2((today["k"] - pred) / resid.std()),
                    n_resid_ge=int((resid >= today["k"] - pred).sum()))
# days Kioxia >= +3% while SK hynix <= -2%
df = pd.concat([k, px["000660.KS"].pct_change() * 100, px["005930.KS"].pct_change() * 100], axis=1, keys=["k", "h", "s"]).dropna()
sel = df[(df["k"] >= 3) & (df["h"] <= -2)]
mem["kioxia_up3_skh_dn2_days"] = [str(x.date()) for x in sel.index]
mem["n_common_days"] = int(len(df))
# Tokyo chip names today
mem["today"] = {t: r2((px[t].dropna().iloc[-1] / px[t].dropna().iloc[-2] - 1) * 100) for t in
                ["285A.T", "6857.T", "8035.T", "4062.T", "9984.T", "000660.KS", "005930.KS", "2330.TW"]}
mem["mu_1229"] = r2((px["MU"].dropna().iloc[-1] / px["MU"].dropna().iloc[-2] - 1) * 100)
mem["mu_last_date"] = str(px["MU"].dropna().index[-1].date())
mem["sox_1229"] = r2((px["^SOX"].dropna().iloc[-1] / px["^SOX"].dropna().iloc[-2] - 1) * 100)
# Kioxia vs SK hynix since 12/19 and YTD
for t in ["285A.T", "000660.KS", "005930.KS", "MU", "6857.T", "8035.T"]:
    s = px[t].dropna()
    mem.setdefault("path", {})[t] = dict(since_1219=r2((s.iloc[-1] / s[s.index <= "2026-12-19"].iloc[-1] - 1) * 100),
                                          ytd=r2((s.iloc[-1] / s[s.index <= "2025-12-31"].iloc[-1] - 1) * 100),
                                          from_peak=r2((s.iloc[-1] / s[s.index >= "2026-01-01"].max() - 1) * 100),
                                          peak_date=str(s[s.index >= "2026-01-01"].idxmax().date()))
out["memory_split"] = mem

# ---------- 2. 大納会: last-day returns 2000-2026, conditional on prior day >= +1%; annual point/percent change
n = px["^N225"].dropna()
rows = []
for y in range(2000, 2027):
    s = n[n.index.year == y]
    if len(s) < 3:
        continue
    prev_year_close = n[n.index.year == y - 1].iloc[-1] if (n.index.year == y - 1).any() else np.nan
    rows.append(dict(year=y, last_day=str(s.index[-1].date()), last_ret=r2((s.iloc[-1] / s.iloc[-2] - 1) * 100),
                     prev_ret=r2((s.iloc[-2] / s.iloc[-3] - 1) * 100), close=r2(s.iloc[-1]),
                     year_pts=r2(s.iloc[-1] - prev_year_close), year_pct=r2((s.iloc[-1] / prev_year_close - 1) * 100),
                     high=r2(s.max()), high_date=str(s.idxmax().date()), dd_from_high=r2((s.iloc[-1] / s.max() - 1) * 100)))
yd = pd.DataFrame(rows)
past = yd[yd.year < 2026]
cur = yd[yd.year == 2026].iloc[0].to_dict()
ook = dict(cur=cur, n_years=int(len(past)), n_up=int((past.last_ret > 0).sum()), median=r2(past.last_ret.median()),
           n_up_incl_2026=int((yd.last_ret > 0).sum()), n_years_incl=int(len(yd)),
           prior_ge1=past[past.prev_ret >= 1][["year", "prev_ret", "last_ret"]].to_dict("records"),
           last_ret_rank=int((past.last_ret >= cur["last_ret"]).sum()),
           top_year_pts=yd.sort_values("year_pts", ascending=False).head(5)[["year", "year_pts", "year_pct"]].to_dict("records"),
           year_close_rank=int((yd.close >= cur["close"]).sum()),
           check_2025_close=r2(n[n.index.year == 2025].iloc[-1]),
           years_dd_ge10=yd[yd.dd_from_high <= -10][["year", "year_pct", "dd_from_high"]].to_dict("records"))
# first trading day of the next year after an up last-day (2000-2025)
fd = []
for y in past.year:
    s = n[n.index.year == y + 1]
    if len(s) == 0:
        continue
    fd.append(dict(year=int(y), last_ret=float(past[past.year == y].last_ret.iloc[0]),
                   next_first=r2((s.iloc[0] / n[n.index.year == y].iloc[-1] - 1) * 100)))
fd = pd.DataFrame(fd)
ook["next_first_median_all"] = r2(fd.next_first.median())
ook["next_first_up_n"] = int((fd.next_first > 0).sum())
ook["next_first_n"] = int(len(fd))
ook["next_first_after_up_last"] = dict(n=int((fd.last_ret > 0).sum()), up=int(((fd.last_ret > 0) & (fd.next_first > 0)).sum()),
                                      median=r2(fd[fd.last_ret > 0].next_first.median()))
out["ookami"] = ook

# ---------- 3. Asia 2026 'strong first half, weak second half': YTD, H1, H2, peak, drawdown (local and USD ETFs)
yr = {}
for t, name in [("^N225", "日経平均"), ("^KS11", "KOSPI"), ("^TWII", "台湾加権"), ("^HSI", "ハンセン"), ("000001.SS", "上海総合"),
                ("^NSEI", "Nifty50"), ("^STI", "STI"), ("^JKSE", "インドネシア"), ("^KLSE", "マレーシア"), ("^AXJO", "ASX200"),
                ("EWJ", "日本ETF(ドル)"), ("EWY", "韓国ETF(ドル)"), ("EWT", "台湾ETF(ドル)"), ("MCHI", "中国ETF(ドル)"), ("INDA", "インドETF(ドル)"),
                ("EIDO", "インドネシアETF(ドル)"), ("VNM", "ベトナムETF(ドル)"), ("EWS", "シンガポールETF(ドル)"), ("ACWI", "全世界株ACWI(ドル)"),
                ("JPY=X", "ドル円"), ("KRW=X", "ドルウォン")]:
    if t not in px:
        continue
    s = px[t].dropna()
    base = s[s.index <= "2025-12-31"].iloc[-1]
    h1 = s[s.index <= "2026-06-30"].iloc[-1]
    s26 = s[s.index >= "2026-01-01"]
    yr[t] = dict(name=name, last_date=str(s.index[-1].date()), ytd=r2((s.iloc[-1] / base - 1) * 100), h1=r2((h1 / base - 1) * 100),
                 h2=r2((s.iloc[-1] / h1 - 1) * 100), peak_date=str(s26.idxmax().date()), peak_ytd=r2((s26.max() / base - 1) * 100),
                 from_peak=r2((s.iloc[-1] / s26.max() - 1) * 100))
out["year"] = yr
# Did H1 winners give back most? correlation of h1 and h2 across local indices
loc = pd.DataFrame({t: v for t, v in yr.items() if not t.endswith("=X") and t in
                    ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^JKSE", "^KLSE", "^AXJO"]}).T
out["year_h1_h2_corr"] = r2(loc[["h1", "h2"]].astype(float).corr().iloc[0, 1])

# ---------- 4. Tokyo today: index vs breadth vs rotation; intraday path; NT; high-dividend ETF high
tk = {}
tk["nt_prev"] = r2(px["^N225"].loc["2026-12-29"] / TOPIX["2026-12-29"])
tk["nt_today"] = round(float(px["^N225"].loc[ASOF] / TOPIX["2026-12-30"]), 3)
tk["nt_prev3"] = round(float(px["^N225"].loc["2026-12-29"] / TOPIX["2026-12-29"]), 3)
tk["topix_d1"] = r2((TOPIX["2026-12-30"] / TOPIX["2026-12-29"] - 1) * 100)
tk["prime_up_ratio"] = r2(748 / (748 + 739 + 61) * 100)
tk["n225_up_ratio"] = r2(149 / 225 * 100)
# history of constituent up-ratio on days Nikkei rose 0.3-0.7% (from prices_jp; up to 12/29)
cons = [c for c in jpx.columns if not c.startswith("1") or len(c) > 6]
cons = [c for c in jpx.columns if c not in ("1306.T", "1321.T", "2516.T", "2517.T") and not c.startswith("16")]
cr = jpx[cons].pct_change()
upr = (cr > 0).sum(axis=1) / cr.notna().sum(axis=1) * 100
nk = px["^N225"].dropna().pct_change() * 100
both = pd.concat([upr, nk], axis=1, keys=["upr", "nk"]).dropna()
both = both[both.index >= "2023-09-01"]
band = both[(both.nk >= 0.3) & (both.nk <= 0.7)]
tk["upr_hist_band"] = dict(n=int(len(band)), median=r2(band.upr.median()), p25=r2(band.upr.quantile(0.25)))
tk["n_constituents_hist"] = len(cons)
# 1306 (TOPIX ETF) vs 1321 (Nikkei ETF) 60-minute path today (UTC 00:00 = 09:00 JST)
it = intr[intr["date"] >= "2026-12-30"].pivot_table(index="date", columns="ticker", values="close")[["1306.T", "1321.T"]].dropna()
prev = intr[(intr["date"] < "2026-12-30") & (intr["date"] >= "2026-12-29")].pivot_table(index="date", columns="ticker", values="close")[["1306.T", "1321.T"]].dropna().iloc[-1]
path = ((it / prev - 1) * 100).round(2)
tk["intraday_path"] = {str(i.tz_convert("Asia/Tokyo").strftime("%H:%M")): {c: float(path.loc[i, c]) for c in path.columns} for i in path.index}
# high-dividend ETF: highest since? (data from 2017)
s = px["1489.T"].dropna()
s = s[s.index >= "2017-02-14"]  # the first two rows (2017-02-09/10) are on a different price basis
tk["hd50"] = dict(close=r2(s.iloc[-1]), d1=r2((s.iloc[-1] / s.iloc[-2] - 1) * 100), is_max=bool(s.iloc[-1] >= s.max()),
                  max=r2(s.max()), max_date=str(s.idxmax().date()),
                  first_date=str(s.index[0].date()), ytd=r2((s.iloc[-1] / s[s.index <= "2025-12-31"].iloc[-1] - 1) * 100))
s = px["2516.T"].dropna()
tk["growth250etf"] = dict(d1=r2((s.iloc[-1] / s.iloc[-2] - 1) * 100), d3=r2((s.iloc[-1] / s.iloc[-4] - 1) * 100))
# NKD=F vs cash
tk["nkd_minus_cash"] = r2(px["NKD=F"].loc[ASOF] - px["^N225"].loc[ASOF])
# Japan relative to Korea: today and since 12/19
tk["nikkei_minus_kospi_today"] = r2(snap["^N225"]["d1"] - snap["^KS11"]["d1"])
out["tokyo"] = tk

# ---------- 5. Margin: on 12/29 (rally day) did margin buyers cut positions? Nikkei-225 constituents with prices_jp
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
ms["tk"] = ms["code"].str[:4] + ".T"
bs = ms.pivot_table(index="date", columns="tk", values="buy_shs")
bv = ms.pivot_table(index="date", columns="tk", values="buy_val")
common = [c for c in cons if c in bs.columns]
chg = (bs[common].pct_change() * 100).replace([np.inf, -np.inf], np.nan)
dates = [d for d in bs.index if d >= pd.Timestamp("2026-12-16")]
pr = (jpx[common].pct_change() * 100)
mg = {}
for d in dates:
    c = chg.loc[d].dropna()
    p = pr.loc[d].reindex(c.index) if d in pr.index else pd.Series(dtype=float)
    mg[str(d.date())] = dict(median_buy_chg=r2(c.median()), share_down=r2((c < 0).mean() * 100), n=int(len(c)),
                             nikkei=r2(nk.get(d, np.nan)), up_ratio=r2(upr.get(d, np.nan)))
out["margin_daily_n225"] = mg
# 12/29: by pnl bucket (cost = buy_val/buy_shs on 12/28, vs 12/29 close)
d0, d1 = pd.Timestamp("2026-12-28"), pd.Timestamp("2026-12-29")
cost = (bv.loc[d0, common] / bs.loc[d0, common])
pnl = (jpx.loc[d1, common] / cost - 1) * 100
c29 = chg.loc[d1, common]
p29 = pr.loc[d1, common]
dfm = pd.concat([pnl, c29, p29, bv.loc[d0, common]], axis=1, keys=["pnl", "chg", "ret", "val"]).dropna()
dfm = dfm[dfm.val > 5e8]
buckets = {"含み損20%超": dfm[dfm.pnl <= -20], "含み損0〜20%": dfm[(dfm.pnl > -20) & (dfm.pnl <= 0)], "含み益": dfm[dfm.pnl > 0]}
mg["by_pnl_1229"] = {k2: dict(n=int(len(v)), median_buy_chg=r2(v.chg.median()), median_ret=r2(v.ret.median())) for k2, v in buckets.items()}
up = dfm[dfm.ret > 0]
mg["up_stocks_1229"] = dict(n=int(len(up)), median_buy_chg=r2(up.chg.median()), share_down=r2((up.chg < 0).mean() * 100),
                            corr_ret_chg=r2(dfm[["ret", "chg"]].corr().iloc[0, 1]))
# prior up days with up-ratio >= 70% since stock-daily history: median buy change
hist_days = []
for d in bs.index:
    if d not in upr.index or d == d1:
        continue
    if upr.get(d, 0) >= 70:
        c = chg.loc[d].dropna()
        hist_days.append(dict(date=str(d.date()), up_ratio=r2(upr[d]), median_buy_chg=r2(c.median())))
mg["broad_up_days"] = hist_days
# whole-market buy shares change
tot = ms.groupby("date")["buy_shs"].sum()
mg["total_buy_shs_chg"] = {str(d.date()): r2((tot.loc[d] / tot.shift(1).loc[d] - 1) * 100) for d in tot.index[-8:]}
out["margin"] = mg

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "snapshot"}, ensure_ascii=False, default=str)[:12000])
