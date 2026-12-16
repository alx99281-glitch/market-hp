"""分析の視点 2026-12-17 号 (対象: 2026-12-16 NY引け)
1. マイクロン決算(12/17引け後)前: 過去13回の決算翌日の値動きと、オプションの織り込み(報道値)の比較、関連銘柄の連動
2. SOX +5%以上の日が高値から-20%以下で起きた後(2000年以降)
3. S&P500採用銘柄のうち52週高値から-20%以下の比率(「ステルス弱気相場」)
4. アップルとメモリ株の関係(リターン相関の変化)
"""
import json
import numpy as np
import pandas as pd

OUT = "insights/data/analysis/2026-12-17.json"
d = pd.read_parquet("/tmp/market-data/daily.parquet")
c = d.pivot(index="date", columns="ticker", values="close")
o = d.pivot(index="date", columns="ticker", values="open")
res = {}


def r2(x, n=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


# ---------- 1. マイクロン決算 ----------
# 決算発表日(引け後)は報道・過去の発表から推定。反応日はその翌営業日。2026年3月は推定
earn = ["2023-09-27", "2023-12-20", "2024-03-20", "2024-06-26", "2024-09-25", "2024-12-18",
        "2025-03-20", "2025-06-25", "2025-09-23", "2025-12-17", "2026-03-18", "2026-06-24", "2026-09-30"]
peers = ["MU", "SNDK", "WDC", "STX", "^SOX", "NVDA", "AAPL", "285A.T", "6857.T", "8035.T", "000660.KS", "005930.KS"]
rows = []
for e in earn:
    t = pd.Timestamp(e)
    row = {"report": e}
    for p in peers:
        s = c[p].dropna()
        after = s.index[s.index > t]
        if len(after) == 0 or t not in s.index:
            # アジア市場は発表日の翌営業日(現地)の反応
            prev = s.index[s.index <= t]
            if len(after) and len(prev):
                row[p] = r2((s[after[0]] / s[prev[-1]] - 1) * 100)
            continue
        row[p] = r2((s[after[0]] / s[t] - 1) * 100)
        if p == "MU":
            row["MU_date"] = str(after[0].date())
            row["MU_gap"] = r2((o["MU"][after[0]] / s[t] - 1) * 100)
            i = s.index.get_loc(t)
            row["MU_pre5"] = r2((s.iloc[i] / s.iloc[i - 5] - 1) * 100)
            j = s.index.get_loc(after[0])
            row["MU_post20"] = r2((s.iloc[min(j + 19, len(s) - 1)] / s[t] - 1) * 100) if j + 19 < len(s) else None
    rows.append(row)
df = pd.DataFrame(rows)
mu = df["MU"].astype(float)
res["mu_earnings"] = {
    "events": rows,
    "n": int(len(mu)),
    "abs_median": r2(mu.abs().median()),
    "abs_mean": r2(mu.abs().mean()),
    "n_over_11_78": int((mu.abs() >= 11.78).sum()),
    "n_up": int((mu > 0).sum()),
    "n_down": int((mu < 0).sum()),
    "last8_down": int((mu.tail(8) < 0).sum()),
}
for p in ["SNDK", "WDC", "STX", "^SOX", "AAPL", "285A.T", "6857.T", "8035.T", "000660.KS", "005930.KS"]:
    x = df[["MU", p]].dropna().astype(float)
    if len(x) >= 4:
        res["mu_earnings"][f"same_sign_{p}"] = f"{int((np.sign(x['MU']) == np.sign(x[p])).sum())}/{len(x)}"
        res["mu_earnings"][f"corr_{p}"] = r2(x.corr().iloc[0, 1])
s = c["MU"].dropna()
res["mu_now"] = {
    "close": r2(s.iloc[-1]), "chg_1d": r2((s.iloc[-1] / s.iloc[-2] - 1) * 100),
    "high": r2(s.max()), "high_date": str(s.idxmax().date()),
    "from_high": r2((s.iloc[-1] / s.max() - 1) * 100),
    "since_last_report": r2((s.iloc[-1] / s[pd.Timestamp("2026-09-30")] - 1) * 100),
    "chg_5d": r2((s.iloc[-1] / s.iloc[-6] - 1) * 100),
    "since_1208": r2((s.iloc[-1] / s[pd.Timestamp("2026-12-08")] - 1) * 100),
    "ytd": r2((s.iloc[-1] / s[s.index < "2026-01-01"].iloc[-1] - 1) * 100),
}
# 決算前5日の上昇と反応
x = df[["MU_pre5", "MU"]].dropna().astype(float)
res["mu_pre5_vs_reaction"] = {
    "corr": r2(x.corr().iloc[0, 1]),
    "pre5_up_gt5": x[x.MU_pre5 > 5].to_dict("records"),
}
for p in ["SNDK", "WDC", "STX", "AMD", "NVDA", "DELL", "HPQ", "AAPL", "TSM", "285A.T", "6857.T", "8035.T"]:
    ss = c[p].dropna()
    res["mu_now"][f"{p}_1d"] = r2((ss.iloc[-1] / ss.iloc[-2] - 1) * 100)

# ---------- 2. SOX +5% in drawdown ----------
sox = c["^SOX"].dropna()
rs = sox.pct_change()
dd = sox / sox.rolling(252, min_periods=1).max() - 1
mask = (rs >= 0.05) & (dd.shift(1) <= -0.2)
ev = sox[mask].index
f = {h: sox.shift(-h) / sox - 1 for h in (5, 20, 60)}
tab = pd.DataFrame({"r": rs[ev], "dd_prev": dd.shift(1)[ev], **{f"f{h}": f[h][ev] for h in f}})
uncond = {f"f{h}_all_median": r2(f[h].dropna().median() * 100) for h in f}
uncond.update({f"f{h}_all_up": r2((f[h].dropna() > 0).mean() * 100, 1) for h in f})


def summ(t):
    out = {"n": int(len(t))}
    for h in (5, 20, 60):
        x = t[f"f{h}"].dropna()
        out[f"f{h}_n"] = int(len(x))
        out[f"f{h}_median"] = r2(x.median() * 100)
        out[f"f{h}_up"] = int((x > 0).sum())
    return out


res["sox"] = {
    "last": r2(sox.iloc[-1]), "chg_1d": r2(rs.iloc[-1] * 100), "high": r2(sox.max()),
    "high_date": str(sox.idxmax().date()), "dd_prev": r2(dd.shift(1).iloc[-1] * 100),
    "dd_now": r2(dd.iloc[-1] * 100),
    "all": summ(tab.iloc[:-1]),
    "since2009": summ(tab[(tab.index >= "2009-06-01")].iloc[:-1]),
    "y2026": {str(k.date()): {"r": r2(v.r * 100), "dd": r2(v.dd_prev * 100), "f5": r2(v.f5 * 100), "f20": r2(v.f20 * 100)}
              for k, v in tab[tab.index >= "2026-01-01"].iterrows()},
    "by_year_count": tab.groupby(tab.index.year).size().to_dict(),
    "unconditional": uncond,
}
res["sox"]["by_year_count"] = {str(k): int(v) for k, v in res["sox"]["by_year_count"].items()}
# 2026年の+5%日のあと、次の安値
lows = {}
for k in tab[tab.index >= "2026-01-01"].index[:-1]:
    after = sox[sox.index > k]
    lows[str(k.date())] = {"min_after": r2((after.min() / sox[k] - 1) * 100), "min_date": str(after.idxmin().date())}
res["sox"]["y2026_after_min"] = lows

# ---------- 3. breadth ----------
p = pd.read_parquet("daily-review/data/prices.parquet")
pc = p.pivot(index="date", columns="ticker", values="close")
pc = pc.drop(columns=[x for x in pc.columns if x in ("QUAL", "SPY", "RSP")], errors="ignore")
hi = pc.rolling(252, min_periods=200).max()
ddp = pc / hi - 1
valid = ddp.notna().sum(axis=1)
share20 = ((ddp <= -0.2).sum(axis=1) / valid * 100).where(valid > 400)
share10 = ((ddp <= -0.1).sum(axis=1) / valid * 100).where(valid > 400)
last = share20.dropna().index[-1]
spx = c["^GSPC"].dropna()
spx_dd = spx / spx.rolling(252, min_periods=1).max() - 1
res["breadth"] = {
    "date": str(last.date()), "n": int(valid[last]),
    "share_le_-20": r2(share20[last], 1), "share_le_-10": r2(share10[last], 1),
    "spx_dd": r2(spx_dd[last] * 100),
    "share20_max": r2(share20.max(), 1), "share20_max_date": str(share20.idxmax().date()),
    "share20_on_1106": r2(share20.get(pd.Timestamp("2026-11-06")), 1),
    "share20_on_1030": r2(share20.get(pd.Timestamp("2026-10-30")), 1),
    "share20_on_1006": r2(share20.get(pd.Timestamp("2026-10-06")), 1),
    "share20_2025_04_08": r2(share20.get(pd.Timestamp("2025-04-08")), 1),
    "share20_first_avail": str(share20.dropna().index[0].date()),
}
mx = share20.resample("ME").max().dropna()
res["breadth"]["monthly_max_2026"] = {str(k.date())[:7]: r2(v, 1) for k, v in mx[mx.index >= "2026-01-01"].items()}
# 等加重(採用銘柄の単純平均)と時価総額加重の差: 10/6以降
r_eq = pc.pct_change().loc["2026-10-07":last].mean(axis=1)
res["breadth"]["eq_since_1006"] = r2(((1 + r_eq).prod() - 1) * 100)
res["breadth"]["spx_since_1006"] = r2((spx[last] / spx[pd.Timestamp("2026-10-06")] - 1) * 100)
res["breadth"]["rsp_since_1006"] = r2((c["RSP"][last] / c["RSP"][pd.Timestamp("2026-10-06")] - 1) * 100)
# 比率と指数ドローダウンの差の推移
gap = (share20 - (-spx_dd.reindex(share20.index) * 100)).dropna()
res["breadth"]["latest_when_spx_dd_gt_-5_share20"] = r2(share20[(spx_dd.reindex(share20.index) > -0.05)].loc["2026-10-01":].max(), 1)

# ---------- 4. アップルとメモリ ----------
rr = c[["AAPL", "MU", "SNDK", "DELL", "HPQ", "^GSPC", "^SOX"]].pct_change()
out = {}
for a, b in [("AAPL", "MU"), ("AAPL", "^SOX"), ("DELL", "MU"), ("HPQ", "MU")]:
    x = rr[[a, b]].dropna()
    roll = x[a].rolling(60).corr(x[b])
    out[f"{a}_{b}"] = {
        "corr60_now": r2(roll.iloc[-1]),
        "corr60_median_2015_2024": r2(roll.loc["2015":"2024"].median()),
        "corr60_min_since2015": r2(roll.loc["2015":].min()), "corr60_min_date": str(roll.loc["2015":].idxmin().date()),
        "corr250_now": r2(x[a].rolling(250).corr(x[b]).iloc[-1]),
    }
# 相対リターン
for k, (s0, s1) in {"ytd": ("2025-12-31", None), "since_0624": ("2026-06-24", None), "since_1006": ("2026-10-06", None)}.items():
    out[k] = {t: r2((c[t].dropna().iloc[-1] / c[t].dropna()[:s0].iloc[-1] - 1) * 100) for t in ["AAPL", "MU", "DELL", "HPQ", "SNDK", "^GSPC"]}
# MUが+5%以上の日にAAPLはどうだったか(2026年と2023-2025年)
big = rr[rr["MU"] >= 0.05]
for per, sl in {"2023_2025": ("2023-01-01", "2025-12-31"), "2026": ("2026-01-01", "2026-12-31")}.items():
    b = big.loc[sl[0]:sl[1]]
    out[f"mu_up5_{per}"] = {"n": int(len(b)), "aapl_median": r2(b["AAPL"].median() * 100),
                            "aapl_down": int((b["AAPL"] < 0).sum()),
                            "aapl_minus_spx_median": r2((b["AAPL"] - b["^GSPC"]).median() * 100),
                            "dell_median": r2(b["DELL"].median() * 100)}
res["apple_memory"] = out

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
