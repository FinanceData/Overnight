"""검증: 데이터 무결성, 미래참조(look-ahead) 차단, 독립 재계산 대조, 벤치마크·통계 유의성."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import BacktestResult, run_backtest
from .config import INDEX_MA_WINDOWS, VOLUME_WINDOWS
from .data import build_proxy_index
from .features import EXIT_DELISTED, EXIT_NODATA, classify_security, compute_features
from .strategy import StrategyParams, condition_masks, net_returns, select_trades

# ----------------------------------------------------------------------------
# 1. 데이터 무결성
# ----------------------------------------------------------------------------


def data_integrity(raw: pd.DataFrame) -> dict[str, pd.DataFrame | dict]:
    r = raw
    trad = r["Volume"] > 0
    base = r["Close"] - r["Changes"]
    prev_close = r.groupby("Code")["Close"].shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        calc_ratio = (r["Close"] / base - 1) * 100
    ratio_diff = (calc_ratio - r["ChangesRatio"]).abs()
    adj = trad & prev_close.notna() & ((base / prev_close - 1).abs() > 0.001)
    ohlc_bad = trad & ((r["Low"] > r[["Open", "Close"]].min(axis=1)) | (r["High"] < r[["Open", "Close"]].max(axis=1)))
    zero_px = trad & ((r["Open"] <= 0) | (r["High"] <= 0) | (r["Low"] <= 0))
    last_date = r["Date"].max()
    code_last = r.groupby("Code")["Date"].max()
    summary = {
        "행 수": len(r),
        "종목 수": r["Code"].nunique(),
        "기간": f"{r['Date'].min():%Y-%m-%d} ~ {last_date:%Y-%m-%d}",
        "거래일 수": r.loc[trad, "Date"].nunique(),
        "(Date,Code) 중복": int(r.duplicated(["Date", "Code"]).sum()),
        "거래정지 행(거래량 0) 비율": f"{(~trad).mean():.2%}",
        "OHLC 모순 행(저가>시·종가 또는 고가<시·종가)": int(ohlc_bad.sum()),
        "거래 있으나 시/고/저가 0 행": int(zero_px.sum()),
        "등락률 재계산 불일치(>0.05%p)": int((ratio_diff[trad & base.gt(0)] > 0.05).sum()),
        "기준가≠전일종가(기업행위·정지 후 재개)": int(adj.sum()),
        "상장폐지(중도 소멸) 종목": int((code_last < last_date).sum()),
    }
    sec = classify_security(r["Code"], r["Name"], r["Dept"])
    per_year = r.assign(year=r["Date"].dt.year, trad=trad, adj=adj, ohlc_bad=ohlc_bad,
                        common=sec["is_common"].to_numpy(), spac=sec["is_spac"].to_numpy(),
                        reit=sec["is_reit"].to_numpy()).groupby("year").agg(
        행수=("Code", "size"), 종목수=("Code", "nunique"), 거래일=("Date", "nunique"),
        정지행=("trad", lambda s: int((~s).sum())), 기업행위=("adj", "sum"), OHLC모순=("ohlc_bad", "sum"),
        우선주행=("common", lambda s: int((~s).sum())), 스팩행=("spac", "sum"), 리츠행=("reit", "sum"))
    samples = r.loc[adj, ["Date", "Code", "Name", "Close", "Changes", "Stocks"]].assign(
        전일종가=prev_close[adj], 기준가=base[adj]).tail(20)
    return {"summary": summary, "per_year": per_year, "adj_samples": samples,
            "ohlc_samples": r.loc[ohlc_bad, ["Date", "Code", "Name", "Open", "High", "Low", "Close", "Volume"]].head(20)}


def index_crosscheck(raw: pd.DataFrame, index: pd.DataFrame, ma: int = 20) -> tuple[dict, pd.DataFrame]:
    """FDR 공식 지수 vs marcap 시총가중 프록시 지수: 일간수익률 상관·이평 위 판정 일치율."""
    proxy = build_proxy_index(raw)
    out, frames = {}, []
    for mkt in ("KOSPI", "KOSDAQ"):
        if mkt not in index or mkt not in proxy:
            continue
        a = index[mkt].dropna()
        b = proxy[mkt].reindex(a.index).dropna()
        a = a.reindex(b.index)
        ra, rb = a.pct_change(), b.pct_change()
        above_a = a > a.rolling(ma).mean()
        above_b = b > b.rolling(ma).mean()
        valid = a.rolling(ma).mean().notna()
        out[mkt] = {"일간수익률 상관": float(ra.corr(rb)),
                    "일간수익률 평균절대오차(%p)": float((ra - rb).abs().mean() * 100),
                    f"{ma}일선 위 판정 일치율": float((above_a == above_b)[valid].mean())}
        frames.append(pd.DataFrame({"공식지수": a / a.iloc[0], "프록시": b / b.iloc[0], "시장": mkt}))
    return out, pd.concat(frames) if frames else pd.DataFrame()


# ----------------------------------------------------------------------------
# 2. 미래참조 차단 검증 (절단 테스트)
# ----------------------------------------------------------------------------

ENTRY_FEATURE_COLS = (["chg", "close_loc", "is_limit_up"]
                      + [f"vol_ratio_{w}" for w in VOLUME_WINDOWS]
                      + [f"idx_dist_{w}" for w in INDEX_MA_WINDOWS])


def lookahead_truncation_test(raw: pd.DataFrame, index: pd.DataFrame,
                              test_dates: list[pd.Timestamp]) -> pd.DataFrame:
    """D일 이후 데이터를 잘라낸 상태로 다시 계산한 진입 피처 == 전체 데이터 피처 인지 확인.

    진입 피처가 미래 데이터를 참조하면 절단 전후 값이 달라짐 → 불일치 수 > 0.
    """
    full = compute_features(raw, index).set_index(["Date", "Code"])
    rows = []
    for d in test_dates:
        d = pd.Timestamp(d)
        trunc = compute_features(raw[raw["Date"] <= d], index.loc[:d]).set_index(["Date", "Code"])
        a = full.xs(d, level="Date")[ENTRY_FEATURE_COLS]
        b = trunc.xs(d, level="Date")[ENTRY_FEATURE_COLS].reindex(a.index)
        diff = {}
        for col in ENTRY_FEATURE_COLS:
            x, y = a[col].astype(float).to_numpy(), b[col].astype(float).to_numpy()
            same = (np.isclose(x, y, rtol=1e-6, atol=1e-9)) | (np.isnan(x) & np.isnan(y))
            diff[col] = int((~same).sum())
        rows.append({"검증일": d.date(), "종목수": len(a), **diff, "불일치 합계": sum(diff.values())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 3. 독립 재계산 대조 (반복문 기반 단순 구현)
# ----------------------------------------------------------------------------


def naive_signals(raw: pd.DataFrame, index: pd.DataFrame, date: pd.Timestamp,
                  p: StrategyParams) -> pd.DataFrame:
    """벡터화 엔진과 독립적으로, 종목별 반복문으로 해당 일자 신호·수익률 계산."""
    date = pd.Timestamp(date)
    idx_hist = index.loc[:date]
    mkt_ok = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        s = idx_hist[mkt].dropna()
        ma = s.iloc[-p.market_ma:].mean()
        mkt_ok[mkt] = (s.iloc[-1] / ma - 1) > p.market_margin / 100
    day = raw[raw["Date"] == date]
    out = []
    for row in day.itertuples(index=False):
        code = row.Code
        if not str(code).endswith("0") or "스팩" in row.Name or "SPAC" in str(row.Dept):
            continue
        if "리츠" in row.Name and not row.Name.startswith("메리츠"):
            continue
        if row.Volume <= 0 or row.Open <= 0 or row.Market not in p.markets:
            continue
        if row.Close < p.min_price or row.Amount < p.min_amount:
            continue
        limit = 30 if date >= pd.Timestamp("2015-06-15") else 15
        if p.exclude_limit_up and row.ChangesRatio >= limit - 0.5:
            continue
        if not (p.chg_min < row.ChangesRatio <= p.chg_max):
            continue
        if row.High == row.Low or (row.Close - row.Low) / (row.High - row.Low) < p.close_loc_min - 1e-9:
            continue
        hist = raw[(raw["Code"] == code) & (raw["Date"] < date)].tail(p.vol_window)
        if len(hist) < p.vol_window or hist["Volume"].mean() <= 0:
            continue
        vr = row.Volume / hist["Volume"].mean()
        if vr < p.vol_ratio_min:
            continue
        if p.use_market and not mkt_ok[row.Market]:
            continue
        fut = raw[(raw["Code"] == code) & (raw["Date"] > date)]
        fut_t = fut[fut["Volume"] > 0]
        if fut_t.empty:
            ret = np.nan
        else:
            nx = fut_t.iloc[0]
            # 정지 구간 기준가 변동 반영
            between = fut[fut["Date"] < nx["Date"]]
            factor = float(np.prod((between["Close"] / (between["Close"] - between["Changes"])).to_numpy())) \
                if len(between) else 1.0
            ret = nx["Open"] / (nx["Close"] - nx["Changes"]) * factor - 1
        out.append({"Code": code, "Name": row.Name, "vol_ratio": vr, "ret_on": ret})
    df = pd.DataFrame(out, columns=["Code", "Name", "vol_ratio", "ret_on"])
    return df.sort_values("vol_ratio", ascending=False).reset_index(drop=True)


def naive_crosscheck(raw: pd.DataFrame, index: pd.DataFrame, feats: pd.DataFrame,
                     p: StrategyParams, dates: list[pd.Timestamp]) -> pd.DataFrame:
    rows = []
    for d in dates:
        d = pd.Timestamp(d)
        nv = naive_signals(raw, index, d, p)
        pv = p.with_(start=str(d.date()), end=str(d.date()))
        vec = select_trades(feats[feats["Date"] == d], pv)
        vec_codes = set(vec["Code"].astype(str))
        nv_codes = set(nv["Code"].astype(str))
        merged = nv.merge(vec[["Code", "ret_on", f"vol_ratio_{p.vol_window}"]].astype({"Code": str}),
                          on="Code", suffixes=("_naive", "_vec"))
        ret_err = float((merged["ret_on_naive"] - merged["ret_on_vec"]).abs().max()) if len(merged) else 0.0
        vr_err = float((merged["vol_ratio"] - merged[f"vol_ratio_{p.vol_window}"]).abs().max()) if len(merged) else 0.0
        top_n = p.max_positions or len(nv)
        rows.append({"일자": d.date(), "단순구현 신호": len(nv_codes), "엔진 신호": len(vec_codes),
                     "종목 일치": nv_codes == vec_codes,
                     f"상위{top_n} 순서 일치": list(nv["Code"].astype(str)[:top_n]) == list(vec["Code"].astype(str)[:top_n]),
                     "수익률 최대오차": ret_err, "거래량배수 최대오차": vr_err})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. 벤치마크·유의성
# ----------------------------------------------------------------------------


def universe_baseline(feats: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """같은 진입일, 거름망(시장·주가·거래대금)만 통과한 전 종목 동일가중 익일시가 수익."""
    base_p = p.with_(use_chg=False, use_close_loc=False, use_volume=False, use_market=False,
                     exclude_limit_up=False)
    m = np.ones(len(feats), bool)
    for v in condition_masks(feats, base_p).values():
        m &= v
    u = feats.loc[m, ["Date", "ret_on", "ret_oc", "exit_status"]]
    u = u.assign(net=net_returns(u, p))
    return u


def random_selection_test(feats: pd.DataFrame, res: BacktestResult, n_sims: int = 500,
                          seed: int = 42, pool: str = "universe") -> dict:
    """무작위 선택 몬테카를로.

    각 진입일에 전략이 편입한 종목 수 k만큼, 같은 날 pool에서 무작위로 k개 선택.
    pool='universe': 거름망 통과 전 종목 / pool='chg': ①등락률까지 통과 종목
    → 건 평균 순수익률·누적수익률 분포와 전략값 비교(경험적 p-value).
    """
    p = res.params
    if pool == "chg":
        pp = p.with_(use_close_loc=False, use_volume=False, use_market=False)
        m = np.ones(len(feats), bool)
        for v in condition_masks(feats, pp).values():
            m &= v
        u = feats.loc[m, ["Date", "ret_on", "ret_oc", "exit_status"]]
        u = u.assign(net=net_returns(u, p))
    else:
        u = universe_baseline(feats, p)
    sel = res.selected
    k_by_date = sel.groupby("Date", observed=True).size()
    groups = {d: g["net"].to_numpy(float) for d, g in u.groupby("Date", observed=True) if d in k_by_date.index}
    rng = np.random.default_rng(seed)
    w = 1 / p.max_positions if p.max_positions else None
    sim_mean = np.empty(n_sims)
    sim_total = np.empty(n_sims)
    dates = [d for d in k_by_date.index if d in groups]
    for s in range(n_sims):
        all_r, log_eq = [], 0.0
        for d in dates:
            arr = groups[d]
            k = min(int(k_by_date[d]), len(arr))
            pick = arr[rng.choice(len(arr), size=k, replace=False)]
            all_r.append(pick)
            wt = w if w else 1 / k
            log_eq += np.log1p(wt * pick.sum())
        cat = np.concatenate(all_r)
        sim_mean[s] = cat.mean()
        sim_total[s] = np.expm1(log_eq)
    strat_mean = float(sel["net"].mean())
    strat_total = float(res.metrics["누적수익률"])
    return {
        "sim_mean": sim_mean, "sim_total": sim_total,
        "strategy_mean": strat_mean, "strategy_total": strat_total,
        "p_mean": float((np.sum(sim_mean >= strat_mean) + 1) / (n_sims + 1)),
        "p_total": float((np.sum(sim_total >= strat_total) + 1) / (n_sims + 1)),
        "pool_mean": float(u.loc[u["Date"].isin(dates), "net"].mean()),
    }


def significance(res: BacktestResult, n_boot: int = 2000, seed: int = 7) -> dict:
    """거래·기간 수익률 t-검정, 부트스트랩 신뢰구간, 승률 이항검정."""
    tr = res.selected["net"].to_numpy(float)
    per = res.periods
    pr = per.loc[per["n_pos"] > 0, "ret"].to_numpy(float)
    out = {}
    if len(tr) > 2:
        t, pv = stats.ttest_1samp(tr, 0.0, alternative="greater")
        out["건 평균 t값"], out["건 평균 p값(단측)"] = float(t), float(pv)
    if len(pr) > 2:
        t, pv = stats.ttest_1samp(pr, 0.0, alternative="greater")
        out["기간 평균 t값"], out["기간 평균 p값(단측)"] = float(t), float(pv)
        wins = int((pr > 0).sum())
        out["기간 승률 이항검정 p값(H0=50%)"] = float(stats.binomtest(wins, len(pr), 0.5, alternative="greater").pvalue)
        rng = np.random.default_rng(seed)
        boot = rng.choice(pr, size=(n_boot, len(pr)), replace=True).mean(axis=1)
        out["기간 평균 95% CI"] = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
        out["_boot"] = boot
    return out


def slippage_sensitivity(feats: pd.DataFrame, p: StrategyParams,
                         values=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    """편도 슬리피지(매수·매도 동일) 증가에 따른 성과 변화 = 실전 체결 리스크 손익분기점."""
    trades = select_trades(feats, p)
    rows = []
    from .backtest import build_periods, entry_calendar
    from .metrics import performance

    cal = entry_calendar(feats, p)
    years = (cal[-1] - cal[0]).days / 365.25 + 1 / 52
    for s in values:
        q = p.with_(slippage_entry=s, slippage_exit=s)
        t = trades.assign(net=net_returns(trades, q))
        per = build_periods(t, cal)
        m = performance(per, t[t["selected"]], years, len(cal) / years)
        rows.append({"편도 슬리피지(%)": s, "건평균수익률": m["건평균수익률"], "건승률": m["건승률"],
                     "기간승률": m["기간승률"], "CAGR": m["CAGR"], "MDD": m["MDD"], "Sharpe": m["Sharpe"]})
    return pd.DataFrame(rows)


def exit_status_report(res: BacktestResult) -> pd.DataFrame:
    from .features import EXIT_STATUS_LABEL

    s = res.selected
    t = s.groupby("exit_status").agg(거래수=("Code", "size"), 평균순수익=("net", "mean"))
    t.index = [EXIT_STATUS_LABEL.get(i, i) for i in t.index]
    return t


__all__ = [
    "data_integrity", "index_crosscheck", "lookahead_truncation_test", "naive_signals",
    "naive_crosscheck", "universe_baseline", "random_selection_test", "significance",
    "slippage_sensitivity", "exit_status_report", "EXIT_DELISTED", "EXIT_NODATA", "run_backtest",
]
