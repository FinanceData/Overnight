"""전략 상세 분석: 요일 비교, 조건 기여도(ablation), 구간별 성과, 조건 깔때기."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import WEEKDAY_KR
from .strategy import StrategyParams, condition_masks, net_returns, select_trades

SUMMARY_KEYS = ["거래기간수", "기간승률", "건평균수익률", "건승률", "거래수", "CAGR", "MDD", "Sharpe", "최종자산"]


def weekday_comparison(feats: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    rows = []
    for d in range(5):
        r = run_backtest(feats, p.with_(entry_weekdays=(d,), week_last=False))
        rows.append({"진입요일": WEEKDAY_KR[d], **{k: r.metrics[k] for k in SUMMARY_KEYS}})
    r = run_backtest(feats, p.with_(week_last=True))
    rows.append({"진입요일": "주 마지막 거래일", **{k: r.metrics[k] for k in SUMMARY_KEYS}})
    r = run_backtest(feats, p.with_(entry_weekdays=(0, 1, 2, 3, 4), week_last=False))
    rows.append({"진입요일": "매일", **{k: r.metrics[k] for k in SUMMARY_KEYS}})
    return pd.DataFrame(rows).set_index("진입요일")


ABLATION = {
    "①등락률": "use_chg",
    "②고가마감": "use_close_loc",
    "③거래량": "use_volume",
    "④시장필터": "use_market",
}


def ablation(feats: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """조건 하나씩 제거(leave-one-out) & 하나만 사용(only-one) 성과 비교."""
    rows = [{"구성": "전체 조건(기준)", **_m(feats, p)}]
    for label, key in ABLATION.items():
        rows.append({"구성": f"− {label} 제거", **_m(feats, p.with_(**{key: False}))})
    for label, key in ABLATION.items():
        kw = {k: False for k in ABLATION.values()}
        kw[key] = True
        rows.append({"구성": f"{label}만 사용", **_m(feats, p.with_(**kw))})
    rows.append({"구성": "조건 없음(거름망만)", **_m(feats, p.with_(**{k: False for k in ABLATION.values()}))})
    return pd.DataFrame(rows).set_index("구성")


def _m(feats, p):
    r = run_backtest(feats, p)
    return {k: r.metrics[k] for k in SUMMARY_KEYS}


def condition_funnel(feats: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """진입일 기준 조건 누적 통과 종목 수(일평균)·통과 종목의 익일시가 평균 순수익."""
    masks = condition_masks(feats, p)
    order = list(masks)
    base = masks["기간"] & masks["진입요일"]
    n_days = feats.loc[base, "Date"].nunique()
    rows = []
    cum = base.copy()
    net = net_returns(feats, p).to_numpy()
    for k in order:
        if k in ("기간", "진입요일"):
            continue
        cum = cum & masks[k]
        valid = cum & masks["청산확정"]
        rows.append({"조건(누적)": k, "총 통과 건수": int(cum.sum()),
                     "진입일당 평균": cum.sum() / max(n_days, 1),
                     "평균 순수익률": float(np.nanmean(net[valid])) if valid.any() else np.nan,
                     "승률": float((net[valid] > 0).mean()) if valid.any() else np.nan})
    return pd.DataFrame(rows).set_index("조건(누적)")


BUCKETS = {
    "chg": ("① 등락률(%)", "use_chg", [0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30]),
    "close_loc": ("② 고가마감도", "use_close_loc", [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]),
    "vol_ratio": ("③ 거래량 배수", "use_volume", [0, 1, 1.5, 2, 3, 4, 5, 7, 10, 20, np.inf]),
    "idx_dist": ("④ 지수 이평 이격(%)", "use_market", [-np.inf, -5, -3, -2, -1, 0, 1, 2, 3, 5, np.inf]),
    "Amount": ("거래대금(억원)", None, [0, 10, 20, 50, 100, 300, 1000, np.inf]),
    "Close": ("주가(원)", None, [0, 1000, 2000, 5000, 10000, 20000, 50000, np.inf]),
    "Marcap": ("시가총액(억원)", None, [0, 500, 1000, 3000, 10000, 50000, np.inf]),
}


def bucket_analysis(feats: pd.DataFrame, p: StrategyParams, var: str) -> pd.DataFrame:
    """var 조건만 해제한 신호 집합을 var 구간별로 나눠 성과 비교 — 임계값의 근거 확인."""
    label, use_key, bins = BUCKETS[var]
    q = p.with_(**{use_key: False}) if use_key else p
    if var == "Amount":
        q = q.with_(min_amount=0)
    if var == "Close":
        q = q.with_(min_price=0)
    t = select_trades(feats, q.with_(max_positions=0))
    if t.empty:
        return pd.DataFrame()
    if var == "vol_ratio":
        x = t[f"vol_ratio_{p.vol_window}"].astype(float)
    elif var == "idx_dist":
        x = t[f"idx_dist_{p.market_ma}"].astype(float) * 100
    elif var in ("Amount", "Marcap"):
        x = t[var].astype(float) / 1e8 if var == "Amount" else t[var].astype(float) / 1e8
    else:
        x = t[var].astype(float)
    cut = pd.cut(x, bins, right=False)
    g = t.groupby(cut, observed=True)["net"]
    out = pd.DataFrame({"건수": g.size(), "평균 순수익률": g.mean(), "중앙값": g.median(),
                        "승률": g.apply(lambda s: (s > 0).mean()), "표준편차": g.std()})
    out["t값"] = out["평균 순수익률"] / (out["표준편차"] / np.sqrt(out["건수"]))
    out.index = out.index.astype(str)
    out.index.name = label
    return out


def rank_analysis(feats: pd.DataFrame, p: StrategyParams, max_rank: int = 15) -> pd.DataFrame:
    t = select_trades(feats, p.with_(max_positions=0))
    t = t[t["rank"] <= max_rank]
    g = t.groupby("rank")["net"]
    return pd.DataFrame({"건수": g.size(), "평균 순수익률": g.mean(), "승률": g.apply(lambda s: (s > 0).mean())})


def group_analysis(trades: pd.DataFrame, by: str) -> pd.DataFrame:
    g = trades.groupby(by, observed=True)["net"]
    return pd.DataFrame({"건수": g.size(), "평균 순수익률": g.mean(), "승률": g.apply(lambda s: (s > 0).mean()),
                         "합계 기여": g.sum()})


def exit_variant_comparison(feats: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    rows = []
    for ex, label in (("open", "익일 시가 매도(기본)"), ("close", "익일 종가 매도")):
        r = run_backtest(feats, p.with_(exit_at=ex))
        rows.append({"청산": label, **{k: r.metrics[k] for k in SUMMARY_KEYS}})
    return pd.DataFrame(rows).set_index("청산")


def market_split(feats: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    rows = []
    for mk in (("KOSPI", "KOSDAQ"), ("KOSPI",), ("KOSDAQ",)):
        r = run_backtest(feats, p.with_(markets=mk))
        rows.append({"시장": "+".join(mk), **{k: r.metrics[k] for k in SUMMARY_KEYS}})
    return pd.DataFrame(rows).set_index("시장")
