"""성과 지표."""

from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1


def max_consecutive(mask: np.ndarray) -> int:
    best = cur = 0
    for x in mask:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def performance(periods: pd.DataFrame, trades: pd.DataFrame, years: float,
                periods_per_year: float) -> dict:
    """periods: 진입일별 포트폴리오 수익률(ret, n_pos), trades: 편입 거래(net).

    - 주(기간) 승률: 거래가 있었던 기간 중 포트폴리오 수익률 > 0 비율
    - 건 승률: 편입 거래 중 순수익률 > 0 비율
    """
    ret = periods["ret"].to_numpy(float)
    active = periods["n_pos"].to_numpy() > 0
    eq = np.cumprod(1 + ret)
    total = eq[-1] - 1 if len(eq) else 0.0
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
    eq_s = pd.Series(np.r_[1.0, eq])
    mdd = float(drawdown(eq_s).min()) if len(eq) else 0.0
    sd = ret.std(ddof=1) if len(ret) > 1 else np.nan
    downside = ret[ret < 0]
    dsd = np.sqrt((downside ** 2).sum() / len(ret)) if len(ret) else np.nan
    sharpe = ret.mean() / sd * np.sqrt(periods_per_year) if sd and sd > 0 else np.nan
    sortino = ret.mean() / dsd * np.sqrt(periods_per_year) if dsd and dsd > 0 else np.nan
    a = ret[active]
    tn = trades["net"].to_numpy(float) if len(trades) else np.array([])
    gains, losses = tn[tn > 0].sum(), -tn[tn < 0].sum()
    return {
        "기간수": int(len(ret)),
        "거래기간수": int(active.sum()),
        "거래기간비율": float(active.mean()) if len(ret) else np.nan,
        "기간승률": float((a > 0).mean()) if len(a) else np.nan,
        "기간평균수익률": float(a.mean()) if len(a) else np.nan,
        "거래수": int(len(tn)),
        "건승률": float((tn > 0).mean()) if len(tn) else np.nan,
        "건평균수익률": float(tn.mean()) if len(tn) else np.nan,
        "건중앙수익률": float(np.median(tn)) if len(tn) else np.nan,
        "손익비(PF)": float(gains / losses) if losses > 0 else np.nan,
        "평균보유종목": float(periods.loc[active, "n_pos"].mean()) if active.any() else 0.0,
        "누적수익률": float(total),
        "CAGR": float(cagr),
        "MDD": mdd,
        "연변동성": float(sd * np.sqrt(periods_per_year)) if sd == sd else np.nan,
        "Sharpe": float(sharpe),
        "Sortino": float(sortino),
        "Calmar": float(cagr / abs(mdd)) if mdd < 0 and cagr == cagr else np.nan,
        "최대연속손실기간": max_consecutive(a <= 0) if len(a) else 0,
        "최고기간": float(a.max()) if len(a) else np.nan,
        "최저기간": float(a.min()) if len(a) else np.nan,
        "년수": float(years),
    }


PCT_KEYS = {"거래기간비율", "기간승률", "기간평균수익률", "건승률", "건평균수익률", "건중앙수익률",
            "누적수익률", "CAGR", "MDD", "연변동성", "최고기간", "최저기간"}


def format_metrics(m: dict) -> pd.DataFrame:
    rows = []
    for k, v in m.items():
        if isinstance(v, float) and k in PCT_KEYS:
            s = f"{v * 100:,.2f}%" if v == v else "-"
        elif isinstance(v, float):
            s = f"{v:,.2f}" if v == v else "-"
        else:
            s = f"{v:,}"
        rows.append((k, s))
    return pd.DataFrame(rows, columns=["지표", "값"])
