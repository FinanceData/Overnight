"""백테스트 엔진: 진입일별 포트폴리오 → 자산곡선·지표."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import drawdown, performance
from .strategy import StrategyParams, entry_day_mask, select_trades


@dataclass
class BacktestResult:
    params: StrategyParams
    trades: pd.DataFrame      # 신호 전체(selected 플래그 포함)
    periods: pd.DataFrame     # 진입 가능일별 ret, n_pos, n_signals, equity, dd
    metrics: dict

    @property
    def selected(self) -> pd.DataFrame:
        return self.trades[self.trades["selected"]]


def entry_calendar(feats: pd.DataFrame, p: StrategyParams) -> pd.DatetimeIndex:
    """기간 내 진입 가능일(요일 조건 충족 거래일) 목록."""
    d = feats[["Date", "weekday", "is_week_last"]].drop_duplicates("Date")
    d = d[(d["Date"] >= pd.Timestamp(p.start)) & (d["Date"] <= pd.Timestamp(p.end))]
    d = d[entry_day_mask(d, p)]
    return pd.DatetimeIndex(d["Date"].sort_values())


def build_periods(trades: pd.DataFrame, cal: pd.DatetimeIndex, capital: float = 1.0) -> pd.DataFrame:
    sel = trades[trades["selected"]]
    if len(sel):
        g = sel.assign(wn=sel["weight"] * sel["net"]).groupby("Date", observed=True)
        agg = pd.DataFrame({"ret": g["wn"].sum(), "n_pos": g.size(),
                            "exit_date": g["exit_date"].max()})
        nsig = trades.groupby("Date", observed=True).size().rename("n_signals")
        agg = agg.join(nsig)
    else:
        agg = pd.DataFrame(columns=["ret", "n_pos", "exit_date", "n_signals"])
    per = agg.reindex(cal)
    per["ret"] = per["ret"].astype(float).fillna(0.0)
    per["n_pos"] = per["n_pos"].fillna(0).astype(int)
    per["n_signals"] = per["n_signals"].fillna(0).astype(int)
    per.index.name = "Date"
    per["equity"] = capital * (1 + per["ret"]).cumprod()
    per["dd"] = drawdown(pd.concat([pd.Series([capital]), per["equity"]])).iloc[1:].to_numpy()
    return per


def run_backtest(feats: pd.DataFrame, p: StrategyParams, capital: float = 1e7,
                 cal: pd.DatetimeIndex | None = None) -> BacktestResult:
    trades = select_trades(feats, p)
    cal = entry_calendar(feats, p) if cal is None else cal
    per = build_periods(trades, cal, capital)
    if len(cal) > 1:
        years = (cal[-1] - cal[0]).days / 365.25 + 1 / 52
    else:
        years = np.nan
    ppy = len(cal) / years if years and years > 0 else 52
    m = performance(per, trades[trades["selected"]], years, ppy)
    m["최종자산"] = float(per["equity"].iloc[-1]) if len(per) else capital
    return BacktestResult(p, trades, per, m)


def yearly_table(res: BacktestResult) -> pd.DataFrame:
    per = res.periods
    sel = res.selected
    y = per.groupby(per.index.year)
    out = pd.DataFrame({
        "수익률": y["ret"].apply(lambda r: (1 + r).prod() - 1),
        "기간수": y.size(),
        "거래기간": y["n_pos"].apply(lambda s: (s > 0).sum()),
        "기간승률": y.apply(lambda d: (d.loc[d["n_pos"] > 0, "ret"] > 0).mean(), include_groups=False),
        "MDD": y["ret"].apply(lambda r: drawdown(pd.concat([pd.Series([1.0]), (1 + r).cumprod()])).min()),
    })
    if len(sel):
        ys = sel.groupby(sel["Date"].dt.year)
        out["거래수"] = ys.size()
        out["건평균"] = ys["net"].mean()
        out["건승률"] = ys["net"].apply(lambda s: (s > 0).mean())
    out.index.name = "연도"
    return out


def monthly_returns(res: BacktestResult) -> pd.DataFrame:
    per = res.periods
    m = per["ret"].groupby([per.index.year, per.index.month]).apply(lambda r: (1 + r).prod() - 1)
    t = m.unstack()
    t.index.name, t.columns.name = "연도", "월"
    return t


def rolling_win_rate(res: BacktestResult, window: int = 52) -> pd.DataFrame:
    """최근 window 진입일 기준 롤링 기간승률(거래 기간만)·롤링 수익률."""
    per = res.periods
    active = per["n_pos"] > 0
    win = (per["ret"] > 0) & active
    out = pd.DataFrame({
        "rolling_win": win.rolling(window).sum() / active.rolling(window).sum(),
        "rolling_ret": (1 + per["ret"]).rolling(window).apply(np.prod, raw=True) - 1,
    })
    return out
