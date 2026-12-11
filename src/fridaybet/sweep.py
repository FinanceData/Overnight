"""파라미터 스윕(Parameter Sweep)·워크포워드."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from .backtest import entry_calendar, run_backtest
from .strategy import StrategyParams, signal_mask

# 스윕 가능 파라미터: (라벨, 기본 후보값, 완화 방향)
#   'min' → 후보 중 최소가 가장 느슨, 'max' → 최대가 가장 느슨,
#   'off' → 신호 집합을 바꾸는 범주형(사전 필터에서 해당 조건 해제), None → 신호 무관
SWEEPABLE: dict[str, tuple[str, list, str | None]] = {
    "chg_min": ("① 등락률 하한(%)", [0, 1, 2, 3, 4, 5, 7], "min"),
    "chg_max": ("① 등락률 상한(%)", [10, 15, 20, 25, 29], "max"),
    "close_loc_min": ("② 고가마감 기준", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], "min"),
    "vol_ratio_min": ("③ 거래량 배수", [1.5, 2, 2.5, 3, 4, 5, 7], "min"),
    "vol_window": ("③ 거래량 평균 기간", [5, 10, 20, 60], "off"),
    "market_ma": ("④ 지수 이평 기간", [5, 10, 20, 60, 120], "off"),
    "market_margin": ("④ 지수 이격 여유(%)", [-2, -1, 0, 1, 2], "min"),
    "min_amount": ("거래대금 하한(원)", [5e8, 1e9, 3e9, 1e10, 3e10], "min"),
    "min_price": ("주가 하한(원)", [500, 1000, 2000, 5000], "min"),
    "max_positions": ("최대 보유 종목(0=전체)", [1, 3, 5, 10, 0], None),
    "rank_by": ("순위 기준", ["vol_ratio", "chg", "Amount", "close_loc"], None),
    "cost_roundtrip": ("왕복 비용(%)", [0.1, 0.25, 0.4], None),
    "slippage_entry": ("매수 슬리피지(%)", [0, 0.1, 0.2, 0.3, 0.5], None),
    "slippage_exit": ("매도 슬리피지(%)", [0, 0.1, 0.2, 0.3, 0.5], None),
    "entry_weekdays": ("진입 요일", [(0,), (1,), (2,), (3,), (4,)], "off"),
    "exit_at": ("청산 시점", ["open", "close"], None),
    "use_chg": ("① 사용", [True, False], "off"),
    "use_close_loc": ("② 사용", [True, False], "off"),
    "use_volume": ("③ 사용", [True, False], "off"),
    "use_market": ("④ 사용", [True, False], "off"),
}

OBJECTIVES = ["CAGR", "Sharpe", "Calmar", "건평균수익률", "기간승률", "MDD", "누적수익률", "Sortino"]

_OFF_MAP = {
    "vol_window": {"use_volume": False},
    "market_ma": {"use_market": False},
    "use_chg": {"use_chg": False},
    "use_close_loc": {"use_close_loc": False},
    "use_volume": {"use_volume": False},
    "use_market": {"use_market": False},
}


def relaxed_params(base: StrategyParams, grid: dict[str, list]) -> StrategyParams:
    """스윕 전체 조합의 신호 합집합을 포함하는 느슨한 파라미터(사전 필터용)."""
    kw: dict = {}
    for k, vals in grid.items():
        mode = SWEEPABLE.get(k, (None, None, None))[2]
        if mode == "min":
            kw[k] = min(vals)
        elif mode == "max":
            kw[k] = max(vals)
        elif k == "entry_weekdays":
            kw[k] = tuple(sorted({d for v in vals for d in v}))
            kw["week_last"] = False
        elif mode == "off":
            kw.update(_OFF_MAP[k])
    return base.with_(**kw)


def expand_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(grid[k] for k in keys))]


def run_sweep(feats: pd.DataFrame, base: StrategyParams, grid: dict[str, list],
              progress: Callable[[float, str], None] | None = None,
              keep_equity: bool = False) -> tuple[pd.DataFrame, dict]:
    """그리드 전 조합 백테스트. 반환: (조합별 지표 DataFrame, {조합idx: 자산곡선})."""
    combos = expand_grid(grid)
    relaxed = relaxed_params(base, grid)
    sub = feats.loc[signal_mask(feats, relaxed)]
    cal_cache: dict = {}
    rows, curves = [], {}
    t0 = time.time()
    for i, c in enumerate(combos):
        p = base.with_(**c)
        key = (p.entry_weekdays, p.week_last, p.start, p.end)
        if key not in cal_cache:
            cal_cache[key] = entry_calendar(feats, p)
        r = run_backtest(sub, p, cal=cal_cache[key])
        row = {k: (str(v) if isinstance(v, tuple) else v) for k, v in c.items()}
        row.update(r.metrics)
        rows.append(row)
        if keep_equity:
            curves[i] = (1 + r.periods["ret"]).cumprod()
        if progress:
            progress((i + 1) / len(combos), f"{i + 1}/{len(combos)} ({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows), curves


def neighborhood_stability(res: pd.DataFrame, keys: list[str], metric: str) -> pd.DataFrame:
    """각 조합의 그리드 이웃(각 축 ±1칸) 평균 지표 — 고립된 최적점(과최적화) 식별용."""
    if not keys:
        return res.assign(**{f"{metric}_이웃평균": res[metric]})
    levels = {k: sorted(res[k].unique(), key=lambda x: (str(type(x)), x)) for k in keys}
    pos = {k: {v: i for i, v in enumerate(levels[k])} for k in keys}
    coords = np.array([[pos[k][v] for k, v in zip(keys, row, strict=True)]
                       for row in res[keys].itertuples(index=False)])
    vals = res[metric].to_numpy(float)
    out = np.empty(len(res))
    for i, c in enumerate(coords):
        near = np.all(np.abs(coords - c) <= 1, axis=1)
        out[i] = np.nanmean(vals[near])
    return res.assign(**{f"{metric}_이웃평균": out})


def walk_forward(feats: pd.DataFrame, base: StrategyParams, grid: dict[str, list],
                 objective: str = "Sharpe", train_years: int = 3, test_years: int = 1,
                 first_year: int | None = None, last_year: int | None = None,
                 min_trades: int = 30,
                 progress: Callable[[float, str], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """롤링 워크포워드: 학습 구간 최적 조합 → 다음 구간 표본외 적용.

    반환: (구간별 선택 결과, 표본외 기간 수익률 연결)
    """
    y0 = first_year or pd.Timestamp(base.start).year
    y1 = last_year or pd.Timestamp(base.end).year
    folds = []
    y = y0
    while y + train_years <= y1:
        folds.append((y, y + train_years - 1, y + train_years, min(y + train_years + test_years - 1, y1)))
        y += test_years
    rows, oos = [], []
    combos = expand_grid(grid)
    relaxed = relaxed_params(base, grid)
    span = feats.loc[feats["Date"].dt.year.between(y0, y1)]
    sub = span.loc[signal_mask(span, relaxed.with_(start=f"{y0}-01-01", end=f"{y1}-12-31"))]
    for fi, (a, b, c, d) in enumerate(folds):
        tr_start, tr_end = max(f"{a}-01-01", base.start), f"{b}-12-31"
        te_start, te_end = f"{c}-01-01", min(f"{d}-12-31", base.end)
        best, best_val, best_m = None, -np.inf, None
        for combo in combos:
            p = base.with_(start=tr_start, end=tr_end, **combo)
            m = run_backtest(sub, p, cal=entry_calendar(feats, p)).metrics
            v = m[objective]  # MDD는 음수이므로 클수록(0에 가까울수록) 좋음 → 그대로 최대화
            if m["거래수"] >= min_trades and v == v and v > best_val:
                best, best_val, best_m = combo, v, m
        if best is None:
            continue
        pt = base.with_(start=te_start, end=te_end, **best)
        rt = run_backtest(sub, pt, cal=entry_calendar(feats, pt))
        pd_def = base.with_(start=te_start, end=te_end)
        rdef = run_backtest(feats, pd_def, cal=entry_calendar(feats, pd_def))
        row = {"fold": fi + 1, "학습": f"{a}~{b}", "검증": f"{c}~{d}",
               **{f"선택:{k}": str(v) for k, v in best.items()},
               f"학습 {objective}": best_m[objective],
               f"검증 {objective}": rt.metrics[objective],
               "검증 CAGR": rt.metrics["CAGR"], "검증 MDD": rt.metrics["MDD"],
               "검증 기간승률": rt.metrics["기간승률"], "검증 거래수": rt.metrics["거래수"],
               "기본값 검증 CAGR": rdef.metrics["CAGR"]}
        rows.append(row)
        oos.append(rt.periods.assign(fold=fi + 1, default_ret=rdef.periods["ret"].reindex(rt.periods.index)))
        if progress:
            progress((fi + 1) / len(folds), f"fold {fi + 1}/{len(folds)}")
    oos_df = pd.concat(oos) if oos else pd.DataFrame()
    if len(oos_df):
        oos_df["equity"] = (1 + oos_df["ret"]).cumprod()
        oos_df["default_equity"] = (1 + oos_df["default_ret"].fillna(0)).cumprod()
    return pd.DataFrame(rows), oos_df
