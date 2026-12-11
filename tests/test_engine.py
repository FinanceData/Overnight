"""엔진 단위 테스트 (합성 데이터) + 실데이터 통합 테스트(marcap 있을 때)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fridaybet.backtest import run_backtest
from fridaybet.features import EXIT_DELAYED, EXIT_DELISTED, EXIT_NODATA, EXIT_NORMAL, compute_features
from fridaybet.metrics import performance
from fridaybet.strategy import StrategyParams, select_trades
from fridaybet.sweep import relaxed_params, run_sweep
from fridaybet.validation import lookahead_truncation_test, naive_signals


def make_raw(n_days: int = 60, codes=("000010", "000020", "000030"), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    for ci, code in enumerate(codes):
        close = 10_000.0
        for d in dates:
            base = close
            close = round(base * (1 + rng.normal(0, 0.02)))
            o = round(base * (1 + rng.normal(0, 0.005)))
            h, lo = max(o, close) * 1.01, min(o, close) * 0.99
            vol = float(rng.integers(100_000, 200_000))
            rows.append(dict(Date=d, Code=code, Name=f"종목{ci}", Market="KOSPI" if ci % 2 == 0 else "KOSDAQ",
                             Dept="", Open=o, High=h, Low=lo, Close=close, Changes=close - base,
                             ChangesRatio=round((close / base - 1) * 100, 2), Volume=vol, Amount=vol * close,
                             Marcap=close * 1e7, Stocks=10_000_000))
    df = pd.DataFrame(rows).sort_values(["Code", "Date"]).reset_index(drop=True)
    num = ["Open", "High", "Low", "Close", "Changes", "Volume", "Amount", "Marcap"]
    df[num] = df[num].astype(float)
    return df


def make_index(dates, trend: float = 1.0) -> pd.DataFrame:
    x = np.linspace(100, 100 * (1 + 0.2 * trend), len(dates))
    return pd.DataFrame({"KOSPI": x, "KOSDAQ": x}, index=pd.DatetimeIndex(dates, name="Date"))


@pytest.fixture
def raw():
    return make_raw()


def test_volume_ratio_excludes_today(raw):
    idx = make_index(raw["Date"].unique())
    f = compute_features(raw, idx)
    g = raw[raw["Code"] == "000010"].reset_index(drop=True)
    i = 30
    expected = g.loc[i, "Volume"] / g.loc[i - 20:i - 1, "Volume"].mean()
    got = f[(f["Code"] == "000010")].reset_index(drop=True).loc[i, "vol_ratio_20"]
    assert got == pytest.approx(expected, rel=1e-9)
    # 처음 20행은 이력 부족 → NaN
    assert f[f["Code"] == "000010"]["vol_ratio_20"].iloc[:20].isna().all()


def test_close_loc_and_overnight_return(raw):
    idx = make_index(raw["Date"].unique())
    f = compute_features(raw, idx)
    g = raw[raw["Code"] == "000020"].reset_index(drop=True)
    fg = f[f["Code"] == "000020"].reset_index(drop=True)
    i = 10
    cl = (g.loc[i, "Close"] - g.loc[i, "Low"]) / (g.loc[i, "High"] - g.loc[i, "Low"])
    assert fg.loc[i, "close_loc"] == pytest.approx(cl)
    assert fg.loc[i, "ret_on"] == pytest.approx(g.loc[i + 1, "Open"] / g.loc[i, "Close"] - 1)
    assert fg.loc[i, "exit_status"] == EXIT_NORMAL
    assert fg["exit_status"].iloc[-1] == EXIT_NODATA


def test_corporate_action_adjusted_by_base_price(raw):
    """t+1에 1:2 분할: 시가·기준가 모두 절반 → 수정 수익률은 분할 영향 없음."""
    raw = raw.copy()
    g = raw.index[raw["Code"] == "000010"]
    i, j = g[30], g[31]
    prev_close = raw.at[i, "Close"]
    raw.loc[g[31]:g[-1], ["Open", "High", "Low", "Close"]] /= 2
    raw.at[j, "Changes"] = raw.at[j, "Close"] - prev_close / 2  # 기준가 = 전일종가/2
    f = compute_features(raw, make_index(raw["Date"].unique()))
    r = f.loc[f["Code"] == "000010"].reset_index(drop=True).loc[30, "ret_on"]
    assert r == pytest.approx(raw.at[j, "Open"] / (prev_close / 2) - 1)
    assert abs(r) < 0.1


def test_halt_delayed_exit_and_delisting(raw):
    raw = raw.copy()
    g = raw.index[raw["Code"] == "000030"]
    # 31~33행 거래정지(거래량 0, 가격 유지)
    for k in (31, 32, 33):
        raw.loc[g[k], ["Volume", "Amount"]] = 0
        raw.loc[g[k], ["Open", "High", "Low"]] = 0
        raw.loc[g[k], "Close"] = raw.at[g[30], "Close"]
        raw.loc[g[k], "Changes"] = 0
    raw.loc[g[34], "Changes"] = raw.at[g[34], "Close"] - raw.at[g[30], "Close"]
    # 000020은 40일째에 상장폐지
    raw = raw[~((raw["Code"] == "000020") & (raw["Date"] > raw["Date"].unique()[40]))]
    f = compute_features(raw.reset_index(drop=True), make_index(raw["Date"].unique()))
    f3 = f[f["Code"] == "000030"].reset_index(drop=True)
    assert f3.loc[30, "exit_status"] == EXIT_DELAYED
    assert f3.loc[30, "exit_lag"] == 4
    assert f3.loc[30, "ret_on"] == pytest.approx(raw.at[g[34], "Open"] / raw.at[g[30], "Close"] - 1)
    f2 = f[f["Code"] == "000020"]
    assert f2["exit_status"].iloc[-1] == EXIT_DELISTED


def test_lookahead_truncation_synthetic(raw):
    idx = make_index(raw["Date"].unique())
    out = lookahead_truncation_test(raw, idx, [raw["Date"].unique()[35], raw["Date"].unique()[50]])
    assert out["불일치 합계"].sum() == 0


def _force_signals(raw, day_idx: int, codes: dict[str, float]):
    """지정 일자에 조건 충족하도록 가격·거래량 조작. codes: {code: 거래량배수}"""
    raw = raw.copy()
    d = raw["Date"].unique()[day_idx]
    for code, mult in codes.items():
        i = raw.index[(raw["Code"] == code) & (raw["Date"] == d)][0]
        prev = raw.at[i, "Close"] - raw.at[i, "Changes"]
        close = round(prev * 1.06)
        raw.loc[i, ["Close", "High", "Low", "Open"]] = [close, close, prev * 0.99, prev]
        raw.at[i, "Changes"] = close - prev
        raw.at[i, "ChangesRatio"] = 6.0
        hist = raw[(raw["Code"] == code) & (raw["Date"] < d)].tail(20)["Volume"].mean()
        raw.at[i, "Volume"] = hist * mult
        raw.at[i, "Amount"] = hist * mult * close
        # 다음날 기준가 일관성 유지
        j = i + 1
        if j in raw.index and raw.at[j, "Code"] == code:
            raw.at[j, "Changes"] = raw.at[j, "Close"] - close
    return raw, pd.Timestamp(d)


def test_selection_rank_weight_and_naive_match():
    raw = make_raw(codes=("000010", "000020", "000030", "000040"))
    # 금요일 찾기
    dates = pd.DatetimeIndex(raw["Date"].unique())
    fri = [i for i, d in enumerate(dates) if d.day_of_week == 4 and i > 25][0]
    raw, d = _force_signals(raw, fri, {"000010": 4.0, "000020": 6.0, "000030": 3.5})
    idx = make_index(dates)
    f = compute_features(raw, idx)
    p = StrategyParams(start=str(d.date()), end=str(d.date()), max_positions=2, cost_roundtrip=0.0)
    t = select_trades(f, p)
    assert list(t["Code"]) == ["000020", "000010", "000030"]
    assert list(t["selected"]) == [True, True, False]
    assert t["weight"].tolist() == [0.5, 0.5, 0.0]
    nv = naive_signals(raw, idx, d, p)
    assert list(nv["Code"]) == list(t["Code"])
    np.testing.assert_allclose(nv["ret_on"].to_numpy(), t["ret_on"].to_numpy(), rtol=1e-6)
    r = run_backtest(f, p)
    assert r.periods["ret"].iloc[0] == pytest.approx(0.5 * t["ret_on"].iloc[0] + 0.5 * t["ret_on"].iloc[1], rel=1e-6)
    # 시장 필터: 지수 하락 추세면 신호 없음
    f_down = compute_features(raw, make_index(dates, trend=-1.0))
    assert select_trades(f_down, p).empty


def test_costs_and_slippage():
    t = pd.DataFrame({"ret_on": [0.01], "ret_oc": [0.0], "exit_status": [EXIT_NORMAL]})
    from fridaybet.strategy import net_returns

    p = StrategyParams(cost_roundtrip=0.25, slippage_entry=0.1, slippage_exit=0.2)
    expected = 1.01 * (1 - 0.002) / (1 + 0.001) - 1 - 0.0025
    assert net_returns(t, p).iloc[0] == pytest.approx(expected)


def test_metrics_mdd_cagr():
    per = pd.DataFrame({"ret": [0.1, -0.5, 0.2, 0.0], "n_pos": [1, 1, 1, 0]})
    trades = pd.DataFrame({"net": [0.1, -0.5, 0.2]})
    m = performance(per, trades, years=1.0, periods_per_year=4)
    assert m["누적수익률"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert m["MDD"] == pytest.approx(-0.5)
    assert m["기간승률"] == pytest.approx(2 / 3)
    assert m["거래기간수"] == 3


def test_relaxed_params_superset():
    base = StrategyParams()
    grid = {"chg_min": [2, 4], "vol_ratio_min": [2, 5], "market_ma": [10, 60], "entry_weekdays": [(3,), (4,)]}
    r = relaxed_params(base, grid)
    assert r.chg_min == 2 and r.vol_ratio_min == 2 and r.use_market is False
    assert r.entry_weekdays == (3, 4)


# ---------------------------------------------------------------------------
# 실데이터 통합 테스트
# ---------------------------------------------------------------------------

def _real_feats():
    try:
        from fridaybet.data import available_years
        from fridaybet.features import load_or_build_features

        yrs = available_years()
    except FileNotFoundError:
        pytest.skip("marcap 데이터 없음")
    return load_or_build_features(max(2012, yrs[0]), yrs[-1])[0]


@pytest.mark.slow
def test_reproduces_notion_claims():
    f = _real_feats()
    r0 = run_backtest(f, StrategyParams(max_positions=0))
    m = r0.metrics
    assert abs(m["거래기간수"] - 364) <= 10
    assert abs(m["기간승률"] - 0.723) < 0.02
    assert abs(m["건평균수익률"] - 0.0062) < 0.0008
    assert abs(m["건승률"] - 0.536) < 0.02
    assert abs(m["MDD"] - (-0.09)) < 0.02
    r5 = run_backtest(f, StrategyParams())
    assert abs(r5.metrics["MDD"] - (-0.043)) < 0.015


@pytest.mark.slow
def test_sweep_matches_direct_backtest():
    f = _real_feats()
    base = StrategyParams()
    grid = {"chg_min": [2, 3], "vol_ratio_min": [2.5, 3], "market_ma": [20, 60]}
    res, _ = run_sweep(f, base, grid)
    for row in res.itertuples():
        direct = run_backtest(f, base.with_(chg_min=row.chg_min, vol_ratio_min=row.vol_ratio_min,
                                            market_ma=row.market_ma)).metrics
        assert row.CAGR == pytest.approx(direct["CAGR"], rel=1e-9)
        assert row.거래수 == direct["거래수"]


def test_neighborhood_stability():
    from fridaybet.sweep import neighborhood_stability

    res = pd.DataFrame({"a": [1, 1, 2, 2, 3, 3], "b": [10, 20, 10, 20, 10, 20], "m": [1.0, 2, 3, 4, 5, 6]})
    out = neighborhood_stability(res, ["a", "b"], "m")
    # (a=1,b=10) 이웃: a∈{1,2}, b∈{10,20} → 1,2,3,4 평균
    assert out.loc[0, "m_이웃평균"] == pytest.approx(2.5)
    assert out.loc[5, "m_이웃평균"] == pytest.approx((3 + 4 + 5 + 6) / 4)


@pytest.mark.slow
def test_walk_forward_runs_and_is_out_of_sample():
    from fridaybet.sweep import walk_forward

    f = _real_feats()
    folds, oos = walk_forward(f, StrategyParams(), {"vol_ratio_min": [2, 3, 4]}, "Sharpe", 3, 1)
    assert len(folds) >= 5
    # 각 fold의 검증 연도는 학습 연도 직후, 표본외 기간끼리 겹치지 않음
    for r in folds.itertuples():
        assert int(r.검증[:4]) == int(r.학습[-4:]) + 1
    assert oos.index.is_unique and oos.index.is_monotonic_increasing
    assert oos.index.min().year >= 2018
