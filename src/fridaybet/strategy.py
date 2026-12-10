"""전략 파라미터와 신호·종목 선정."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from .features import EXIT_DELAYED, EXIT_DELISTED, EXIT_NODATA, EXIT_NORMAL

RANK_KEYS = {
    "vol_ratio": "거래량 배수",
    "chg": "등락률",
    "Amount": "거래대금",
    "close_loc": "고가 마감도",
    "random": "무작위",
}


@dataclass(frozen=True)
class StrategyParams:
    """금요일 종가 베팅 기본값 = 노션 정리 규칙."""

    # 기간
    start: str = "2015-06-01"
    end: str = "2026-11-30"
    # 진입 요일 (0=월 … 4=금). week_last=True면 '그 주 마지막 거래일'로 대체
    entry_weekdays: tuple[int, ...] = (4,)
    week_last: bool = False
    # 거름망
    markets: tuple[str, ...] = ("KOSPI", "KOSDAQ")
    min_price: float = 1_000.0
    min_amount: float = 1e9  # 원
    exclude_limit_up: bool = True
    exclude_managed: bool = False
    # 조건 ① 등락률 (chg_min 초과 ~ chg_max 이하, %)
    use_chg: bool = True
    chg_min: float = 3.0
    chg_max: float = 20.0
    # 조건 ② 고가 마감
    use_close_loc: bool = True
    close_loc_min: float = 0.8
    # 조건 ③ 거래량 배수
    use_volume: bool = True
    vol_window: int = 20
    vol_ratio_min: float = 3.0
    # 조건 ④ 시장 필터: 지수 > 지수 n일 이평 (+ 여유 margin %)
    use_market: bool = True
    market_ma: int = 20
    market_margin: float = 0.0
    # 포트폴리오
    rank_by: str = "vol_ratio"
    max_positions: int = 5  # 0 = 신호 전체 균등
    # 청산·비용 (%)
    exit_at: str = "open"  # open: 익일 시가, close: 익일 종가
    cost_roundtrip: float = 0.25
    slippage_entry: float = 0.0
    slippage_exit: float = 0.0
    delist_return: float = 0.0  # 익일 거래 없이 상장폐지(공개매수·합병 등) 시 가정 수익률 %
    seed: int = 0  # rank_by='random'용

    def to_dict(self) -> dict:
        return asdict(self)

    def with_(self, **kw) -> StrategyParams:
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in kw.items()}
        return replace(self, **kw)


DEFAULT_PARAMS = StrategyParams()


def entry_day_mask(feats: pd.DataFrame, p: StrategyParams) -> np.ndarray:
    if p.week_last:
        return feats["is_week_last"].to_numpy(bool)
    return np.isin(feats["weekday"].to_numpy(), p.entry_weekdays)


def condition_masks(feats: pd.DataFrame, p: StrategyParams) -> dict[str, np.ndarray]:
    """조건별 boolean 마스크(NaN은 False). 분석·검증에서 조건별 통과율 계산에 재사용."""
    f = feats
    chg = f["chg"].to_numpy()
    masks = {
        "기간": ((f["Date"] >= pd.Timestamp(p.start)) & (f["Date"] <= pd.Timestamp(p.end))).to_numpy(),
        "진입요일": entry_day_mask(f, p),
        "시장": f["Market"].isin(p.markets).to_numpy(),
        "주가": f["Close"].to_numpy() >= p.min_price,
        "거래대금": f["Amount"].to_numpy() >= p.min_amount,
    }
    if p.exclude_limit_up:
        masks["상한가제외"] = ~f["is_limit_up"].to_numpy(bool)
    if p.exclude_managed:
        masks["관리종목제외"] = ~f["is_managed"].to_numpy(bool)
    if p.use_chg:
        masks["①등락률"] = (chg > p.chg_min) & (chg <= p.chg_max)
    if p.use_close_loc:
        masks["②고가마감"] = np.nan_to_num(f["close_loc"].to_numpy(), nan=-1) >= p.close_loc_min - 1e-9
    if p.use_volume:
        masks["③거래량"] = np.nan_to_num(f[f"vol_ratio_{p.vol_window}"].to_numpy(), nan=-1) >= p.vol_ratio_min
    if p.use_market:
        masks["④시장필터"] = np.nan_to_num(f[f"idx_dist_{p.market_ma}"].to_numpy(), nan=-9) > p.market_margin / 100
    # 진입 시점에 청산 정보가 없는 '데이터 종료' 행은 미확정 거래 → 제외
    masks["청산확정"] = f["exit_status"].to_numpy() != EXIT_NODATA
    return masks


def signal_mask(feats: pd.DataFrame, p: StrategyParams) -> np.ndarray:
    m = np.ones(len(feats), dtype=bool)
    for v in condition_masks(feats, p).values():
        m &= v
    return m


def net_returns(trades: pd.DataFrame, p: StrategyParams) -> pd.Series:
    """총수익률 → 비용·슬리피지·상폐 가정 반영 순수익률(소수)."""
    gross = trades["ret_on" if p.exit_at == "open" else "ret_oc"].astype(float)
    gross = gross.where(trades["exit_status"] != EXIT_DELISTED, p.delist_return / 100)
    se, sx, cost = p.slippage_entry / 100, p.slippage_exit / 100, p.cost_roundtrip / 100
    return ((1 + gross) * (1 - sx) / (1 + se) - 1 - cost).clip(lower=-1.0)


def select_trades(feats: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """신호 종목 → 일자별 순위·편입·비중·순수익률."""
    sig = feats.loc[signal_mask(feats, p)].copy()
    if sig.empty:
        return sig.assign(rank=pd.Series(dtype=int), weight=pd.Series(dtype=float),
                          net=pd.Series(dtype=float), selected=pd.Series(dtype=bool))
    if p.rank_by == "random":
        rng = np.random.default_rng(p.seed)
        sig["_key"] = rng.random(len(sig))
    elif p.rank_by == "vol_ratio":
        sig["_key"] = sig[f"vol_ratio_{p.vol_window}"]
    else:
        sig["_key"] = sig[p.rank_by]
    sig = sig.sort_values(["Date", "_key"], ascending=[True, False], kind="mergesort")
    sig["rank"] = sig.groupby("Date", observed=True).cumcount() + 1
    sig["n_signals"] = sig.groupby("Date", observed=True)["Code"].transform("size")
    if p.max_positions and p.max_positions > 0:
        sig["selected"] = sig["rank"] <= p.max_positions
        sig["weight"] = np.where(sig["selected"], 1.0 / p.max_positions, 0.0)
    else:
        sig["selected"] = True
        sig["weight"] = 1.0 / sig["n_signals"]
    sig["net"] = net_returns(sig, p)
    sig["gross"] = sig["ret_on" if p.exit_at == "open" else "ret_oc"].astype(float)
    return sig.drop(columns="_key")


__all__ = [
    "StrategyParams", "DEFAULT_PARAMS", "RANK_KEYS", "select_trades", "signal_mask",
    "condition_masks", "net_returns", "entry_day_mask", "field",
    "EXIT_NORMAL", "EXIT_DELAYED", "EXIT_DELISTED", "EXIT_NODATA",
]
