"""Streamlit 공통: 데이터 로딩 캐시, 사이드바 파라미터, 포맷."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from fridaybet.backtest import BacktestResult, run_backtest
from fridaybet.config import WEEKDAY_KR, find_marcap_dir
from fridaybet.data import available_years, load_code, load_index, load_marcap
from fridaybet.features import load_or_build_features
from fridaybet.strategy import RANK_KEYS, StrategyParams

START_YEAR = int(os.environ.get("FRIDAYBET_START_YEAR", 2012))


def page_setup(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"{title} · 금요일 종가 베팅", page_icon=icon, layout="wide")


@st.cache_resource(show_spinner="피처 테이블 로딩(최초 1회 생성 시 약 40초)…")
def get_features(start_year: int, end_year: int, rebuild_token: int = 0):
    return load_or_build_features(start_year, end_year, rebuild=rebuild_token > 0)


@st.cache_resource(show_spinner="marcap 원자료 로딩…")
def get_raw(start_year: int, end_year: int) -> pd.DataFrame:
    return load_marcap(start_year, end_year)


@st.cache_resource(show_spinner="지수 로딩…")
def get_index(start: str, end: str):
    return load_index(start, end)


def data_years() -> tuple[int, int]:
    yrs = available_years(find_marcap_dir())
    return max(START_YEAR, yrs[0]), yrs[-1]


def features():
    y0, y1 = data_years()
    token = st.session_state.get("rebuild_token", 0)
    return get_features(y0, y1, token)


@st.cache_data(show_spinner="백테스트 실행…", max_entries=64)
def cached_backtest(params_key: tuple, capital: float) -> BacktestResult:
    feats, _ = features()
    return run_backtest(feats, StrategyParams(**dict(params_key)), capital=capital)


def params_key(p: StrategyParams) -> tuple:
    return tuple(sorted(p.to_dict().items()))


def backtest(p: StrategyParams, capital: float = 1e7) -> BacktestResult:
    return cached_backtest(params_key(p), capital)


def sidebar_params(key: str = "main") -> tuple[StrategyParams, float]:
    """모든 페이지 공통 전략 파라미터. session_state에 저장되어 페이지 간 유지."""
    feats, meta = features()
    d0 = pd.Timestamp(feats["Date"].min()).date()
    d1 = pd.Timestamp(feats["Date"].max()).date()
    ss = st.session_state
    D = StrategyParams()
    sb = st.sidebar
    sb.header("전략 파라미터")
    if sb.button("노션 기본값으로 초기화", use_container_width=True):
        for k in list(ss.keys()):
            if k.startswith("p_"):
                del ss[k]
    with sb.expander("기간·진입일", expanded=True):
        start = st.date_input("시작일", value=pd.Timestamp(D.start).date(), min_value=d0, max_value=d1, key="p_start")
        end = st.date_input("종료일", value=min(pd.Timestamp(D.end).date(), d1), min_value=d0, max_value=d1, key="p_end")
        mode = st.radio("진입일", ["요일 지정", "주 마지막 거래일"], horizontal=True, key="p_mode")
        wds = st.multiselect("진입 요일", list(range(5)), default=list(D.entry_weekdays),
                             format_func=lambda i: WEEKDAY_KR[i], key="p_wd",
                             disabled=mode != "요일 지정")
    with sb.expander("거름망(유니버스)", expanded=False):
        markets = st.multiselect("시장", ["KOSPI", "KOSDAQ"], default=list(D.markets), key="p_mk")
        min_price = st.number_input("주가 하한(원)", 0, 100_000, int(D.min_price), 100, key="p_px")
        min_amount = st.number_input("거래대금 하한(억원)", 0.0, 1000.0, D.min_amount / 1e8, 1.0, key="p_amt")
        ex_lu = st.checkbox("상한가 마감 제외", D.exclude_limit_up, key="p_lu")
        ex_mg = st.checkbox("관리·투자주의환기 종목 제외", D.exclude_managed, key="p_mg")
    with sb.expander("진입 조건 ①~④", expanded=True):
        use_chg = st.checkbox("① 등락률", D.use_chg, key="p_uc")
        chg = st.slider("등락률 범위(%) — 하한 초과·상한 이하", -10.0, 30.0, (D.chg_min, D.chg_max), 0.5,
                        key="p_chg", disabled=not use_chg)
        use_cl = st.checkbox("② 고가 마감 (종가-저가)/(고가-저가)", D.use_close_loc, key="p_ucl")
        cl = st.slider("고가 마감도 하한", 0.0, 1.0, D.close_loc_min, 0.05, key="p_cl", disabled=not use_cl)
        use_v = st.checkbox("③ 거래량 배수", D.use_volume, key="p_uv")
        c1, c2 = st.columns(2)
        vw = c1.selectbox("평균 기간", [5, 10, 20, 60], index=2, key="p_vw", disabled=not use_v)
        vr = c2.number_input("배수 하한", 0.5, 30.0, D.vol_ratio_min, 0.5, key="p_vr", disabled=not use_v)
        use_m = st.checkbox("④ 시장 필터 (지수 > 이평)", D.use_market, key="p_um")
        c1, c2 = st.columns(2)
        mma = c1.selectbox("지수 이평", [5, 10, 20, 60, 120], index=2, key="p_mma", disabled=not use_m)
        mmg = c2.number_input("여유(%)", -10.0, 10.0, D.market_margin, 0.5, key="p_mmg", disabled=not use_m)
    with sb.expander("포트폴리오·체결 비용", expanded=False):
        maxp = st.number_input("최대 보유 종목 (0=신호 전체 균등)", 0, 50, D.max_positions, 1, key="p_maxp")
        rank_by = st.selectbox("종목 순위 기준", list(RANK_KEYS), format_func=RANK_KEYS.get, key="p_rank")
        exit_at = st.radio("청산", ["open", "close"], horizontal=True, key="p_exit",
                           format_func={"open": "익일 시가", "close": "익일 종가"}.get)
        cost = st.number_input("왕복 비용(%) 수수료+세금", 0.0, 2.0, D.cost_roundtrip, 0.05, key="p_cost")
        c1, c2 = st.columns(2)
        se = c1.number_input("매수 슬리피지(%)", 0.0, 3.0, D.slippage_entry, 0.05, key="p_se")
        sx = c2.number_input("매도 슬리피지(%)", 0.0, 3.0, D.slippage_exit, 0.05, key="p_sx")
        dl = st.number_input("청산 불가(상폐) 가정 수익률(%)", -100.0, 0.0, D.delist_return, 10.0, key="p_dl")
        capital = st.number_input("초기 자본(원)", 1_000_000, 10_000_000_000, 10_000_000, 1_000_000, key="p_cap")
    sb.caption(f"데이터 {meta['data_start']} ~ {meta['data_end']} · 지수 출처 {meta['index_source']}")
    p = StrategyParams(
        start=str(start), end=str(end), entry_weekdays=tuple(sorted(wds)) or (4,),
        week_last=mode == "주 마지막 거래일", markets=tuple(markets) or ("KOSPI", "KOSDAQ"),
        min_price=float(min_price), min_amount=float(min_amount) * 1e8, exclude_limit_up=ex_lu,
        exclude_managed=ex_mg, use_chg=use_chg, chg_min=float(chg[0]), chg_max=float(chg[1]),
        use_close_loc=use_cl, close_loc_min=float(cl), use_volume=use_v, vol_window=int(vw),
        vol_ratio_min=float(vr), use_market=use_m, market_ma=int(mma), market_margin=float(mmg),
        rank_by=rank_by, max_positions=int(maxp), exit_at=exit_at, cost_roundtrip=float(cost),
        slippage_entry=float(se), slippage_exit=float(sx), delist_return=float(dl))
    return p, float(capital)


def pct(v, d: int = 2) -> str:
    return "-" if v is None or v != v else f"{v * 100:,.{d}f}%"


def num(v, d: int = 2) -> str:
    return "-" if v is None or v != v else f"{v:,.{d}f}"


def metric_tiles(m: dict, capital: float) -> None:
    c = st.columns(6)
    c[0].metric("CAGR", pct(m["CAGR"]))
    c[1].metric("MDD", pct(m["MDD"]))
    c[2].metric("Sharpe", num(m["Sharpe"]))
    c[3].metric("기간 승률", pct(m["기간승률"], 1), help="거래가 있던 진입일(주) 중 포트폴리오 수익 > 0 비율")
    c[4].metric("건 평균 순수익", pct(m["건평균수익률"]), help="비용·슬리피지 차감 후 거래 1건 평균")
    c[5].metric("최종 자산", f"{m['최종자산'] / 1e4:,.0f}만원", delta=pct(m["누적수익률"], 0))
    c = st.columns(6)
    c[0].metric("진입 가능일", f"{m['기간수']:,}")
    c[1].metric("신호 발생일", f"{m['거래기간수']:,}", delta=pct(m["거래기간비율"], 0), delta_color="off")
    c[2].metric("거래 수", f"{m['거래수']:,}")
    c[3].metric("건 승률", pct(m["건승률"], 1))
    c[4].metric("손익비(PF)", num(m["손익비(PF)"]))
    c[5].metric("평균 보유 종목", num(m["평균보유종목"], 1))


def pct_style(df: pd.DataFrame, pct_cols: list[str], num_cols: list[str] | None = None):
    fmt = {c: "{:.2%}" for c in pct_cols if c in df}
    fmt.update({c: "{:,.2f}" for c in (num_cols or []) if c in df})
    return df.style.format(fmt, na_rep="-")


@st.cache_data(show_spinner=False, max_entries=256)
def get_code_px(code: str, start_year: int, end_year: int) -> pd.DataFrame:
    return load_code(code, start_year, end_year)
