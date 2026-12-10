import numpy as np
import pandas as pd
import streamlit as st
from common import backtest, data_years, features, get_index, get_raw, page_setup, pct_style, sidebar_params

from fridaybet import charts as C
from fridaybet import validation as V

page_setup("검증", "✅")
p, capital = sidebar_params()
feats, meta = features()
res = backtest(p, capital)
st.title("4 · 검증")
st.caption("① 데이터가 맞는가 → ② 계산이 맞는가(미래참조·독립 재계산) → ③ 성과가 우연이 아닌가 → ④ 실전 체결에서도 남는가")

t1, t2, t3, t4 = st.tabs(["① 데이터 무결성", "② 계산 정확성", "③ 통계적 유의성", "④ 실전 체결 민감도"])

with t1:
    y0, y1 = data_years()
    yr = st.slider("점검 연도 범위", y0, y1, (max(y0, y1 - 3), y1))
    if st.button("데이터 무결성 점검 실행"):
        raw = get_raw(*yr)
        rep = V.data_integrity(raw)
        st.session_state["integrity"] = rep
        idx, src = get_index(f"{yr[0] - 1}-06-01", f"{yr[1]}-12-31")
        s, frame = V.index_crosscheck(raw, idx)
        st.session_state["idxcheck"] = (s, frame, src)
    rep = st.session_state.get("integrity")
    if rep:
        st.dataframe(pd.DataFrame(rep["summary"].items(), columns=["항목", "값"]).astype(str),
                     hide_index=True, use_container_width=True)
        st.markdown("**연도별 점검**")
        st.dataframe(rep["per_year"], use_container_width=True)
        c1, c2 = st.columns(2)
        c1.markdown("**기업행위(기준가≠전일종가) 사례** — 수익률 계산 시 기준가로 자동 수정")
        c1.dataframe(rep["adj_samples"], hide_index=True, use_container_width=True)
        c2.markdown("**OHLC 모순 사례** — 원자료 오류 가능, 고가마감도 계산 영향")
        c2.dataframe(rep["ohlc_samples"], hide_index=True, use_container_width=True)
        s, frame, src = st.session_state["idxcheck"]
        st.markdown(f"**시장 필터 지수 교차검증** — 공식 지수({src}) vs marcap 시총가중 자체 계산 지수")
        st.dataframe(pd.DataFrame(s).T, use_container_width=True)
        for mkt, g in frame.groupby("시장"):
            st.plotly_chart(C.line_compare(g[["공식지수", "프록시"]], f"{mkt}: 공식 지수 vs 프록시(시작=1)", height=280),
                            use_container_width=True)
    st.markdown("**거래 청산 상태** (현재 파라미터 편입 종목)")
    st.dataframe(pct_style(V.exit_status_report(res), ["평균순수익"]), use_container_width=True)
    st.caption("수익률 = 익일 시가 ÷ 익일 KRX 기준가 − 1 → 분할·권리락 등 기업행위 자동 수정. "
               "거래정지 시 재개일 시가로 청산(정지 중 기준가 변동 반영). 익일 거래 없이 상장폐지된 경우 사이드바 가정값 적용.")

with t2:
    st.markdown("**미래참조(look-ahead) 절단 테스트** — D일 이후 데이터를 삭제하고 다시 계산한 진입 피처가 전체 데이터 "
                "계산값과 완전히 같아야 함. 하나라도 다르면 미래 정보 누수.")
    st.markdown("**독립 재계산 대조** — 벡터화 엔진과 별개로, 종목별 반복문으로 조건·순위·수익률을 처음부터 다시 계산해 비교")
    sel_dates = sorted(res.selected["Date"].unique())
    n = st.slider("검증 표본 일자 수(최근 신호일 중 무작위)", 2, 10, 4)
    if st.button("계산 정확성 검증 실행"):
        rng = np.random.default_rng(0)
        recent = [d for d in sel_dates if pd.Timestamp(d).year >= pd.Timestamp(meta["data_end"]).year - 1]
        pick = sorted(rng.choice(recent, size=min(n, len(recent)), replace=False)) if recent else []
        if not pick:
            st.warning("최근 2년 내 신호일 없음")
        else:
            y0 = pd.Timestamp(pick[0]).year - 1
            raw = get_raw(y0, pd.Timestamp(meta["data_end"]).year)
            idx, _ = get_index(f"{y0 - 1}-01-01", meta["data_end"])
            with st.spinner("절단 테스트…"):
                st.session_state["trunc"] = V.lookahead_truncation_test(raw, idx, [pd.Timestamp(d) for d in pick])
            with st.spinner("독립 재계산…"):
                fsub = feats[feats["Date"].dt.year >= y0]
                st.session_state["naive"] = V.naive_crosscheck(raw, idx, fsub, p, [pd.Timestamp(d) for d in pick])
    if "trunc" in st.session_state:
        tr = st.session_state["trunc"]
        ok = int(tr["불일치 합계"].sum()) == 0
        (st.success if ok else st.error)(f"절단 테스트: 불일치 {int(tr['불일치 합계'].sum())}건 → "
                                         + ("미래참조 없음" if ok else "미래참조 의심"))
        st.dataframe(tr, hide_index=True, use_container_width=True)
        nv = st.session_state["naive"]
        ok2 = bool(nv["종목 일치"].all() and (nv["수익률 최대오차"].fillna(0) < 1e-6).all())
        (st.success if ok2 else st.error)("독립 재계산: " + ("신호 종목·순위·수익률 모두 일치" if ok2 else "불일치 발생"))
        st.dataframe(nv, hide_index=True, use_container_width=True)

with t3:
    c1, c2 = st.columns(2)
    n_sims = c1.select_slider("무작위 시뮬레이션 횟수", [200, 500, 1000, 2000], 500)
    pool = c2.radio("무작위 추출 모집단", ["universe", "chg"], horizontal=True,
                    format_func={"universe": "거름망 통과 전 종목", "chg": "①등락률까지 통과 종목"}.get)
    rs = V.random_selection_test(feats, res, n_sims=n_sims, pool=pool)
    sig = V.significance(res)
    c = st.columns(4)
    c[0].metric("건 평균 t값", f"{sig.get('건 평균 t값', np.nan):.2f}", help="H0: 평균 순수익 = 0")
    c[1].metric("기간 평균 t값", f"{sig.get('기간 평균 t값', np.nan):.2f}")
    lo, hi = sig.get("기간 평균 95% CI", (np.nan, np.nan))
    c[2].metric("기간 평균 95% 부트스트랩 CI", f"{lo:.2%} ~ {hi:.2%}")
    c[3].metric("무작위 대비 p값(건 평균)", f"{rs['p_mean']:.4f}")
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.mc_hist(rs["sim_mean"], rs["strategy_mean"], rs["pool_mean"],
                              f"같은 날 같은 종목 수를 무작위 선택 {n_sims}회 — 건 평균 순수익률"),
                    use_container_width=True)
    c2.plotly_chart(C.mc_hist(rs["sim_total"], rs["strategy_total"], None,
                              "무작위 선택 누적수익률 분포 vs 전략", xfmt=".0%"), use_container_width=True)
    if "_boot" in sig:
        st.plotly_chart(C.histogram(pd.Series(sig["_boot"]), "기간 평균 수익률 부트스트랩 분포(2,000회)",
                                    vlines={"관측 평균": res.periods.loc[res.periods['n_pos'] > 0, 'ret'].mean()},
                                    nbins=60, height=280), use_container_width=True)
    def _fmt(k, v):
        if isinstance(v, tuple):
            return f"{v[0]:.3%} ~ {v[1]:.3%}"
        return f"{v:.3g}" if "p값" in k else f"{v:.2f}"

    st.dataframe(pd.DataFrame([(k, _fmt(k, v)) for k, v in sig.items() if k != "_boot"], columns=["검정", "값"]),
                 hide_index=True, use_container_width=True)
    st.caption("주의: 노션 규칙 자체가 과거 데이터를 보고 만들어졌을 가능성(데이터 스누핑) → p값은 낙관적. "
               "3 파라미터 스윕의 워크포워드·고원 분석과 함께 해석.")

with t4:
    st.markdown("**편도 슬리피지(매수·매도 각각) 증가 시 성과** — 시간외 종가 미체결/종가 단일가 추격매수, 월요일 시가 호가 공백 위험")
    ss = V.slippage_sensitivity(feats, p)
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.line_compare(ss.set_index("편도 슬리피지(%)")[["건평균수익률"]], "슬리피지별 건 평균 순수익률",
                                   yfmt=".2%", xtitle="편도 슬리피지(%)"), use_container_width=True)
    c2.plotly_chart(C.line_compare(ss.set_index("편도 슬리피지(%)")[["CAGR"]], "슬리피지별 CAGR", yfmt=".0%",
                                   xtitle="편도 슬리피지(%)"), use_container_width=True)
    st.dataframe(pct_style(ss, ["건평균수익률", "건승률", "기간승률", "CAGR", "MDD"], ["Sharpe"]),
                 hide_index=True, use_container_width=True)
    be = np.interp(0, ss["건평균수익률"].to_numpy()[::-1], ss["편도 슬리피지(%)"].to_numpy()[::-1]) \
        if (ss["건평균수익률"] < 0).any() else None
    if be is not None:
        st.warning(f"손익분기 편도 슬리피지 ≈ **{be:.2f}%** (왕복 비용 {p.cost_roundtrip}% 별도). "
                   "노션 원문: 0.5% 비싸게 사면 건당 +0.62% → +0.12%로 급감.")
    st.markdown("**거래대금 구간별 성과** — 소형주(거래대금 10~30억) 체결 리스크 점검")
    from fridaybet.analysis import bucket_analysis

    bt = bucket_analysis(feats, p, "Amount")
    st.plotly_chart(C.bucket_chart(bt, "거래대금(억원) 구간별 평균 순수익률 (거래대금 하한 해제)"), use_container_width=True)
