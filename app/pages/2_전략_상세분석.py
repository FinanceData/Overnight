import pandas as pd
import streamlit as st
from common import backtest, features, page_setup, pct_style, sidebar_params

from fridaybet import analysis as A
from fridaybet import charts as C
from fridaybet.config import WEEKDAY_KR

page_setup("전략 상세 분석", "🔬")
p, capital = sidebar_params()
feats, _ = features()
st.title("2 · 전략 상세 분석")
st.caption("사이드바 파라미터 기준. 각 분석은 한 요소만 바꾸고 나머지는 고정 → 요소별 기여 분리.")

PCT = ["기간승률", "건평균수익률", "건승률", "CAGR", "MDD", "평균 순수익률", "중앙값", "승률", "합계 기여", "표준편차"]
NUM = ["Sharpe", "최종자산", "진입일당 평균", "t값"]


@st.cache_data(show_spinner="분석 중…")
def run(name: str, key: tuple, extra=None):
    from fridaybet.strategy import StrategyParams

    q = StrategyParams(**dict(key))
    fn = {"weekday": A.weekday_comparison, "ablation": A.ablation, "funnel": A.condition_funnel,
          "exit": A.exit_variant_comparison, "market": A.market_split, "rank": A.rank_analysis}
    if name == "bucket":
        return A.bucket_analysis(feats, q, extra)
    return fn[name](feats, q)


key = tuple(sorted(p.to_dict().items()))
t1, t2, t3, t4, t5 = st.tabs(["요일 비교", "조건 기여도", "임계값 구간 분석", "순위·시장·청산", "계절성"])

with t1:
    st.markdown("**동일 조건, 진입 요일만 변경** — '금요일 효과'가 조건 자체 효과인지 요일 효과인지 분리")
    wd = run("weekday", key)
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.signed_bar(wd.index, wd["건평균수익률"], "진입요일별 건 평균 순수익률", ".2%"),
                    use_container_width=True)
    c2.plotly_chart(C.signed_bar(wd.index, wd["기간승률"] - 0.5, "진입요일별 기간승률 − 50%p", ".1%"),
                    use_container_width=True)
    st.dataframe(pct_style(wd, PCT, NUM), use_container_width=True)
    st.caption("노션 원문(전 종목 균등 기준): 월 +0.28%(57.6%) · 화 +0.21%(53.9%) · 수 +0.29%(61.0%) · 목 +0.25%(57.4%) · "
               "금 +0.62%(72.3%). 사이드바 '최대 보유 종목'을 0으로 두면 같은 기준 비교.")

with t2:
    st.markdown("**조건 제거(Leave-one-out)·단독 사용** — 각 조건이 성과에 기여하는 정도")
    ab = run("ablation", key)
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.signed_bar(ab.index, ab["건평균수익률"], "구성별 건 평균 순수익률", ".2%", height=380),
                    use_container_width=True)
    c2.plotly_chart(C.signed_bar(ab.index, ab["Sharpe"], "구성별 Sharpe", ".2f", height=380),
                    use_container_width=True)
    st.dataframe(pct_style(ab, PCT, NUM), use_container_width=True)
    st.markdown("**조건 깔때기** — 진입일에 조건을 누적 적용할 때 통과 종목 수와 그 집합의 평균 순수익(비용 차감)")
    fn = run("funnel", key)
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.count_bar(fn["진입일당 평균"], "진입일당 평균 통과 종목 수"), use_container_width=True)
    c2.plotly_chart(C.signed_bar(fn.index, fn["평균 순수익률"], "누적 통과 집합의 평균 순수익률", ".2%", height=260),
                    use_container_width=True)
    st.dataframe(pct_style(fn, PCT, NUM), use_container_width=True)

with t3:
    st.markdown("**해당 조건만 해제한 신호 집합을 구간별로 분할** — 임계값이 성과 단절점에 놓였는지 확인. "
                "막대 오차선 = 95% 신뢰구간(±1.96·표준오차), 하단 = 건수")
    var = st.selectbox("분석 변수", list(A.BUCKETS), format_func=lambda k: A.BUCKETS[k][0])
    bt = run("bucket", key, var)
    if bt.empty:
        st.info("데이터 없음")
    else:
        st.plotly_chart(C.bucket_chart(bt, f"{A.BUCKETS[var][0]} 구간별 평균 순수익률"), use_container_width=True)
        st.dataframe(pct_style(bt, PCT, NUM), use_container_width=True)

with t4:
    c1, c2 = st.columns(2)
    rk = run("rank", key)
    c1.plotly_chart(C.signed_bar(rk.index.astype(str), rk["평균 순수익률"],
                                 f"신호 내 순위별 평균 순수익률 (기준: {p.rank_by})", ".2%"), use_container_width=True)
    c1.caption("순위가 낮을수록(상위) 수익이 높으면 '최대 N종목' 선별 규칙에 정보가치가 있음")
    mk = run("market", key)
    c2.dataframe(pct_style(mk, PCT, NUM), use_container_width=True)
    c2.markdown("**청산 시점 변형**")
    ex = run("exit", key)
    c2.dataframe(pct_style(ex, PCT, NUM), use_container_width=True)
    c2.caption("익일 종가 청산 대비 시가 청산 우위 = 수익이 '오버나이트 갭'에 집중됨을 의미")

with t5:
    res = backtest(p, capital)
    sel = res.selected.copy()
    sel["월"] = sel["Date"].dt.month
    sel["연도"] = sel["Date"].dt.year
    sel["요일"] = sel["Date"].dt.day_of_week.map(lambda i: WEEKDAY_KR[i])
    g = A.group_analysis(sel, "월")
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.signed_bar([f"{i}월" for i in g.index], g["평균 순수익률"], "월별(계절성) 건 평균 순수익률", ".2%"),
                    use_container_width=True)
    g2 = A.group_analysis(sel, "Market")
    c2.plotly_chart(C.signed_bar(g2.index.astype(str), g2["평균 순수익률"], "시장별 건 평균 순수익률", ".2%"),
                    use_container_width=True)
    g3 = A.group_analysis(sel, "연도")
    st.plotly_chart(C.signed_bar(g3.index.astype(str), g3["평균 순수익률"], "연도별 건 평균 순수익률 (알파 감쇠 확인)",
                                 ".2%"), use_container_width=True)
    st.dataframe(pct_style(pd.concat({"월": g, "연도": g3}), PCT), use_container_width=True)
