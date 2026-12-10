"""금요일 종가 베팅 — 전략 백테스트·분석·검증 도구 (홈)."""

import pandas as pd
import streamlit as st
from common import backtest, features, page_setup, pct

from fridaybet.strategy import StrategyParams

page_setup("홈", "🏠")
st.title("금요일 종가 베팅 · 백테스트 랩")
st.caption("marcap(KRX 일별 전종목) 기반 오버나이트 전략 백테스트 · 상세 분석 · 파라미터 스윕 · 검증 도구")

feats, meta = features()

st.subheader("1. 전략 규칙 (노션 정리 기준)")
rules = pd.DataFrame([
    ("유니버스(거름망)", "코스피·코스닥 보통주(우선주·리츠·스팩 제외), 주가 ≥ 1,000원, 당일 거래대금 ≥ 10억 원, 상한가 마감 제외"),
    ("조건 ① 등락률", "전일 대비 +3% 초과 ~ +20% 이하"),
    ("조건 ② 고가 마감", "(종가 − 저가) ÷ (고가 − 저가) ≥ 0.8"),
    ("조건 ③ 거래량", "당일 거래량 ≥ 직전 20거래일 평균 거래량 × 3"),
    ("조건 ④ 시장 필터", "해당 시장 지수(KOSPI/KOSDAQ) 종가 > 지수 20일 이동평균"),
    ("매수", "금요일 종가(시간외 종가 체결 가정)"),
    ("비중", "거래량 배수 큰 순 최대 5종목, 1/5씩 균등 (미달 시 잔여 현금)"),
    ("매도", "다음 거래일 시가(08:50~09:00 시장가 → 시가 단일가)"),
    ("비용", "왕복 0.25% 차감(수수료+거래세), 슬리피지는 별도 파라미터"),
], columns=["항목", "규칙"])
st.dataframe(rules, hide_index=True, use_container_width=True)

st.subheader("2. 노션 공개 수치 재현 비교")
st.caption("동일 규칙·동일 기간(2015-06 ~ 2026-11)으로 본 엔진이 계산한 값. 차이는 유니버스 판정·지수 출처·데이터 시점 차이로 추정.")
p5 = StrategyParams()
p0 = p5.with_(max_positions=0)
r5, r0 = backtest(p5), backtest(p0)
claims = pd.DataFrame([
    ("신호 발생 주 수", "364주", f"{r0.metrics['거래기간수']}주"),
    ("진입 가능 금요일 수", "562주", f"{r0.metrics['기간수']}주"),
    ("주 승률 (전 종목 균등)", "72.3%", pct(r0.metrics["기간승률"], 1)),
    ("건 평균 순수익률", "+0.62%", pct(r0.metrics["건평균수익률"])),
    ("건 승률", "53.6%", pct(r0.metrics["건승률"], 1)),
    ("총 거래 건수", "4,169건", f"{r0.metrics['거래수']:,}건"),
    ("전 종목 균등: 1,000만 → 최종", "약 8,926만 원", f"{r0.metrics['최종자산'] / 1e4:,.0f}만 원"),
    ("전 종목 균등: 연복리 / MDD", "+21.3% / −9.0%", f"{pct(r0.metrics['CAGR'], 1)} / {pct(r0.metrics['MDD'], 1)}"),
    ("최대 5종목: 1,000만 → 최종", "약 7,920만 원", f"{r5.metrics['최종자산'] / 1e4:,.0f}만 원"),
    ("최대 5종목: MDD", "−4.3%", pct(r5.metrics["MDD"], 1)),
], columns=["항목", "노션(판매자 주장)", "본 엔진 재현"])
st.dataframe(claims, hide_index=True, use_container_width=True)

st.subheader("3. 데이터 상태")
c = st.columns(4)
c[0].metric("데이터 기간", f"{meta['data_start']} ~ {meta['data_end']}")
c[1].metric("원자료 행 / 종목", f"{meta['raw_rows']:,} / {meta['raw_codes']:,}")
c[2].metric("유니버스 행(보통주·거래가능)", f"{meta['universe_rows']:,}")
c[3].metric("지수 출처", meta["index_source"])
if st.button("피처 캐시 재생성 (marcap git pull 후)"):
    st.session_state["rebuild_token"] = st.session_state.get("rebuild_token", 0) + 1
    st.cache_data.clear()
    st.rerun()

st.subheader("4. 페이지 안내")
st.markdown("""
| 페이지 | 내용 |
|---|---|
| **1 백테스트** | 사이드바 파라미터로 즉시 실행: 자산곡선·낙폭·연/월 성과·롤링 승률·거래 내역·종목별 차트 |
| **2 전략 상세 분석** | 요일 비교, 조건 기여도(제거/단독), 조건 깔때기, 임계값 구간 분석, 순위·시장·청산 변형 |
| **3 파라미터 스윕** | 1~3개 파라미터 격자 탐색, 히트맵·라인, 이웃 안정성, 워크포워드(표본외) 검증 |
| **4 검증** | 데이터 무결성, 지수 교차검증, 미래참조 절단 테스트, 독립 재계산 대조, 무작위 대비 유의성, 슬리피지 손익분기 |
| **5 신호 탐색** | 특정 일자 신호 종목·조건값·캔들차트 (가장 최근 금요일 신호 포함) |
""")
st.info("투자 권유가 아닌 연구·검증용 도구. 과거 성과는 미래 수익을 보장하지 않음. "
        "시간외 종가 미체결·슬리피지·시장 구조 변화(NXT 등)는 4 검증 페이지의 민감도 분석 참고.")
