import numpy as np
import pandas as pd
import streamlit as st
from common import backtest, features, get_code_px, metric_tiles, page_setup, pct_style, sidebar_params

from fridaybet import charts as C
from fridaybet.backtest import monthly_returns, rolling_win_rate, yearly_table
from fridaybet.config import WEEKDAY_KR
from fridaybet.features import EXIT_STATUS_LABEL
from fridaybet.validation import universe_baseline

page_setup("백테스트", "📈")
p, capital = sidebar_params()
feats, meta = features()
st.title("1 · 백테스트")
res = backtest(p, capital)
m = res.metrics
if m["거래수"] == 0:
    st.warning("조건을 만족하는 거래 없음. 파라미터 완화 필요.")
    st.stop()

metric_tiles(m, capital)

# 벤치마크: 같은 진입일 거름망 전 종목 동일가중 오버나이트
u = universe_baseline(feats, p)
ub = u.groupby("Date")["net"].mean().reindex(res.periods.index).fillna(0)
bench_eq = capital * (1 + ub).cumprod()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["자산·낙폭", "기간별 성과", "수익 분포", "거래 내역", "종목 차트"])

with tab1:
    log = st.toggle("로그 스케일", True)
    st.plotly_chart(C.equity_chart({"전략": res.periods["equity"],
                                    "벤치마크: 같은 날 거름망 전 종목 균등(비용 차감)": bench_eq}, log=log),
                    use_container_width=True)
    st.caption("자산은 진입일 기준으로 표시(실제 실현은 다음 거래일 시가). 벤치마크는 조건 ①~④ 없이 같은 날·같은 비용으로 "
               "거름망 통과 전 종목을 산 경우 — 조건의 순수 기여를 보여줌.")
    st.plotly_chart(C.drawdown_chart(res.periods["dd"]), use_container_width=True)
    st.plotly_chart(C.period_returns_bar(res.periods), use_container_width=True)

with tab2:
    yt = yearly_table(res)
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(C.signed_bar(yt.index.astype(str), yt["수익률"], "연도별 수익률"), use_container_width=True)
    c2.dataframe(pct_style(yt, ["수익률", "기간승률", "MDD", "건평균", "건승률"]), use_container_width=True)
    st.plotly_chart(C.monthly_heatmap(monthly_returns(res)), use_container_width=True)
    w = st.select_slider("롤링 창(진입일 수)", [13, 26, 52, 104], 52)
    roll = rolling_win_rate(res, w)
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.rolling_chart(roll, w), use_container_width=True)
    c2.plotly_chart(C.rolling_return_chart(roll, w), use_container_width=True)
    last = roll.dropna().iloc[-1] if roll.dropna().size else None
    if last is not None:
        st.info(f"최근 {w} 진입일 기간승률 **{last['rolling_win']:.1%}**, 누적 수익률 **{last['rolling_ret']:.1%}** "
                f"(기준일 {roll.dropna().index[-1]:%Y-%m-%d}). 노션 원문: 2026-11-27 기준 최근 52주 54.3% '주의 단계'.")
    st.plotly_chart(C.count_bar(res.periods["n_signals"], "진입일별 신호 종목 수 (편입 전)"), use_container_width=True)

with tab3:
    sel = res.selected
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.histogram(sel["net"], "거래별 순수익률 분포", vlines={"평균": sel["net"].mean(),
                                                                 "중앙값": sel["net"].median()}),
                    use_container_width=True)
    act = res.periods[res.periods["n_pos"] > 0]["ret"]
    c2.plotly_chart(C.histogram(act, "진입일별 포트폴리오 수익률 분포 (거래 있던 날)",
                                vlines={"평균": act.mean()}, color=C.S3), use_container_width=True)
    c1, c2 = st.columns(2)
    vr = sel[f"vol_ratio_{p.vol_window}"].astype(float)
    c1.plotly_chart(C.scatter(vr, sel["net"], "거래량 배수 vs 순수익률", "거래량 배수(로그)", "순수익률",
                              hover=sel["Name"].astype(str), xlog=True), use_container_width=True)
    c2.plotly_chart(C.scatter(sel["chg"], sel["net"], "당일 등락률 vs 순수익률", "등락률(%)", "순수익률",
                              hover=sel["Name"].astype(str)), use_container_width=True)
    top = sel.nlargest(10, "net")[["Date", "Name", "chg", "net"]]
    bot = sel.nsmallest(10, "net")[["Date", "Name", "chg", "net"]]
    c1, c2 = st.columns(2)
    c1.markdown("**최고 수익 거래 10**")
    c1.dataframe(pct_style(top, ["net"], ["chg"]), hide_index=True, use_container_width=True)
    c2.markdown("**최저 수익 거래 10**")
    c2.dataframe(pct_style(bot, ["net"], ["chg"]), hide_index=True, use_container_width=True)

with tab4:
    only_sel = st.checkbox("편입 종목만 표시", True)
    t = res.trades if not only_sel else res.selected
    show = t[["Date", "exit_date", "Code", "Name", "Market", "rank", "n_signals", "selected", "weight", "Close",
              "chg", "close_loc", f"vol_ratio_{p.vol_window}", "Amount", "gross", "net", "exit_status"]].copy()
    show["weekday"] = show["Date"].dt.day_of_week.map(lambda i: WEEKDAY_KR[i])
    show["exit_status"] = show["exit_status"].map(EXIT_STATUS_LABEL)
    show["Amount"] = show["Amount"] / 1e8
    show = show.rename(columns={"Amount": "거래대금(억)", f"vol_ratio_{p.vol_window}": "거래량배수"})
    st.dataframe(pct_style(show, ["gross", "net", "weight"], ["chg", "close_loc", "거래량배수", "거래대금(억)"]),
                 use_container_width=True, height=520, hide_index=True)
    st.download_button("거래 내역 CSV", show.to_csv(index=False).encode("utf-8-sig"), "trades.csv", "text/csv")
    st.download_button("진입일별 성과 CSV", res.periods.to_csv().encode("utf-8-sig"), "periods.csv", "text/csv")

with tab5:
    sel = res.selected.sort_values("Date", ascending=False)
    labels = [f"{r.Date:%Y-%m-%d} {r.Name} ({r.Code}) {r.net:+.2%}" for r in sel.itertuples()]
    pick = st.selectbox("거래 선택(최근순)", range(len(labels)), format_func=lambda i: labels[i])
    tr = sel.iloc[pick]
    d = pd.Timestamp(tr["Date"])
    px = get_code_px(str(tr["Code"]), d.year - 1, min(d.year + 1, pd.Timestamp(meta["data_end"]).year))
    px = px[px["Volume"] > 0].copy()
    px["vol_ma"] = px["Volume"].shift(1).rolling(p.vol_window).mean()
    win = px[(px["Date"] >= d - pd.Timedelta(days=90)) & (px["Date"] <= d + pd.Timedelta(days=14))]
    ex = px[px["Date"] == tr["exit_date"]]
    marks = [{"date": d, "price": float(tr["Close"]), "label": "매수(종가)", "kind": "buy"}]
    if len(ex):
        marks.append({"date": ex["Date"].iloc[0], "price": float(ex["Open"].iloc[0]), "label": "매도(시가)",
                      "kind": "sell"})
    st.plotly_chart(C.candlestick(win, f"{tr['Name']} ({tr['Code']}) — 진입 {d:%Y-%m-%d}", marks),
                    use_container_width=True)
    info = {"등락률": f"{tr['chg']:.2f}%", "고가마감도": f"{tr['close_loc']:.2f}",
            "거래량배수": f"{tr[f'vol_ratio_{p.vol_window}']:.2f}",
            f"지수 {p.market_ma}일 이격": f"{tr[f'idx_dist_{p.market_ma}'] * 100:.2f}%",
            "거래대금": f"{tr['Amount'] / 1e8:,.1f}억", "총수익(갭)": f"{tr['gross']:.2%}", "순수익": f"{tr['net']:.2%}",
            "순위/신호수": f"{tr['rank']}/{tr['n_signals']}"}
    st.dataframe(pd.DataFrame([info]), hide_index=True, use_container_width=True)
    if np.isnan(tr["gross"]):
        st.warning("청산 데이터 없음(상장폐지 등) — 가정 수익률 적용")
