import pandas as pd
import streamlit as st
from common import features, get_code_px, page_setup, pct_style, sidebar_params

from fridaybet import charts as C
from fridaybet.config import WEEKDAY_KR
from fridaybet.strategy import condition_masks, select_trades

page_setup("신호 탐색", "🔎")
p, capital = sidebar_params()
feats, meta = features()
st.title("5 · 신호 탐색")
st.caption("특정 진입일의 신호 종목과 조건값 확인. 기본 선택 = 데이터상 가장 최근 진입 가능일(실전 점검용).")

dates = feats.loc[feats["weekday"].isin(p.entry_weekdays) if not p.week_last else feats["is_week_last"], "Date"]
dates = sorted(pd.DatetimeIndex(dates.unique()), reverse=True)
d = st.selectbox("진입일", dates, format_func=lambda x: f"{x:%Y-%m-%d} ({WEEKDAY_KR[x.day_of_week]})")
day = feats[feats["Date"] == d]
q = p.with_(start=str(d.date()), end=str(d.date()))
masks = condition_masks(day, q)
st.markdown("**조건별 통과 종목 수(누적)**")
cum, rows = None, []
for k, m in masks.items():
    cum = m if cum is None else cum & m
    rows.append({"조건": k, "단독 통과": int(m.sum()), "누적 통과": int(cum.sum())})
st.dataframe(pd.DataFrame(rows).set_index("조건").T, use_container_width=True)

q_open = q.with_()  # 데이터 끝 날짜는 청산 미확정 → 신호만 표시
t = select_trades(day, q_open)
if t.empty:
    import numpy as np

    m_all = np.ones(len(day), bool)
    for k, m in masks.items():
        if k != "청산확정":
            m_all &= m
    if m_all.any():
        st.info("신호는 있으나 아직 청산 데이터 없음(데이터 마지막 날)")
        t = day[m_all].sort_values(f"vol_ratio_{p.vol_window}", ascending=False).assign(
            rank=lambda x: range(1, len(x) + 1), net=float("nan"), gross=float("nan"),
            selected=lambda x: x["rank"] <= (p.max_positions or 10**6))
    else:
        st.warning("이 날 신호 없음")
        st.stop()
mkt = {m: day.loc[day["Market"] == m, f"idx_dist_{p.market_ma}"].iloc[0] for m in ("KOSPI", "KOSDAQ")
       if (day["Market"] == m).any()}
st.markdown("시장 필터: " + " · ".join(f"{k} 지수 {p.market_ma}일선 대비 **{v * 100:+.2f}%**" for k, v in mkt.items()))
show = t[["rank", "selected", "Code", "Name", "Market", "Close", "chg", "close_loc", f"vol_ratio_{p.vol_window}",
          "Amount", "gross", "net"]].copy()
show["Amount"] = show["Amount"] / 1e8
show = show.rename(columns={"Amount": "거래대금(억)", f"vol_ratio_{p.vol_window}": "거래량배수"})
st.dataframe(pct_style(show, ["gross", "net"], ["chg", "close_loc", "거래량배수", "거래대금(억)"]),
             hide_index=True, use_container_width=True)
if t["selected"].any() and t.loc[t["selected"], "net"].notna().all():
    w = 1 / p.max_positions if p.max_positions else 1 / len(t)
    st.metric("이 날 포트폴리오 순수익률", f"{(t.loc[t['selected'], 'net'] * w).sum():+.2%}")

pick = st.selectbox("차트 종목", t.index, format_func=lambda i: f"{t.at[i, 'rank']}. {t.at[i, 'Name']}")
r = t.loc[pick]
px = get_code_px(str(r["Code"]), d.year - 1, min(d.year + 1, pd.Timestamp(meta["data_end"]).year))
px = px[px["Volume"] > 0].copy()
px["vol_ma"] = px["Volume"].shift(1).rolling(p.vol_window).mean()
win = px[(px["Date"] >= d - pd.Timedelta(days=90)) & (px["Date"] <= d + pd.Timedelta(days=14))]
marks = [{"date": d, "price": float(r["Close"]), "label": "매수(종가)", "kind": "buy"}]
if pd.notna(r.get("exit_date")):
    ex = px[px["Date"] == r["exit_date"]]
    if len(ex):
        marks.append({"date": ex["Date"].iloc[0], "price": float(ex["Open"].iloc[0]), "label": "매도(시가)",
                      "kind": "sell"})
st.plotly_chart(C.candlestick(win, f"{r['Name']} ({r['Code']})", marks), use_container_width=True)
