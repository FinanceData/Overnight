import numpy as np
import pandas as pd
import streamlit as st
from common import features, page_setup, pct_style, sidebar_params

from fridaybet import charts as C
from fridaybet.config import WEEKDAY_KR
from fridaybet.metrics import PCT_KEYS
from fridaybet.sweep import OBJECTIVES, SWEEPABLE, expand_grid, neighborhood_stability, run_sweep, walk_forward

page_setup("파라미터 스윕", "🧮")
p, capital = sidebar_params()
feats, _ = features()
st.title("3 · 파라미터 스윕 (Parameter Sweep)")
st.caption("사이드바 값을 기준점으로, 선택한 파라미터만 격자로 바꿔 전 조합 백테스트. "
           "최적점보다 '넓은 고원(plateau)'이 있는지가 핵심 — 고립된 최고점은 과최적화 신호.")


def fmt_val(v):
    if isinstance(v, tuple):
        return "/".join(WEEKDAY_KR[i] for i in v)
    return str(v)


def parse_values(key: str, text: str) -> list:
    default = SWEEPABLE[key][1]
    out = []
    for tok in [t.strip() for t in text.split(",") if t.strip()]:
        d0 = default[0]
        if isinstance(d0, bool):
            out.append(tok.lower() in ("true", "1", "y", "yes", "o"))
        elif isinstance(d0, tuple):
            out.append((WEEKDAY_KR.index(tok),) if tok in WEEKDAY_KR else (int(tok),))
        elif isinstance(d0, str):
            out.append(tok)
        elif isinstance(d0, int) and not isinstance(d0, bool) and key in ("vol_window", "market_ma", "max_positions"):
            out.append(int(float(tok)))
        else:
            out.append(float(tok))
    return out


keys = st.multiselect("스윕할 파라미터 (1~3개)", list(SWEEPABLE), default=["chg_min", "vol_ratio_min"],
                      format_func=lambda k: f"{SWEEPABLE[k][0]} [{k}]", max_selections=3)
grid = {}
cols = st.columns(max(len(keys), 1))
for c, k in zip(cols, keys, strict=False):
    default = ", ".join(fmt_val(v) if isinstance(v, tuple) else str(v) for v in SWEEPABLE[k][1])
    txt = c.text_input(f"{SWEEPABLE[k][0]} 후보값(쉼표 구분)", default, key=f"sw_{k}")
    try:
        grid[k] = parse_values(k, txt)
    except ValueError:
        c.error("값 형식 오류")
c1, c2, c3 = st.columns(3)
objective = c1.selectbox("목표 지표", OBJECTIVES, index=1)
min_trades = c2.number_input("최소 거래 수(미달 조합 제외)", 0, 5000, 50, 10)
n_combo = int(np.prod([len(v) for v in grid.values()])) if grid else 0
c3.metric("조합 수", f"{n_combo:,}")

if st.button("▶ 스윕 실행", type="primary", disabled=n_combo == 0 or n_combo > 3000):
    bar = st.progress(0.0, "시작")
    res, curves = run_sweep(feats, p, grid, progress=lambda f, s: bar.progress(f, s), keep_equity=True)
    bar.empty()
    st.session_state["sweep"] = {"res": res, "curves": curves, "grid": grid, "params": p, "objective": objective}
if n_combo > 3000:
    st.warning("조합 3,000개 초과 — 후보값 축소 필요")

sw = st.session_state.get("sweep")
if not sw:
    st.info("파라미터와 후보값 선택 후 실행")
    st.stop()

res: pd.DataFrame = sw["res"].copy()
keys_run = list(sw["grid"])
base = sw["params"]
valid = res[res["거래수"] >= min_trades].copy()
is_pct = objective in PCT_KEYS
for k in keys_run:  # 정렬 가능한 표시용 문자열 변환
    if isinstance(sw["grid"][k][0], tuple):
        valid[k] = valid[k].map(lambda s: "/".join(WEEKDAY_KR[int(x)] for x in s.strip("(),").split(",") if x.strip()))
valid = neighborhood_stability(valid, keys_run, objective) if len(valid) else valid
base_val = {k: getattr(base, k) for k in keys_run}

st.subheader("결과")
if valid.empty:
    st.warning("최소 거래 수를 만족하는 조합 없음")
    st.stop()

best = valid.sort_values(objective, ascending=False).iloc[0]
c = st.columns(4)
c[0].metric(f"최고 {objective}", f"{best[objective] * 100:.2f}%" if is_pct else f"{best[objective]:.2f}")
c[1].markdown("**최고 조합**  \n" + "  \n".join(f"`{k}` = **{best[k]}**" for k in keys_run))
c[2].metric(f"{objective} 중앙값(전 조합)", f"{valid[objective].median() * 100:.2f}%" if is_pct
            else f"{valid[objective].median():.2f}")
c[3].metric("양(+) CAGR 조합 비율", f"{(valid['CAGR'] > 0).mean():.0%}")

if len(keys_run) == 1:
    k = keys_run[0]
    mets = ["CAGR", "Sharpe", "MDD", "건평균수익률", "기간승률", "거래수"]
    cc = st.columns(3)
    for i, mname in enumerate(mets):
        cc[i % 3].plotly_chart(C.sweep_lines(valid, k, mname, None, mname in PCT_KEYS, title=mname, height=300),
                               use_container_width=True)
else:
    kx, ky = keys_run[1], keys_run[0]
    facet = None
    data = valid
    if len(keys_run) == 3:
        kf = keys_run[2]
        opts = sorted(valid[kf].unique(), key=str)
        facet = st.select_slider(f"3번째 파라미터 [{kf}] 고정값", opts, value=opts[len(opts) // 2])
        data = valid[valid[kf] == facet]
    show_metric = st.radio("히트맵 지표", [objective, f"{objective}_이웃평균", "거래수", "CAGR", "MDD", "건평균수익률"],
                           horizontal=True)
    pv = data.pivot_table(index=ky, columns=kx, values=show_metric, aggfunc="mean")
    pv.index.name, pv.columns.name = ky, kx
    hl = (base_val[ky], base_val[kx]) if base_val[ky] in pv.index and base_val[kx] in pv.columns else None
    pct_flag = show_metric.replace("_이웃평균", "") in PCT_KEYS
    st.plotly_chart(C.sweep_heatmap(pv, show_metric, pct_flag, title=f"{show_metric} 히트맵 (□ = 현재 사이드바 값)",
                                    diverging=show_metric != "거래수", highlight=hl), use_container_width=True)
    st.plotly_chart(C.sweep_lines(data, kx, objective, ky, is_pct, title=f"{kx}별 {objective} (선 = {ky})"),
                    use_container_width=True)

c1, c2 = st.columns([3, 2])
c1.plotly_chart(C.histogram(valid[objective], f"전 조합 {objective} 분포 — 넓게 양(+)이면 견고",
                            xfmt=".1%" if is_pct else ".2f", nbins=40,
                            vlines={"최고": best[objective], "중앙값": valid[objective].median()}),
                use_container_width=True)
top = valid.sort_values(objective, ascending=False).head(5)
curves = {f"#{i + 1} " + ", ".join(f"{k}={r[k]}" for k in keys_run): sw["curves"][idx] * capital
          for i, (idx, r) in enumerate(top.iterrows()) if idx in sw["curves"]}
c2.plotly_chart(C.equity_chart(dict(list(curves.items())[:4]), "상위 4개 조합 자산곡선", height=380),
                use_container_width=True)

show_cols = keys_run + [objective, f"{objective}_이웃평균", "CAGR", "MDD", "Sharpe", "기간승률", "건평균수익률",
                        "건승률", "거래수", "거래기간수"]
show_cols = list(dict.fromkeys(show_cols))
tbl_show = valid.sort_values(objective, ascending=False)[show_cols].copy()
for k in keys_run:
    if pd.api.types.is_float_dtype(tbl_show[k]):
        tbl_show[k] = tbl_show[k].map(lambda v: f"{v:g}")
st.dataframe(pct_style(tbl_show,
                       [c for c in show_cols if c.replace("_이웃평균", "") in PCT_KEYS],
                       ["Sharpe", "Calmar", "Sortino"] + [c for c in show_cols if c.endswith("이웃평균")
                                                          and c.replace("_이웃평균", "") not in PCT_KEYS]),
             use_container_width=True, height=400, hide_index=True)
st.download_button("스윕 결과 CSV", valid.to_csv(index=False).encode("utf-8-sig"), "sweep.csv", "text/csv")

st.divider()
st.subheader("워크포워드 검증 (표본외)")
st.caption("학습 구간에서 위 격자 중 목표 지표 최고 조합을 고르고, 바로 다음 구간에 적용 → 반복. "
           "표본외 성과가 기본값과 비슷하거나 낫다면 파라미터 선택 과정 자체가 유효.")
c1, c2, c3 = st.columns(3)
tr_y = c1.number_input("학습 기간(년)", 1, 8, 3)
te_y = c2.number_input("검증 기간(년)", 1, 3, 1)
wf_obj = c3.selectbox("선택 기준 지표", OBJECTIVES, index=1, key="wf_obj")
n_wf = len(expand_grid(sw["grid"]))
if st.button(f"▶ 워크포워드 실행 (조합 {n_wf} × 구간)", disabled=n_wf > 400):
    bar = st.progress(0.0)
    folds, oos = walk_forward(feats, base, sw["grid"], wf_obj, int(tr_y), int(te_y), min_trades=int(min_trades) // 4,
                              progress=lambda f, s: bar.progress(f, s))
    bar.empty()
    st.session_state["wf"] = (folds, oos)
if n_wf > 400:
    st.caption("워크포워드는 조합 400개 이하에서 실행")
wf = st.session_state.get("wf")
if wf:
    folds, oos = wf
    if len(oos):
        eq = pd.DataFrame({"워크포워드(구간별 최적 → 다음 구간)": oos["equity"] * capital,
                           "기본값 고정": oos["default_equity"] * capital})
        st.plotly_chart(C.equity_chart(eq.to_dict("series"), "표본외 누적 자산 비교"), use_container_width=True)
        tot_wf, tot_def = oos["equity"].iloc[-1] - 1, oos["default_equity"].iloc[-1] - 1
        st.info(f"표본외 누적수익: 워크포워드 **{tot_wf:.1%}** vs 기본값 고정 **{tot_def:.1%}**")
    st.dataframe(pct_style(folds, [c for c in folds.columns if any(x in c for x in ("CAGR", "MDD", "승률"))]
                           + ([f"학습 {wf_obj}", f"검증 {wf_obj}"] if wf_obj in PCT_KEYS else []),
                           [] if wf_obj in PCT_KEYS else [f"학습 {wf_obj}", f"검증 {wf_obj}"]),
                 use_container_width=True, hide_index=True)
