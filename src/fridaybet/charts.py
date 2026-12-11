"""Plotly 차트 모음.

색 규칙(dataviz 기준 팔레트)
- 범주형 고정 순서: 전략 blue → 벤치마크 orange → 보조 aqua (순위로 재배정 금지)
- 발산형(수익률 부호): 한국 관례 상승=red, 하락=blue, 0=gray
- 순차형(크기): blue 단색 명→암
- 이중 y축 금지: 수량이 다르면 별도 차트로 분리
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
UP, DOWN, MID = "#ec4647", "#257de0", "#bdbdbd"
GRID = "rgba(128,128,128,0.18)"
DIVERGING = [[0.0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f4a3a3"], [1.0, "#c42a2b"]]
SEQUENTIAL = [[0.0, "#cce3fd"], [0.5, "#519ced"], [1.0, "#0e3d7e"]]


def _layout(fig: go.Figure, title: str = "", height: int = 380, yfmt: str | None = None,
            xtitle: str | None = None, ytitle: str | None = None, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15)),
        height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, title=xtitle)
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor="rgba(128,128,128,0.45)", title=ytitle)
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    return fig


def equity_chart(curves: dict[str, pd.Series], title: str = "누적 자산 곡선", log: bool = True,
                 height: int = 420) -> go.Figure:
    """curves: {이름: 자산 시계열}. 첫 항목=전략(blue)."""
    fig = go.Figure()
    colors = [S1, S2, S3, S4]
    for i, (name, s) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines",
                                 line=dict(color=colors[i % 4], width=2),
                                 hovertemplate="%{y:,.0f}<extra>" + name + "</extra>"))
    _layout(fig, title, height, yfmt=",.0f", legend=len(curves) > 1)
    if log:
        fig.update_yaxes(type="log")
    return fig


def drawdown_chart(dd: pd.Series, title: str = "낙폭(Drawdown)", height: int = 240) -> go.Figure:
    fig = go.Figure(go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", mode="lines",
                               line=dict(color=DOWN, width=1.5), fillcolor="rgba(37,125,224,0.25)",
                               name="낙폭", hovertemplate="%{y:.2%}<extra></extra>"))
    return _layout(fig, title, height, yfmt=".0%", legend=False)


def period_returns_bar(per: pd.DataFrame, title: str = "진입일별 포트폴리오 수익률",
                       height: int = 280) -> go.Figure:
    r = per["ret"]
    fig = go.Figure(go.Bar(x=r.index, y=r.values, marker_color=np.where(r >= 0, UP, DOWN),
                           marker_line_width=0, name="수익률",
                           customdata=per["n_pos"], hovertemplate="%{y:.2%} · 보유 %{customdata}종목<extra></extra>"))
    return _layout(fig, title, height, yfmt=".1%", legend=False)


def histogram(x: pd.Series, title: str, xfmt: str = ".1%", nbins: int = 80,
              vlines: dict[str, float] | None = None, height: int = 320, color: str = S1) -> go.Figure:
    fig = go.Figure(go.Histogram(x=x, nbinsx=nbins, marker_color=color, marker_line_color="white",
                                 marker_line_width=1, name="빈도"))
    for i, (name, v) in enumerate((vlines or {}).items()):
        fig.add_vline(x=v, line_width=2, line_dash="dash" if i else "solid",
                      line_color=[UP, "#666666", S3][i % 3],
                      annotation_text=f"{name} {v:.2%}" if "%" in xfmt else f"{name} {v:,.2f}",
                      annotation_position="top")
    _layout(fig, title, height, legend=False)
    fig.update_xaxes(tickformat=xfmt)
    fig.update_layout(hovermode="closest", bargap=0.02)
    return fig


def signed_bar(x, y, title: str, yfmt: str = ".1%", height: int = 320, text: bool = True,
               customdata=None, hover_extra: str = "") -> go.Figure:
    y = np.asarray(y, float)
    fig = go.Figure(go.Bar(
        x=x, y=y, marker_color=np.where(y >= 0, UP, DOWN), marker_line_width=0,
        text=[f"{v:{yfmt}}" for v in y] if text else None, textposition="outside",
        customdata=customdata, hovertemplate="%{x}: %{y:" + yfmt + "}" + hover_extra + "<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height, yfmt=yfmt, legend=False)


def monthly_heatmap(tbl: pd.DataFrame, title: str = "월별 수익률(%)", height: int = 420) -> go.Figure:
    z = tbl.to_numpy(float) * 100
    lim = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{c}월" for c in tbl.columns], y=[str(i) for i in tbl.index],
        colorscale=[[0, DIVERGING[0][1]], [0.5, "#efefef"], [1, DIVERGING[-1][1]]], zmid=0,
        zmin=-lim, zmax=lim, text=np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:.1f}")(np.nan_to_num(z))),
        texttemplate="%{text}", textfont=dict(size=10), xgap=2, ygap=2,
        hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>", colorbar=dict(title="%")))
    fig.update_yaxes(autorange="reversed", type="category", dtick=1)
    fig.update_xaxes(type="category")
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, max(height, 26 * len(tbl) + 80), legend=False)


def rolling_chart(roll: pd.DataFrame, window: int, ref: float = 0.5, height: int = 300) -> go.Figure:
    fig = go.Figure(go.Scatter(x=roll.index, y=roll["rolling_win"], mode="lines",
                               line=dict(color=S1, width=2), name=f"최근 {window}회 기간승률",
                               hovertemplate="%{y:.1%}<extra></extra>"))
    fig.add_hline(y=ref, line_dash="dot", line_color="#666666", annotation_text=f"{ref:.0%}",
                  annotation_position="bottom right")
    return _layout(fig, f"롤링 기간승률 (최근 {window} 진입일 중 거래가 있던 기간 기준)", height, yfmt=".0%", legend=False)


def rolling_return_chart(roll: pd.DataFrame, window: int, height: int = 260) -> go.Figure:
    fig = go.Figure(go.Scatter(x=roll.index, y=roll["rolling_ret"], mode="lines", fill="tozeroy",
                               line=dict(color=S1, width=1.5), fillcolor="rgba(37,125,224,0.18)",
                               hovertemplate="%{y:.1%}<extra></extra>"))
    return _layout(fig, f"롤링 수익률 (최근 {window} 진입일 누적)", height, yfmt=".0%", legend=False)


def count_bar(s: pd.Series, title: str, height: int = 260, color: str = S1) -> go.Figure:
    fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=color, marker_line_width=0,
                           hovertemplate="%{x}: %{y:,}<extra></extra>"))
    return _layout(fig, title, height, legend=False)


def sweep_heatmap(pivot: pd.DataFrame, metric: str, pct: bool, title: str = "",
                  diverging: bool = True, highlight: tuple | None = None, height: int = 460) -> go.Figure:
    z = pivot.to_numpy(float)
    zz = z * 100 if pct else z
    fmt = ".2f"
    txt = np.where(np.isnan(zz), "", np.vectorize(lambda v: f"{v:{fmt}}")(np.nan_to_num(zz)))
    kw = dict(colorscale=DIVERGING, zmid=0) if diverging and np.nanmin(zz) < 0 < np.nanmax(zz) \
        else dict(colorscale=SEQUENTIAL)
    fig = go.Figure(go.Heatmap(
        z=zz, x=[str(c) for c in pivot.columns], y=[str(i) for i in pivot.index], text=txt,
        texttemplate="%{text}", textfont=dict(size=11), xgap=2, ygap=2,
        hovertemplate=f"{pivot.index.name}=%{{y}}<br>{pivot.columns.name}=%{{x}}<br>{metric}=%{{z:.2f}}"
                      + ("%" if pct else "") + "<extra></extra>",
        colorbar=dict(title=metric + (" (%)" if pct else "")), **kw))
    if highlight is not None:
        fig.add_trace(go.Scatter(x=[str(highlight[1])], y=[str(highlight[0])], mode="markers",
                                 marker=dict(symbol="square-open", size=34, color="#191919", line=dict(width=2.5)),
                                 name="기본값", hoverinfo="skip"))
    fig.update_xaxes(type="category", title=pivot.columns.name)
    fig.update_yaxes(type="category", title=pivot.index.name)
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height, legend=False)


def sweep_lines(df: pd.DataFrame, x: str, y: str, color: str | None, pct: bool, title: str = "",
                height: int = 380) -> go.Figure:
    fig = go.Figure()
    colors = [S1, S2, S3, S4, "#f2a600", "#ee7fac", "#008a17", "#ec4647"]
    groups = [(None, df)] if color is None else list(df.groupby(color, sort=True))
    for i, (g, d) in enumerate(groups):
        d = d.sort_values(x)
        name = "결과" if g is None else f"{color}={g}"
        fig.add_trace(go.Scatter(x=d[x].astype(str), y=d[y] * (100 if pct else 1), mode="lines+markers",
                                 name=name, line=dict(width=2, color=colors[i % 8]), marker=dict(size=8),
                                 hovertemplate=f"{x}=%{{x}}<br>{y}=%{{y:.2f}}" + ("%" if pct else "")
                                 + f"<extra>{name}</extra>"))
    fig.update_xaxes(type="category")
    _layout(fig, title, height, legend=len(groups) > 1, xtitle=x, ytitle=y + (" (%)" if pct else ""))
    fig.update_layout(hovermode="closest")
    return fig


def bucket_chart(tbl: pd.DataFrame, title: str, height: int = 360) -> go.Figure:
    """구간별 평균 순수익률(막대, ±1.96 표준오차) + 건수(하단 별도 패널)."""
    se = tbl["표준편차"] / np.sqrt(tbl["건수"])
    y = tbl["평균 순수익률"].to_numpy(float)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    fig.add_trace(go.Bar(x=tbl.index, y=y, marker_color=np.where(y >= 0, UP, DOWN), marker_line_width=0,
                         error_y=dict(type="data", array=1.96 * se, color="#666666", thickness=1.2),
                         customdata=np.c_[tbl["승률"], tbl["건수"]], name="평균 순수익률",
                         hovertemplate="%{x}<br>평균 %{y:.2%}<br>승률 %{customdata[0]:.1%}<br>%{customdata[1]:,}건<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=tbl.index, y=tbl["건수"], marker_color="#9dc8f7", marker_line_width=0, name="건수",
                         hovertemplate="%{y:,}건<extra></extra>"), row=2, col=1)
    fig.update_yaxes(tickformat=".1%", row=1, col=1)
    fig.update_yaxes(title="건수", row=2, col=1)
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height, legend=False)


def mc_hist(sim: np.ndarray, strat: float, pool_mean: float | None, title: str, xfmt: str = ".2%",
            height: int = 320) -> go.Figure:
    fig = go.Figure(go.Histogram(x=sim, nbinsx=50, marker_color="#9dc8f7", marker_line_color="white",
                                 marker_line_width=1, name="무작위 선택"))
    fig.add_vline(x=strat, line_color=UP, line_width=2.5, annotation_text=f"전략 {strat:{xfmt}}",
                  annotation_position="top left")
    if pool_mean is not None:
        fig.add_vline(x=pool_mean, line_color="#666666", line_dash="dot", line_width=1.5,
                      annotation_text=f"모집단 평균 {pool_mean:{xfmt}}", annotation_position="top right")
    fig.update_xaxes(tickformat=xfmt)
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height, legend=False)


def candlestick(px: pd.DataFrame, title: str, marks: list[dict] | None = None, height: int = 520) -> go.Figure:
    """px: Date, Open, High, Low, Close, Volume. marks: [{date, price, label, kind('buy'/'sell')}]"""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=px["Date"], open=px["Open"], high=px["High"], low=px["Low"], close=px["Close"],
                                 increasing_line_color=UP, decreasing_line_color=DOWN,
                                 increasing_fillcolor=UP, decreasing_fillcolor=DOWN, name="가격"), row=1, col=1)
    vol_color = np.where(px["Close"] >= px["Open"], UP, DOWN)
    fig.add_trace(go.Bar(x=px["Date"], y=px["Volume"], marker_color=vol_color, marker_line_width=0,
                         opacity=0.7, name="거래량"), row=2, col=1)
    if "vol_ma" in px:
        fig.add_trace(go.Scatter(x=px["Date"], y=px["vol_ma"], mode="lines", line=dict(color=S2, width=1.5),
                                 name="직전 20일 평균 거래량"), row=2, col=1)
    for m in marks or []:
        buy = m["kind"] == "buy"
        fig.add_trace(go.Scatter(
            x=[m["date"]], y=[m["price"]], mode="markers+text", text=[m["label"]],
            textposition="middle left" if buy else "middle right",
            marker=dict(symbol="triangle-up" if buy else "triangle-down", size=14,
                        color="#191919" if buy else S2, line=dict(width=2, color="white")),
            name=m["label"], hovertemplate=f"{m['label']} %{{y:,.0f}}<extra></extra>"), row=1, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return _layout(fig, title, height, legend=False)


def line_compare(df: pd.DataFrame, title: str, yfmt: str | None = None, height: int = 340,
                 xtitle: str | None = None, ytitle: str | None = None) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[col], mode="lines+markers" if len(df) < 30 else "lines",
                                 name=str(col), line=dict(width=2, color=[S1, S2, S3, S4][i % 4]),
                                 marker=dict(size=8)))
    return _layout(fig, title, height, yfmt=yfmt, legend=len(df.columns) > 1, xtitle=xtitle, ytitle=ytitle)


def scatter(x, y, title: str, xtitle: str, ytitle: str, hover=None, height: int = 380,
            xlog: bool = False) -> go.Figure:
    fig = go.Figure(go.Scattergl(x=x, y=y, mode="markers", text=hover,
                                 marker=dict(size=6, color=S1, opacity=0.45, line=dict(width=0)),
                                 hovertemplate="%{text}<br>x=%{x:.2f}<br>수익 %{y:.2%}<extra></extra>"))
    fig.add_hline(y=0, line_color="#666666", line_width=1)
    fig.update_yaxes(tickformat=".0%")
    if xlog:
        fig.update_xaxes(type="log")
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height, legend=False, xtitle=xtitle, ytitle=ytitle)
