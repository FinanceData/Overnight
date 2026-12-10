"""명령행 인터페이스: build / backtest / sweep / validate."""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from .backtest import run_backtest, yearly_table
from .data import available_years
from .features import load_or_build_features
from .metrics import format_metrics
from .strategy import StrategyParams


def _feats(args):
    yrs = available_years()
    return load_or_build_features(max(args.start_year, yrs[0]), yrs[-1], rebuild=getattr(args, "rebuild", False))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fridaybet", description="금요일 종가 베팅 백테스트")
    ap.add_argument("--start-year", type=int, default=2012)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="피처 캐시 생성")
    b.add_argument("--rebuild", action="store_true")
    bt = sub.add_parser("backtest", help="백테스트 실행")
    bt.add_argument("--params", default="{}", help='JSON, 예: {"max_positions":0,"chg_min":2}')
    sw = sub.add_parser("sweep", help="파라미터 스윕")
    sw.add_argument("--grid", required=True, help='JSON, 예: {"chg_min":[2,3,4],"vol_ratio_min":[2,3]}')
    sw.add_argument("--sort", default="Sharpe")
    sw.add_argument("--out", default=None)
    sub.add_parser("validate", help="검증 요약(절단·독립재계산·무작위·슬리피지)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 40)

    feats, meta = _feats(args)
    if args.cmd == "build":
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.cmd == "backtest":
        p = StrategyParams().with_(**json.loads(args.params))
        r = run_backtest(feats, p)
        print(format_metrics(r.metrics).to_string(index=False))
        print(yearly_table(r).round(4))
    elif args.cmd == "sweep":
        from .sweep import run_sweep

        res, _ = run_sweep(feats, StrategyParams(), json.loads(args.grid))
        res = res.sort_values(args.sort, ascending=False)
        print(res.head(30).round(4).to_string(index=False))
        if args.out:
            res.to_csv(args.out, index=False)
    elif args.cmd == "validate":
        from . import validation as V
        from .data import load_index, load_marcap

        p = StrategyParams()
        r = run_backtest(feats, p)
        y1 = int(meta["data_end"][:4])
        raw = load_marcap(y1 - 1, y1)
        idx, src = load_index(f"{y1 - 2}-01-01", meta["data_end"], raw=raw)
        dates = [d for d in r.selected["Date"].unique() if pd.Timestamp(d).year >= y1 - 1][-3:]
        print("== 절단 테스트 ==")
        print(V.lookahead_truncation_test(raw, idx, dates).to_string(index=False))
        print("== 독립 재계산 ==")
        print(V.naive_crosscheck(raw, idx, feats[feats["Date"].dt.year >= y1 - 1], p, dates).to_string(index=False))
        print("== 지수 교차검증 ==", V.index_crosscheck(raw, idx)[0])
        rs = V.random_selection_test(feats, r, 500)
        print(f"== 무작위 선택 == 전략 {rs['strategy_mean']:.4%}, 무작위 평균 {rs['sim_mean'].mean():.4%}, p={rs['p_mean']:.4f}")
        print({k: v for k, v in V.significance(r).items() if k != "_boot"})
        print(V.slippage_sensitivity(feats, p).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
