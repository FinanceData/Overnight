"""marcap 일별 전종목 데이터 및 시장 지수 로딩."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE_DIR, find_marcap_dir

log = logging.getLogger(__name__)

RAW_COLS = [
    "Date", "Code", "Name", "Market", "Dept", "Open", "High", "Low", "Close",
    "Changes", "ChangesRatio", "Volume", "Amount", "Marcap", "Stocks",
]


def available_years(marcap_dir: Path | None = None) -> list[int]:
    d = marcap_dir or find_marcap_dir()
    return sorted(int(p.stem.split("-")[1]) for p in d.glob("marcap-*.parquet"))


def load_marcap(start_year: int, end_year: int, marcap_dir: Path | None = None,
                markets: tuple[str, ...] = ("KOSPI", "KOSDAQ")) -> pd.DataFrame:
    """연도 범위의 marcap 원자료 로드.

    - 'KOSDAQ GLOBAL'은 KOSDAQ으로 통합, KONEX 제외
    - 거래정지(Volume=0) 행은 유지: 기업행위·정지 기간 추적에 필요
    - (Code, Date) 정렬 반환
    """
    d = marcap_dir or find_marcap_dir()
    frames = []
    for y in range(start_year, end_year + 1):
        f = d / f"marcap-{y}.parquet"
        if not f.exists():
            log.warning("missing %s", f)
            continue
        df = pd.read_parquet(f)
        if "ChagesRatio" in df.columns:  # 구버전 컬럼명
            df = df.rename(columns={"ChagesRatio": "ChangesRatio"})
        frames.append(df[[c for c in RAW_COLS if c in df.columns]])
    if not frames:
        raise FileNotFoundError(f"{d}에 {start_year}~{end_year} 데이터 없음")
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"]).astype("datetime64[ns]")
    df["Market"] = df["Market"].replace({"KOSDAQ GLOBAL": "KOSDAQ"})
    df = df[df["Market"].isin(markets)]
    df = df.drop_duplicates(["Date", "Code"], keep="last")
    df = df.sort_values(["Code", "Date"]).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# 시장 지수
# ----------------------------------------------------------------------------

def build_proxy_index(raw: pd.DataFrame) -> pd.DataFrame:
    """marcap 자체로 시가총액가중 수익률 지수 생성(FDR 불가 시 대체·교차검증용).

    일간 수익률 = Σ(전일 시총_i × r_i) / Σ 전일 시총_i,  r_i = Close/기준가 - 1
    기준가(Close - Changes)가 기업행위를 반영하므로 신규상장·증자로 인한 왜곡 없음.
    """
    df = raw[["Date", "Code", "Market", "Close", "Changes", "Marcap", "Volume"]].copy()
    base = df["Close"] - df["Changes"]
    df["r"] = np.where(base > 0, df["Close"] / base - 1, np.nan)
    df["w"] = df.groupby("Code")["Marcap"].shift(1)
    df = df[df["r"].notna() & df["w"].notna()]
    df["wr"] = df["w"] * df["r"]
    agg = df.groupby(["Date", "Market"])[["wr", "w"]].sum()
    ret = (agg["wr"] / agg["w"]).unstack("Market").sort_index()
    idx = (1 + ret.fillna(0)).cumprod() * 1000
    return idx


def load_index(start: str, end: str, raw: pd.DataFrame | None = None,
               source: str = "auto", cache_dir: Path = CACHE_DIR) -> tuple[pd.DataFrame, str]:
    """KOSPI·KOSDAQ 종가(컬럼 'KOSPI','KOSDAQ') 반환.

    source: 'auto'(FDR → 캐시 → marcap 프록시), 'fdr', 'proxy'
    반환: (지수 DataFrame, 실제 사용 소스명)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "index_fdr.parquet"
    if source in ("auto", "fdr"):
        try:
            import FinanceDataReader as fdr

            ks = fdr.DataReader("KS11", start, end)["Close"]
            kq = fdr.DataReader("KQ11", start, end)["Close"]
            idx = pd.concat({"KOSPI": ks, "KOSDAQ": kq}, axis=1).sort_index()
            idx.index = pd.to_datetime(idx.index).astype("datetime64[ns]")
            idx.index.name = "Date"
            if len(idx) > 100:
                if cache.exists():  # 캐시 병합(기간 확장)
                    old = pd.read_parquet(cache)
                    idx = pd.concat([old[~old.index.isin(idx.index)], idx]).sort_index()
                idx.to_parquet(cache)
                return idx.loc[start:end], "fdr"
        except Exception as e:  # 네트워크 불가 등
            log.warning("FDR 지수 조회 실패: %s", e)
        if cache.exists():
            idx = pd.read_parquet(cache)
            if idx.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=10):
                return idx.loc[start:end], "fdr-cache"
        if source == "fdr":
            raise RuntimeError("FDR 지수 사용 불가")
    if raw is None:
        raise RuntimeError("프록시 지수 생성에 raw 데이터 필요")
    idx = build_proxy_index(raw)
    return idx.loc[start:end], "proxy"


def load_code(code: str, start_year: int, end_year: int, marcap_dir: Path | None = None) -> pd.DataFrame:
    """단일 종목 원자료(parquet 필터로 빠르게 로드)."""
    d = marcap_dir or find_marcap_dir()
    frames = []
    for y in range(start_year, end_year + 1):
        f = d / f"marcap-{y}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f, filters=[("Code", "==", code)]))
    if not frames:
        return pd.DataFrame(columns=RAW_COLS)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"]).astype("datetime64[ns]")
    return df.sort_values("Date").reset_index(drop=True)
