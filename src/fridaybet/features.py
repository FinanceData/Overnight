"""전략 판단용 피처 계산 (미래 정보 사용 금지 원칙).

모든 진입 조건 피처는 t일 장 마감 시점까지의 정보만 사용.
청산 관련 컬럼(ret_on 등)만 t+1 이후 정보 사용 — 성과 계산 전용.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE_DIR, INDEX_MA_WINDOWS, LIMIT_CHANGE_DATE, VOLUME_WINDOWS
from .data import load_index, load_marcap

log = logging.getLogger(__name__)

FEATURES_VERSION = 3

EXIT_NORMAL, EXIT_DELAYED, EXIT_DELISTED, EXIT_NODATA = 0, 1, 2, 3
EXIT_STATUS_LABEL = {0: "정상(익일)", 1: "지연(거래정지 후)", 2: "상장폐지", 3: "데이터 종료"}

_REIT_RE = re.compile(r"리츠")
_SPAC_RE = re.compile(r"스팩|SPAC", re.IGNORECASE)


def classify_security(code: pd.Series, name: pd.Series, dept: pd.Series) -> pd.DataFrame:
    """보통주·스팩·리츠·관리종목 플래그."""
    name = name.astype(str)
    dept = dept.astype("string").fillna("")
    is_common = code.astype(str).str.endswith("0")
    is_spac = name.str.contains(_SPAC_RE) | dept.str.contains("SPAC")
    is_reit = name.str.contains(_REIT_RE) & ~name.str.startswith("메리츠")
    is_managed = dept.str.contains("관리종목|투자주의환기")
    return pd.DataFrame({"is_common": is_common, "is_spac": is_spac,
                         "is_reit": is_reit, "is_managed": is_managed})


def trading_calendar(raw: pd.DataFrame) -> pd.DatetimeIndex:
    """거래 발생일(전 종목 거래량 합 > 0) 달력."""
    vol = raw.groupby("Date")["Volume"].sum()
    return pd.DatetimeIndex(vol[vol > 0].index.sort_values())


def compute_features(raw: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """raw(Code, Date 정렬) → 행별 피처.

    반환 컬럼 주요 의미
      chg          : 전일(기준가) 대비 등락률 %, KRX 제공값
      close_loc    : (종가-저가)/(고가-저가), 고가=저가면 NaN
      vol_ratio_w  : 당일 거래량 / 직전 w거래일 평균 거래량 (당일 미포함)
      idx_dist_w   : 해당 시장 지수 종가 / 지수 w일 이평 - 1 (당일 포함 이평)
      ret_on       : t 종가 매수 → 다음 거래 가능일 시가 매도, 기업행위 수정 총수익률
      ret_oc       : t 종가 매수 → 다음 거래 가능일 종가 매도(변형 비교용)
      exit_status  : 0 정상, 1 정지 후 지연, 2 상장폐지(청산 불가), 3 데이터 끝
    """
    t0 = time.time()
    df = raw.reset_index(drop=True)
    code = df["Code"].to_numpy()
    new_code = np.r_[True, code[1:] != code[:-1]]
    grp = np.cumsum(new_code) - 1  # 종목 그룹 id (정렬 전제)
    n = len(df)
    pos = np.arange(n)
    first_pos = pos[new_code][grp]
    last_pos = np.r_[pos[new_code][1:] - 1, n - 1][grp]

    o = df["Open"].to_numpy(float)
    h = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    v = df["Volume"].to_numpy(float)
    base = c - df["Changes"].to_numpy(float)  # KRX 기준가(기업행위 반영)
    tradable = (v > 0) & (o > 0) & (h > 0) & (lo > 0) & (base > 0)

    out = pd.DataFrame({
        "Date": df["Date"].to_numpy(),
        "Code": df["Code"].astype(str).to_numpy(),
        "Name": df["Name"].astype(str).to_numpy(),
        "Market": df["Market"].astype(str).to_numpy(),
    })
    flags = classify_security(df["Code"], df["Name"], df["Dept"] if "Dept" in df else pd.Series([""] * n))
    for col in flags:
        out[col] = flags[col].to_numpy()

    out["Open"], out["High"], out["Low"], out["Close"] = o, h, lo, c
    out["Volume"] = v
    out["Amount"] = df["Amount"].to_numpy(float)
    out["Marcap"] = df["Marcap"].to_numpy(float)
    out["chg"] = df["ChangesRatio"].to_numpy(float)
    rng = h - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        out["close_loc"] = np.where(rng > 0, (c - lo) / rng, np.nan)
        out["gap_open"] = np.where(base > 0, o / base - 1, np.nan) * 100  # 당일 시가 갭(참고)

    # 상한가 마감 판정: 가격제한폭 - 0.5%p 이상
    limit = np.where(out["Date"] >= pd.Timestamp(LIMIT_CHANGE_DATE), 30.0, 15.0)
    out["is_limit_up"] = out["chg"].to_numpy() >= limit - 0.5

    # 거래량 배수: 직전 w행(=해당 종목 직전 w거래일) 평균, 당일 미포함
    vser = pd.Series(v)
    g = vser.groupby(grp)
    for w in VOLUME_WINDOWS:
        ma = g.transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=w).mean()).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"vol_ratio_{w}"] = np.where(ma > 0, v / ma, np.nan)

    # 시장 지수 이평 이격도
    cal = trading_calendar(df)
    idx = index.reindex(index.index.union(cal)).sort_index().ffill()
    for w in INDEX_MA_WINDOWS:
        ma = index.rolling(w, min_periods=w).mean()
        ma = ma.reindex(idx.index).ffill()
        dist = (idx / ma - 1).reindex(cal)
        for mkt in ("KOSPI", "KOSDAQ"):
            m = out["Market"].to_numpy() == mkt
            if mkt in dist:
                out.loc[m, f"idx_dist_{w}"] = dist[mkt].reindex(out.loc[m, "Date"]).to_numpy()

    # ---- 청산(익일 시가) 수익률 -------------------------------------------
    # 다음 거래가능 행 j 탐색 (같은 종목 내)
    nxt = np.where(tradable, pos, n)  # 거래가능 행 위치, 아니면 n
    # 뒤에서부터 누적 최소 → i 이후(포함) 첫 거래가능 위치; 종목 경계는 last_pos로 차단
    rev_min = np.minimum.accumulate(nxt[::-1])[::-1]
    j = np.r_[rev_min[1:], n]  # i+1 이후 첫 거래가능
    j = np.where(j <= last_pos, j, -1)
    has_exit = j >= 0
    jj = np.where(has_exit, j, 0)

    # 정지 기간 중 기준가 변동(기업행위) 누적: L = cumsum(log(Close/base)) per code
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(base > 0, np.log(np.where(c > 0, c, np.nan) / base), 0.0)
    lr = np.nan_to_num(lr)
    L = np.cumsum(lr)
    L = L - (L[first_pos] - lr[first_pos])  # 종목별 재시작
    # i+1..j-1 구간 누적 = L[j-1] - L[i]
    mid = np.where(has_exit, L[np.maximum(jj - 1, 0)] - L, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_on = np.exp(np.log(o[jj] / base[jj]) + mid) - 1
        ret_oc = np.exp(np.log(c[jj] / base[jj]) + mid) - 1
    out["ret_on"] = np.where(has_exit, ret_on, np.nan)
    out["ret_oc"] = np.where(has_exit, ret_oc, np.nan)
    out["exit_date"] = np.where(has_exit, out["Date"].to_numpy()[jj], np.datetime64("NaT", "ns"))
    out["exit_date"] = pd.to_datetime(out["exit_date"])

    # 상태 분류
    cal_pos = pd.Series(np.arange(len(cal)), index=cal)
    di = cal_pos.reindex(out["Date"]).to_numpy()
    dj = cal_pos.reindex(out["exit_date"]).to_numpy()
    lag = dj - di
    last_date = cal.max()
    code_last_date = out["Date"].to_numpy()[last_pos]
    status = np.full(n, EXIT_NORMAL, dtype=np.int8)
    status[has_exit & (lag > 1)] = EXIT_DELAYED
    status[~has_exit & (code_last_date < last_date)] = EXIT_DELISTED
    status[~has_exit & (code_last_date >= last_date)] = EXIT_NODATA
    out["exit_status"] = status
    out["exit_lag"] = np.where(has_exit, lag, np.nan)

    # 요일·주 마지막 거래일
    dates = pd.DatetimeIndex(out["Date"])
    out["weekday"] = dates.day_of_week.astype(np.int8)
    iso = cal.isocalendar()
    wk = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    last_of_week = pd.Series(wk.values, index=cal)
    last_of_week = last_of_week.ne(last_of_week.shift(-1))
    out["is_week_last"] = last_of_week.reindex(dates).to_numpy()
    out["tradable"] = tradable

    log.info("features computed in %.1fs (%d rows)", time.time() - t0, n)
    return out


def _compact(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == np.float64 and col not in ("Amount", "Marcap", "Volume"):
            df[col] = df[col].astype(np.float32)
    for col in ("Code", "Name", "Market"):
        df[col] = df[col].astype("category")
    return df


def build_feature_table(start_year: int, end_year: int, index_source: str = "auto",
                        cache_dir: Path = CACHE_DIR) -> tuple[pd.DataFrame, dict]:
    """원자료 → 피처 → 유니버스 기본 필터(보통주·스팩·리츠 제외·거래가능) 적용 테이블."""
    raw = load_marcap(start_year, end_year)
    start = raw["Date"].min().strftime("%Y-%m-%d")
    end = raw["Date"].max().strftime("%Y-%m-%d")
    index, src = load_index(
        (raw["Date"].min() - pd.Timedelta(days=250)).strftime("%Y-%m-%d"), end, raw=raw,
        source=index_source, cache_dir=cache_dir)
    feats = compute_features(raw, index)
    meta = {
        "version": FEATURES_VERSION, "start_year": start_year, "end_year": end_year,
        "data_start": start, "data_end": end, "index_source": src,
        "raw_rows": int(len(raw)), "raw_codes": int(raw["Code"].nunique()),
    }
    keep = feats["tradable"] & feats["is_common"] & ~feats["is_spac"] & ~feats["is_reit"]
    meta["universe_rows"] = int(keep.sum())
    feats = feats[keep].drop(columns=["tradable", "is_common", "is_spac", "is_reit"])
    feats = _compact(feats.reset_index(drop=True))
    return feats, meta


def feature_cache_path(start_year: int, end_year: int, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"features_v{FEATURES_VERSION}_{start_year}_{end_year}.parquet"


def load_or_build_features(start_year: int, end_year: int, rebuild: bool = False,
                           index_source: str = "auto",
                           cache_dir: Path = CACHE_DIR) -> tuple[pd.DataFrame, dict]:
    import json

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = feature_cache_path(start_year, end_year, cache_dir)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists() and not rebuild:
        return pd.read_parquet(path), json.loads(meta_path.read_text())
    feats, meta = build_feature_table(start_year, end_year, index_source, cache_dir)
    feats.to_parquet(path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return feats, meta
