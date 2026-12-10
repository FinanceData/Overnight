"""경로·상수 설정."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("FRIDAYBET_CACHE", PROJECT_ROOT / "data" / "cache"))

# marcap 저장소(data/*.parquet) 위치 후보. MARCAP_DIR 환경변수가 최우선.
_MARCAP_CANDIDATES = [
    PROJECT_ROOT / "marcap" / "data",
    PROJECT_ROOT / "data" / "marcap" / "data",
    PROJECT_ROOT.parent / "marcap" / "data",
    PROJECT_ROOT.parent / "financedata" / "marcap" / "data",
]

# 상한가 제도: 2015-06-15부터 ±30%, 이전 ±15%
LIMIT_CHANGE_DATE = "2015-06-15"

# 지수 이동평균 후보(시장 필터 스윕용)
INDEX_MA_WINDOWS = (5, 10, 20, 60, 120)

# 거래량 평균 기간 후보(거래량 배수 스윕용)
VOLUME_WINDOWS = (5, 10, 20, 60)

WEEKDAY_KR = ["월", "화", "수", "목", "금"]


def find_marcap_dir() -> Path:
    env = os.environ.get("MARCAP_DIR")
    if env:
        p = Path(env)
        if p.name != "data" and (p / "data").is_dir():
            p = p / "data"
        if p.is_dir():
            return p
        raise FileNotFoundError(f"MARCAP_DIR={env} 경로 없음")
    for p in _MARCAP_CANDIDATES:
        if p.is_dir() and any(p.glob("marcap-*.parquet")):
            return p
    raise FileNotFoundError(
        "marcap 데이터를 찾을 수 없음. 프로젝트 루트에서 "
        "`git clone --depth 1 https://github.com/FinanceData/marcap` 실행 "
        "또는 MARCAP_DIR 환경변수 지정 필요"
    )
