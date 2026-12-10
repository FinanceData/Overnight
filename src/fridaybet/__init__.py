"""금요일 종가 베팅 전략 백테스트 패키지 (marcap 기반)."""

__version__ = "0.1.0"


def main() -> None:
    from .cli import main as _main

    _main()
