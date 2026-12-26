import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def sample_json() -> Path:
    return FIXTURES / "sample_page.json"


@pytest.fixture
def local_paths():
    """로컬 경로 설정. 실제 데이터가 있는 환경에서만 통합 테스트를 돌리기 위해 쓴다."""
    from src.common import load_config

    return load_config("local")["paths"]
