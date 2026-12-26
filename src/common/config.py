"""설정 로드: 공통 설정(base.yaml) + 환경별 경로(paths_*.yaml) 병합.

로컬(일부 데이터)와 학습 서버(전체 데이터)에서 코드는 같고 경로만 다르게 하기 위해
경로를 별도 파일로 분리했다. 환경은 인자 또는 환경변수 OCR_ENV 로 고른다.

    cfg = load_config()                 # OCR_ENV 없으면 local
    cfg = load_config(env="server")
"""
import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(env: Optional[str] = None, config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    env = env or os.environ.get("OCR_ENV", "local")
    base = load_yaml(config_dir / "base.yaml")
    paths_file = config_dir / f"paths_{env}.yaml"
    if not paths_file.exists():
        raise FileNotFoundError(f"환경 설정 파일 없음: {paths_file}")
    cfg = _deep_merge(base, load_yaml(paths_file))
    cfg["env"] = env
    return cfg
