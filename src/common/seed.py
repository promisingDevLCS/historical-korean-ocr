"""재현성: 난수 시드 고정과 장치 선택."""
import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """python / numpy / torch 시드를 고정한다.

    deterministic=True 이면 cuDNN 의 비결정적 알고리즘을 끈다.
    속도가 다소 느려지지만, 같은 시드에서 같은 결과를 얻는 것이 논문 재현성에 우선한다.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def resolve_device(requested: str = "auto") -> str:
    """'auto' 이면 cuda → mps → cpu 순서로 사용 가능한 장치를 고른다."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
