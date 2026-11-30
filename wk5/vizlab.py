"""
이 모듈은 14개 실습 노트북 전체에서 재사용됩니다.
핵심 기능
  1) setup()      : 한글 폰트 + rcParams + 시드 고정을 한 줄로
  2) save_fig()   : 그림을 저장하면서 provenance(생산 이력) 메타데이터를 함께 기록
  3) stamp()      : 그림 자체에 재현 정보를 각인
  4) new_rng()    : 재현 가능한 난수 생성기
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "setup",
    "set_korean_font",
    "set_seed",
    "new_rng",
    "save_fig",
    "stamp",
    "FIG_DIR",
    "SEED",
]

# ----------------------------------------------------------------------------
# 전역 상태
# ----------------------------------------------------------------------------
SEED: int = 42
FIG_DIR: Path = Path("../figures")

# 운영체제별 한글 폰트 후보 (앞에서부터 시도)
_KOREAN_FONT_CANDIDATES = [
    "Malgun Gothic",       # Windows
    "AppleGothic",         # macOS
    "Apple SD Gothic Neo",  # macOS
    "NanumGothic",         # Linux (fonts-nanum)
    "NanumBarunGothic",
    "Noto Sans CJK KR",    # Linux (fonts-noto-cjk)
    "Noto Sans KR",
    "Source Han Sans KR",
    "UnDotum",
]


# ----------------------------------------------------------------------------
# 1) 폰트
# ----------------------------------------------------------------------------
def _has_hangul(font_path: str) -> bool:
    """폰트 파일이 한글 글리프('가')를 실제로 갖고 있는지 확인한다."""
    try:
        from matplotlib.ft2font import FT2Font

        return FT2Font(font_path).get_char_index(ord("가")) != 0
    except Exception:
        return False


def available_korean_fonts() -> list[str]:
    """시스템에 실제로 설치되어 있고 한글을 그릴 수 있는 폰트 목록."""
    from matplotlib import font_manager

    by_name: dict[str, str] = {}
    for f in font_manager.fontManager.ttflist:
        by_name.setdefault(f.name, f.fname)

    # 1순위: 우리가 아는 한글 폰트 이름
    found = [n for n in _KOREAN_FONT_CANDIDATES if n in by_name]

    # 2순위: 이름은 몰라도 한글 글리프를 가진 폰트를 직접 찾는다.
    #        (Ubuntu/Colab에는 'Noto Sans CJK JP'만 등록되는 경우가 흔한데,
    #         Noto Sans CJK는 pan-CJK 폰트라 한글도 들어 있다.)
    if not found:
        found = sorted(n for n, p in by_name.items() if _has_hangul(p))
    return found


def set_korean_font(font_name: str | None = None, verbose: bool = True) -> str | None:
    """
    matplotlib에 한글 폰트를 설정한다.

    matplotlib 기본 폰트(DejaVu Sans)에는 한글 글리프가 없어 '두부(□□□)'가 뜬다.
    또 마이너스 기호를 유니코드 U+2212로 그리는데, 한글 폰트 상당수가
    이 글자를 갖고 있지 않아 축 눈금의 음수가 깨진다 → unicode_minus=False로 해결.

    Returns
    -------
    설정에 성공한 폰트 이름. 실패하면 None.
    """
    if font_name is not None:
        candidates = [font_name]
    else:
        candidates = available_korean_fonts()

    chosen = candidates[0] if candidates else None

    if chosen is not None:
        plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False  # 음수 기호 깨짐 방지

    if verbose:
        if chosen:
            print(f"[vizlab] 한글 폰트: {chosen}")
        else:
            print(
                "[vizlab] ⚠ 한글 폰트를 찾지 못했습니다. 그래프의 한글이 □로 보일 수 있습니다.\n"
                "         Windows: 보통 'Malgun Gothic'이 이미 설치되어 있습니다.\n"
                "         macOS  : 'AppleGothic'이 기본 제공됩니다.\n"
                "         Linux  : sudo apt install -y fonts-nanum  (설치 후 커널 재시작)\n"
                "         Colab  : !apt -qq install -y fonts-nanum && 커널 재시작"
            )
    return chosen


# ----------------------------------------------------------------------------
# 2) 시드
# ----------------------------------------------------------------------------
def set_seed(seed: int = 42) -> int:
    """python / numpy 전역 시드를 고정한다."""
    global SEED
    SEED = int(seed)
    random.seed(SEED)
    np.random.seed(SEED)
    return SEED


def new_rng(seed: int | None = None) -> np.random.Generator:
    """
    재현 가능한 numpy Generator를 반환한다.

    전역 np.random.seed()보다 Generator를 명시적으로 넘기는 편이
    "이 그림이 어떤 난수로 만들어졌는가"를 추적하기 쉽다.
    """
    return np.random.default_rng(SEED if seed is None else seed)


# ----------------------------------------------------------------------------
# 3) 기본 스타일
# ----------------------------------------------------------------------------
def _apply_rcparams(dpi: int = 110) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": dpi,
            "savefig.dpi": 200,
            "figure.figsize": (7.0, 4.2),
            "figure.constrained_layout.use": True,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "lines.linewidth": 1.8,
            "scatter.edgecolors": "none",
            "savefig.bbox": "tight",
        }
    )


def setup(seed: int = 42, font: str | None = None, dpi: int = 110,
          fig_dir: str | os.PathLike = "../figures", verbose: bool = True) -> None:
    """
    노트북 첫 셀에서 한 번 호출하는 초기화 함수.

    >>> import vizlab
    >>> vizlab.setup()
    """
    global FIG_DIR
    FIG_DIR = Path(fig_dir)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    set_korean_font(font, verbose=verbose)
    _apply_rcparams(dpi)

    if verbose:
        print(f"[vizlab] seed={SEED} · matplotlib {matplotlib.__version__} · numpy {np.__version__}")
        print(f"[vizlab] 그림 저장 위치: {FIG_DIR.resolve()}")


# ----------------------------------------------------------------------------
# 4) provenance
# ----------------------------------------------------------------------------
def _git_hash() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def data_hash(*arrays) -> str:
    """전달된 배열/데이터프레임의 내용 해시. '같은 데이터인가'를 확인하는 지문."""
    h = hashlib.sha256()
    for a in arrays:
        arr = np.asarray(getattr(a, "values", a))
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr).tobytes()[:1_000_000])
    return h.hexdigest()[:12]


def save_fig(fig, name: str, formats=("png",), note: str = "",
             claim: str = "", data=None, verbose: bool = True) -> Path:
    """
    그림을 저장하면서 같은 이름의 .json 사이드카에 provenance를 기록한다.

    Parameters
    ----------
    name    : 확장자 없는 파일명 (예: "nb01_first_plot")
    formats : ("png",) 또는 ("png", "pdf") — 논문 제출용은 pdf(벡터) 포함
    claim   : 이 그림이 주장하는 것 한 문장  ← 코스의 핵심 습관
    note    : 자유 메모
    data    : 해시를 남길 데이터(선택)

    Returns
    -------
    저장된 첫 번째 파일 경로
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = FIG_DIR / f"{name}.{ext}"
        fig.savefig(p)
        paths.append(p)

    meta = {
        "name": name,
        "claim": claim,
        "note": note,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "git": _git_hash(),
        "data_hash": data_hash(data) if data is not None else None,
        "files": [str(p.name) for p in paths],
    }
    with open(FIG_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[vizlab] 저장 완료 → {paths[0]}  (+ {name}.json)")
        if not claim:
            print("[vizlab] claim= 인자에 '이 그림이 주장하는 것'을 한 문장으로 남겨보세요.")
    return paths[0]


def stamp(fig, text: str | None = None, loc=(0.99, 0.005), size: float = 6.5) -> None:
    """그림 우측 하단에 재현 정보를 각인한다 (발표·슬라이드용)."""
    if text is None:
        text = f"seed={SEED} · {datetime.now():%Y-%m-%d}"
    fig.text(loc[0], loc[1], text, ha="right", va="bottom",
             fontsize=size, color="0.45")
