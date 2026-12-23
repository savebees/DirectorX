from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

SUBTITLE_FONT_FALLBACKS: tuple[str, ...] = (
    "Hiragino Sans GB",
    "PingFang SC",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "Microsoft YaHei",
    "SimHei",
)

# File-name hints for hosts without fontconfig's ``fc-list`` (for example a
# stock macOS install). These are only used to confirm that the preferred
# family is present; the renderer still asks libass to resolve the family.
_MACOS_FONT_FILES = {
    "hiragino sans gb": "Hiragino Sans GB.ttc",
    "pingfang sc": "PingFang.ttc",
    "heiti sc": "STHeiti Medium.ttc",
}
_LINUX_FONT_FILES = {
    "noto sans cjk sc": (
        "opentype/noto/NotoSansCJK-Regular.ttc",
        "truetype/noto/NotoSansCJK-Regular.ttc",
        "opentype/noto/NotoSansCJKsc-Regular.otf",
    ),
    "source han sans sc": ("opentype/source-han-sans/SourceHanSansSC-Regular.otf",),
    "wenquanyi zen hei": (
        "truetype/wqy/wqy-zenhei.ttc",
        "truetype/wqy-zenhei/wqy-zenhei.ttc",
    ),
}


def _fc_list_families() -> set[str] | None:
    executable = shutil.which("fc-list")
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "--format", "%{family}\n"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    families: set[str] = set()
    for line in completed.stdout.splitlines():
        families.update(
            part.strip().casefold() for part in line.split(",") if part.strip()
        )
    return families


def _filesystem_families() -> set[str]:
    families: set[str] = set()
    macos_root = Path("/System/Library/Fonts")
    for family, filename in _MACOS_FONT_FILES.items():
        in_system = (macos_root / filename).is_file()
        in_supplemental = (macos_root / "Supplemental" / filename).is_file()
        if in_system or in_supplemental:
            families.add(family)
    for roots in (
        (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")),
        (Path.home() / ".local" / "share" / "fonts",),
    ):
        for root in roots:
            for family, suffixes in _LINUX_FONT_FILES.items():
                if any((root / suffix).is_file() for suffix in suffixes):
                    families.add(family)
    windows_root = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for family, filename in (
        ("microsoft yahei", "msyh.ttc"),
        ("simhei", "simhei.ttf"),
    ):
        if (windows_root / filename).is_file():
            families.add(family)
    return families


def available_font_families() -> set[str] | None:
    """Return installed font families, or ``None`` when probing is unsupported."""

    from_fc_list = _fc_list_families()
    if from_fc_list is not None:
        return from_fc_list
    discovered = _filesystem_families()
    return discovered or None


def choose_subtitle_font(
    preferred: str | None,
    fallbacks: Iterable[str] = (),
) -> str | None:
    """Pick a configured or fallback font that exists on this host.

    ``None`` means the caller asked for an explicit font but none of the
    candidates are installed. When font availability cannot be probed at all,
    the first candidate is returned and left for fontconfig to resolve.
    """

    candidates: list[str] = []
    for value in (preferred, *fallbacks):
        if value is None:
            continue
        family = value.strip()
        if family and family not in candidates:
            candidates.append(family)
    if not candidates:
        candidates = list(SUBTITLE_FONT_FALLBACKS)
    installed = available_font_families()
    if installed is None:
        return candidates[0]
    for candidate in candidates:
        if candidate.casefold() in installed:
            return candidate
    return None
