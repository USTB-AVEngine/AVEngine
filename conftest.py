"""让测试用本检出的 src，并且在导入到的 avengine 不在本检出里时整套失败。

同一台机器上常有多个 AVEngine 检出。只把本检出的 ``src`` 放到 ``sys.path`` 最前还不够：
如果别的东西抢先导入了另一份 avengine，测试会"绿"但测的是别处的代码。所以在收集
测试之前再断言一次 ``avengine.__file__`` 确实在这里。
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent
_SRC = _REPO / "src"

if _SRC.is_dir():
    _entry = str(_SRC)
    if sys.path and sys.path[0] == _entry:
        pass
    else:
        while _entry in sys.path:
            sys.path.remove(_entry)
        sys.path.insert(0, _entry)


def pytest_configure(config):
    """在收集任何测试之前确认 avengine 来自本检出。"""

    if not _SRC.is_dir():
        return
    try:
        import avengine
    except Exception:
        return
    resolved = Path(avengine.__file__).resolve()
    try:
        resolved.relative_to(_SRC.resolve())
    except ValueError:
        raise RuntimeError(
            f"avengine resolves to {resolved}, not to this checkout's "
            f"{_SRC}. The suite would be testing another checkout's library "
            f"while reporting on this one -- which is how three sessions got "
            f"three different tests/unit counts on 2026-09-04. Run with "
            f"PYTHONPATH={_SRC} , or install this checkout editable into the "
            f"environment you are using."
        ) from None
