"""Shared-input paths for the scene renderer (48g defaults, overridable)."""
import json, os
from pathlib import Path

_DEFAULT = Path(__file__).with_name("paths_48g.json")


def load_paths():
    data = json.loads(_DEFAULT.read_text())
    override = os.environ.get("SCENE_RENDER_PATHS")
    if override:
        data.update(json.loads(Path(override).read_text()))
    data.pop("_comment", None)
    return data


PATHS = load_paths()
ASSET_ROOT = Path(PATHS["asset_library_root"])
