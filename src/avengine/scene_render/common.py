"""Shared constants and small helpers (moved from the showcase demo helpers)."""
import datetime, hashlib, json, subprocess
from pathlib import Path
import numpy as np
from .config import PATHS, ASSET_ROOT

FPS = 15; FRAMES = 150; N = FRAMES; SR = 16000; W = WIDTH = 1280; H = HEIGHT = 720; HFOV = 85.
P = ASSET_ROOT


def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, x):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.writing'); tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2)); tmp.replace(path)


def sh(cmd): return subprocess.run([str(x) for x in cmd], check=True, capture_output=True, stdin=subprocess.DEVNULL)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def normalized(v): v = np.asarray(v, float); return v / np.linalg.norm(v)


def normalized_rows(a): return a / np.linalg.norm(a, axis=1)[:, None]


def camera_basis(forward):
    f = normalized(forward); right = normalized(np.cross(f, [0., 1., 0.])); return f, right, np.cross(right, f)


def bbox(vertices, view, projection):
    clip = np.c_[vertices, np.ones(len(vertices))] @ np.asarray(view).T @ np.asarray(projection).T; good = clip[:, 3] > .05
    if not good.any(): return None
    xy = clip[good, :2] / clip[good, 3, None]; px = np.c_[(xy[:, 0] + 1) * W / 2, (1 - xy[:, 1]) * H / 2]; lo = np.floor(px.min(0)); hi = np.ceil(px.max(0))
    if hi[0] < 0 or lo[0] > W or hi[1] < 0 or lo[1] > H: return None
    return [int(max(0, lo[0])), int(max(0, lo[1])), int(min(W - 1, hi[0])), int(min(H - 1, hi[1]))]


def frame_paths(out, index): return out / 'frames' / f'{index:04d}.png', out / 'rows' / f'{index:04d}.json'


def save_frame(out, index, image, row):
    from PIL import Image
    p, r = frame_paths(out, index); p.parent.mkdir(parents=True, exist_ok=True); r.parent.mkdir(parents=True, exist_ok=True)
    assert not p.exists() and not r.exists(), 'Incomplete old attempt is retained; use a new output directory'
    Image.fromarray(image).save(p); dump(r, row)


DEGHOST_COMMANDS = ['r.AntiAliasingMethod 1', 'r.DefaultFeature.MotionBlur 0', 'r.MotionBlurQuality 0',
    'r.MotionBlur.Max 0', 'r.Lumen.ScreenProbeGather.Temporal 0', 'r.Lumen.Reflections.Temporal 0',
    'r.Lumen.ScreenProbeGather.ScreenTraces 0', 'r.Lumen.Reflections.ScreenTraces 0',
    'r.Shadow.Denoiser.TemporalAccumulation 0', 'r.Reflections.Denoiser.TemporalAccumulation 0',
    'r.AmbientOcclusion.Denoiser.TemporalAccumulation 0']


def deghost(game, component, ev100=9.):
    system = game.get_unreal_object(uclass='UKismetSystemLibrary')
    for command in DEGHOST_COMMANDS: system.ExecuteConsoleCommand(Command=command)
    for key, value in [('bOverride_MotionBlurAmount', True), ('MotionBlurAmount', 0.),
        ('bOverride_AutoExposureMinBrightness', True), ('bOverride_AutoExposureMaxBrightness', True),
        ('AutoExposureMinBrightness', ev100), ('AutoExposureMaxBrightness', ev100)]:
        component.set_property_value(property_name='PostProcessSettings.' + key, property_value=value)


def habitat_runtime():
    from avengine.rooms.habitat_capture import prepare_installed_habitat_runtime
    return prepare_installed_habitat_runtime(runtime_prefix=PATHS['habitat_runtime_prefix'], magnum_python_site=PATHS['magnum_python_site'],
        mp3d_root=PATHS['mp3d_root'], rlr_sdk_root=PATHS['rlr_sdk_root'])
