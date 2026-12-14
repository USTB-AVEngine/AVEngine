"""One-command renderer: scene JSON -> 10 s video, FOA/W/binaural audio, per-source tracks,
per-frame truth and a preview mp4 with sound.

    python -m avengine.scene_render.render SCENE.json --out OUT_DIR [--gpu N] [--ue-work DIR]

Habitat (HM3D/MP3D) renders on CPU (Mesa llvmpipe, no GPU). Unreal (Kujiale) needs one GPU.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CPU_GL_ENV = dict(CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
                  __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json', EGL_PLATFORM='surfaceless')
THREAD_ENV = dict(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', LP_NUM_THREADS='2', PYTHONUNBUFFERED='1')


def _gpu_rows():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    rows = []
    for line in out.strip().splitlines():
        index, uuid, total, used, util = [x.strip() for x in line.split(',')]
        rows.append(dict(index=int(index), uuid=uuid, free_mib=int(total) - int(used), util=int(util)))
    return rows


def _check_gpu(gpu, min_free_gb, max_util=30, samples=10):
    rows = []
    for i in range(samples):  # utilisation of a shared card jumps around; look at ~5 s
        rows.append(next((r for r in _gpu_rows() if r['index'] == gpu), None))
        if rows[-1] is None:
            raise SystemExit(f'GPU {gpu} not found')
        if i + 1 < samples:
            time.sleep(0.5)
    row = dict(rows[-1], free_mib=min(r['free_mib'] for r in rows), util=round(sum(r['util'] for r in rows) / len(rows)))
    if row['free_mib'] < min_free_gb * 1024:
        raise SystemExit(f"GPU {gpu} has only {row['free_mib']} MiB free (< {min_free_gb} GB). Pick another card (nvidia-smi).")
    if row['util'] > max_util:
        raise SystemExit(f"GPU {gpu} averaged {row['util']}% utilisation over 5 s, so someone is computing on it. Wait or pick another card.")
    return row


def _modules():
    return sorted(m for m in sys.modules if m.startswith('avengine'))


def prepare(scene_path, out):
    from .scene import load_scene, to_plan
    from .common import dump
    scene_path = Path(scene_path).resolve(); out = Path(out).resolve()
    if out.exists() and any(not x.name.startswith('.') for x in out.iterdir()):
        raise SystemExit(f'{out} is not empty; choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    scene = load_scene(scene_path); plan, points = to_plan(scene)
    shutil.copy2(scene_path, out / 'scene.json'); dump(out / 'plan.json', plan)
    return scene, plan, points


def render_native(scene, plan, out, gpu=None, gpu_uuid=None, ue_work=None):
    """Step 1: the renderer writes native/frames/NNNN.png and native/rows/NNNN.json."""
    from .common import dump
    out = Path(out).resolve(); native = out / 'native'
    if scene['renderer'] == 'habitat':
        from .habitat_render import render as habitat_render, add_actor
        from .standing import StandingActor

        def factory(world, spec):
            if spec.get('posture_fix'):
                a = StandingActor(world, spec); a.obj.set_light_setup(world.source_light_key); world.actors.append(a); return a
            return add_actor(world, spec)
        habitat_render(plan, native, path=out / 'plan.json', actor_factory=factory)
    else:
        from .ue_render import render as ue_render
        ue_render(plan, native, gpu, gpu_uuid, ue_work, path=out / 'plan.json')
    dump(native / 'MODULES_LOADED.json', _modules())


def package_outputs(scene, plan, points, out, started):
    """Step 2 (outside the GL sandbox): video, audio, per-source tracks, truth, preview."""
    from .common import dump, utc, sha, N
    from . import package
    from .audio import make_direct_audio
    out = Path(out).resolve(); native = out / 'native'
    rows = [json.loads((native / 'rows' / f'{i:04d}.json').read_text()) for i in range(N)]
    rows = package.complete_root_bones(rows)
    package.video_from_frames(native, out / 'video.mp4')
    rows = package.offscreen_points(plan, rows, points)
    receipt = make_direct_audio(out / 'audio', dict(plan), rows)
    for name in ('audio_foa.wav', 'audio_mono.wav', 'binaural.wav'):
        shutil.copy2(out / 'audio' / name, out / name)
    shutil.move(str(out / 'audio' / 'sources'), str(out / 'sources'))
    slim = []
    for row in rows:
        r = json.loads(json.dumps(row))
        for a in r['actors']:
            a.pop('native_local_pose_snapshot', None); a.pop('joint_positions', None)
        slim.append(r)
    dump(out / 'rows.json', slim)
    truth_plan = dict(plan); truth_plan['props'] = list(plan.get('props', [])) + points
    truth = package.build_truth(truth_plan, slim, receipt, out)
    for sound, event in zip(truth['sounds'], plan['events']):
        sound['sound_id'] = event['sound_id']; sound['file'] = event['path']; sound['gain'] = event['gain']
    dump(out / 'TRUTH.json', truth)
    package.display(out / 'video.mp4', out / 'binaural.wav', out)
    loaded = sorted(set(_modules()) | set(json.loads((native / 'MODULES_LOADED.json').read_text())))
    done = dict(utc=utc(), scene=str(out / 'scene.json'), renderer=scene['renderer'], seconds=round(time.monotonic() - started, 1),
                files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.suffix in ('.mp4', '.wav')},
                avengine_modules_loaded=loaded)
    dump(out / 'RENDER_DONE.json', done)
    return done


def _sandboxed_native(args, out, gpu_row=None, ue_work=None):
    """Run step 1 in a bubblewrap sandbox: the whole file system read-only except OUT (and the
    Unreal work directory), /tmp mapped to OUT/.tmp.
    Habitat: no GPU device nodes at all, so EGL falls back to Mesa llvmpipe.
    Unreal: only the assigned card's device node, so Vulkan/NVML see exactly that one GPU."""
    env = dict(os.environ, SCENE_RENDER_CHILD='1')
    for k, v in THREAD_ENV.items():
        env.setdefault(k, v)
    env.pop('DISPLAY', None)
    tmp = out / '.tmp'; tmp.mkdir(exist_ok=True)
    cmd = ['/usr/bin/bwrap', '--die-with-parent', '--unshare-user', '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc',
           '--bind', str(out), str(out), '--bind', str(tmp), '/tmp', '--chdir', str(out)]
    child = [sys.executable, '-B', '-m', 'avengine.scene_render.render', str(out / 'scene.json'), '--out', str(out), '--stage', 'native']
    if gpu_row is None:
        env.update(CPU_GL_ENV)
    else:
        for dev in ('nvidiactl', f"nvidia{gpu_row['index']}", 'nvidia-uvm', 'nvidia-uvm-tools'):
            if Path('/dev', dev).exists():
                cmd += ['--dev-bind', '/dev/' + dev, '/dev/' + dev]
        cmd += ['--bind', str(ue_work), str(ue_work)]
        env['CUDA_VISIBLE_DEVICES'] = gpu_row['uuid']
        child += ['--gpu', str(gpu_row['index']), '--gpu-uuid', gpu_row['uuid'], '--ue-work', str(ue_work)]
    code = subprocess.call(cmd + child, env=env)
    if code:
        raise SystemExit(code)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene'); ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', type=int, help='GPU index for Unreal scenes (Habitat always uses the CPU)')
    ap.add_argument('--ue-work', help='persistent private UE project/cache directory (default OUT/ue_work)')
    ap.add_argument('--min-free-gb', type=float, default=20)
    ap.add_argument('--stage', choices=('all', 'native'), default='all', help=argparse.SUPPRESS)
    ap.add_argument('--gpu-uuid', help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    if args.stage == 'native':  # inside the sandbox / prepared child
        from .scene import load_scene, to_plan
        scene = load_scene(out / 'scene.json'); plan, _ = to_plan(scene)
        render_native(scene, plan, out, gpu=args.gpu, gpu_uuid=args.gpu_uuid, ue_work=args.ue_work)
        return
    started = time.monotonic()
    scene = json.loads(Path(args.scene).read_text())
    gpu_row = ue_work = None
    if scene.get('renderer') == 'unreal':
        if args.gpu is None:
            raise SystemExit('Unreal scenes need --gpu N (a card with >= 20 GB free and no heavy job from others)')
        gpu_row = _check_gpu(args.gpu, args.min_free_gb)
    scene, plan, points = prepare(args.scene, out)
    if gpu_row is not None:
        ue_work = Path(args.ue_work).resolve() if args.ue_work else out / 'ue_work'
        ue_work.mkdir(parents=True, exist_ok=True)
    _sandboxed_native(args, out, gpu_row, ue_work)
    done = package_outputs(scene, plan, points, out, started)
    done = {k: v for k, v in done.items() if k != 'avengine_modules_loaded'}
    print(json.dumps(done, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
