"""List the assets a scene JSON can use on 48g.

    python tools/list_assets.py humans|objects|animals|unreal-objects|sounds|speech [--json]

Roots come from src/avengine/scene_render/paths_48g.json (override with SCENE_RENDER_PATHS).
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from avengine.scene_render.config import PATHS  # noqa: E402

P = Path(PATHS['asset_library_root'])
SOUND_LIBRARY = Path(PATHS.get('sound_library_root', '/data/avengine_external/assets/sound_library_v1'))
OBJECT_LIBRARY = Path(PATHS.get('habitat_object_library', '/data/jzy/tmp/claude_hardbank_20260923/v7_object_variants_20261012/assets'))
ANIMAL_ROOT = Path(PATHS.get('animal_asset_root', '/data/jzy/tmp/claude_hardbank_20260923/v7_human_roster_20261004'))
COLOUR_ROOTS = [Path(p) for p in PATHS.get('human_colour_roots', [])]


def humans():
    rows = []
    for body in sorted(p.name for p in (P / 'skeletal_native').iterdir() if p.is_dir()):
        colours = sorted(p.name for p in (P / 'skeletal_native' / body / 'colors').iterdir()) if (P / 'skeletal_native' / body / 'colors').is_dir() else []
        rows.append(dict(body=body, renderer='habitat', asset_root=str(P / 'skeletal_native' / body), colours=colours))
    for root in COLOUR_ROOTS:
        for body in sorted(p for p in root.iterdir() if p.is_dir()):
            for colour in sorted(p for p in body.iterdir() if p.is_dir()):
                rows.append(dict(body=body.name, renderer='habitat', clothing_color=colour.name, asset_root=str(colour)))
    ref = Path(PATHS['ue_pose_references'])
    for body in sorted(p.name for p in ref.iterdir() if p.is_dir()):
        rows.append(dict(body=body, renderer='unreal'))
    return rows


def objects():
    rows = []
    for d in sorted(p for p in OBJECT_LIBRARY.iterdir() if p.is_dir()):
        glbs = sorted(d.glob('source_materials_v1/*/visual.materials_v1.glb'))
        if glbs:
            rows.append(dict(asset_id=d.name, glb=str(glbs[-1])))
    return rows


def animals():
    rows = []
    for major in json.loads((P / 'evidence/animal_roster_final.json').read_text()):
        for v in major.get('minor_variants', []):
            glb = v.get('habitat_glb')
            rows.append(dict(object_type=major['major_id'], asset_id=v['asset_id'], glb=str(ANIMAL_ROOT / glb) if glb else None,
                             walk_allowed=v.get('walk_allowed'), unreal=bool(v.get('ue_assets'))))
    return rows


def unreal_objects():
    data = json.loads((P / 'evidence/kujiale_ue_asset_admission.json').read_text())
    return [dict(asset_id=a['asset_id'], object_type=a.get('object_type'), category=a.get('category'), color=a.get('label_color'),
                 emitter_local_m=a.get('emitter_local_m')) for a in data['assets'] if a.get('ue_asset_paths')]


def sounds():
    rows = []
    for cls in sorted(p for p in SOUND_LIBRARY.iterdir() if p.is_dir()):
        for clip in sorted(cls.glob('*/clip.wav')):
            rows.append(dict(sound_class=cls.name, asset_id=clip.parent.name, file=str(clip)))
    return rows


def speech():
    from avengine.scene_render.audio import speech_records
    return [dict(asset_id=r['sound_asset_id'], file=r['path'], transcript=r.get('transcript'), gender=r.get('voice_gender', r.get('gender')))
            for r in speech_records() if r.get('sound_class') == 'speech_playback']


KINDS = {'humans': humans, 'objects': objects, 'animals': animals, 'unreal-objects': unreal_objects, 'sounds': sounds, 'speech': speech}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('kind', choices=sorted(KINDS)); ap.add_argument('--json', action='store_true')
    a = ap.parse_args(); rows = KINDS[a.kind]()
    if a.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
    else:
        for r in rows:
            print('  '.join(f'{k}={v}' for k, v in r.items() if v not in (None, [], '')))
        print(f'# {len(rows)} {a.kind}', file=sys.stderr)


if __name__ == '__main__':
    main()
