"""Convert a November showcase scene (visual plan + sound programme) into a scene JSON.

    python tools/import_showcase_scene.py PLAN.json SOUND_PROGRAM.json OUT_SCENE.json [--name NAME]

Used to create examples/scenes/*.json. It checks that the scene converts back to exactly
the same actor/object specs and sound events that the showcase renderer received.
"""
import argparse, copy, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from avengine.scene_render.scene import to_plan, FORMAT  # noqa: E402

HUMAN = {'position': 'position_m', 'face_target': 'face_target_m', 'yaw_deg': 'yaw_deg', 'seat_center': 'seat_center_m',
         'end_position': 'end_position_m', 'phase_offset_s': 'phase_offset_s', 'action': 'action', 'body': 'body',
         'color': 'clothing_color', 'skeletal_asset_root': 'asset_root'}
HAB_OBJ = {'asset_id': 'asset_id', 'path': 'glb', 'position': 'position_m', 'anchor': 'anchor', 'yaw_deg': 'yaw_deg', 'scale': 'scale',
           'semantic_id': 'semantic_id', 'object_type': 'object_type', 'color': 'color', 'emitter_local': 'emitter_offset_m'}
UE_OBJ = {'asset_id': 'asset_id', 'root_m': 'position_m', 'scale': 'scale', 'yaw_deg': 'yaw_deg', 'object_type': 'object_type', 'color': 'color'}
ANIMALS = {'dog', 'cat', 'bird', 'parrot', 'canary'}
UE_OPTION_KEYS = ('daytime_window_boards', 'screen', 'render_profile', 'fixed_ev100', 'capture_indices', 'stabilize_sbe', 'width', 'height')


def entity(spec, table, kind):
    e = {'id': spec['id'], 'kind': kind}
    options = {}
    for k, v in spec.items():
        if k == 'id':
            continue
        if k in table:
            e[table[k]] = copy.deepcopy(v)
        else:
            options[k] = copy.deepcopy(v)
    if options:
        e['options'] = options
    return e


def convert(plan, program, name):
    family = plan.get('family') or ('kujiale' if plan.get('recipe') else 'hm3d')
    renderer = 'unreal' if family == 'kujiale' else 'habitat'
    cam = plan['camera']
    scene = {'format': FORMAT, 'name': name, 'renderer': renderer, 'duration_s': 10.0, 'fps': 15,
             'provenance': {'showcase_plan': program.get('_plan_path'), 'showcase_sound_programme': program.get('_program_path')},
             'camera': {'eye_m': cam['eye'], 'forward': cam['forward'], 'hfov_deg': float(cam['hfov'])}}
    if renderer == 'habitat':
        scene['house'] = {'dataset': family, 'stage_glb': cam['stage'], 'navmesh': cam['nav']}
    else:
        scene['house'] = {'dataset': 'kujiale', 'house_id': plan['house'], 'recipe': plan['recipe'],
                          'unreal_options': {k: copy.deepcopy(plan[k]) for k in UE_OPTION_KEYS if k in plan}}
    ents = [entity(a, HUMAN, 'human') for a in plan['actors']]
    if renderer == 'habitat':
        ents += [entity(p, HAB_OBJ, 'animal' if p.get('object_type') in ANIMALS else 'object') for p in plan.get('props', [])]
    else:
        ents += [entity(p, UE_OBJ, 'animal' if p.get('object_type') in ANIMALS else 'object') for p in plan.get('native_props', [])]
    for o in program.get('offscreen_emitters', []):
        ents.append({'id': o['id'], 'kind': 'point', 'position_m': o['position'], 'note': o.get('description_en', 'offscreen sound position')})
    scene['entities'] = ents
    scene['visibility_targets'] = list(plan.get('candidate_ids', []))
    sounds = []
    for i, ev in enumerate(program['events']):
        s = {'id': f"{ev['endpoint']}_{i}", 'source_entity': ev['endpoint'], 'file': ev['path'], 'start_s': ev['start'],
             'duration_s': ev['duration'], 'gain': ev.get('gain', .32), 'class': ev['class']}
        if ev.get('asset_id'):
            s['asset_id'] = ev['asset_id']
        if ev.get('offset_s'):
            s['offset_s'] = ev['offset_s']
        if ev.get('transcript'):
            s['transcript'] = ev['transcript']
        sounds.append(s)
    scene['sounds'] = sounds
    return scene


def check(scene, plan, program):
    back, points = to_plan(scene)
    strip = lambda d: {k: v for k, v in d.items() if k != 'kind'}
    assert [strip(a) for a in back['actors']] == plan['actors'], 'actor specs differ'
    if scene['renderer'] == 'habitat':
        assert [strip(p) for p in back['props']] == plan.get('props', []), 'object specs differ'
        for k in ('stage', 'nav', 'eye', 'forward'):
            assert back['camera'][k] == plan['camera'][k]
        assert back['camera']['hfov'] == float(plan['camera']['hfov'])
    else:
        assert [strip(p) for p in back['native_props']] == plan.get('native_props', []), 'object specs differ'
        for k in ('daytime_window_boards', 'screen', 'render_profile', 'fixed_ev100', 'capture_indices'):
            assert back.get(k) == plan.get(k), k
    assert back['candidate_ids'] == plan.get('candidate_ids', [])
    for ev, mine in zip(program['events'], back['events']):
        for k in ('endpoint', 'path', 'start', 'duration', 'class'):
            assert ev[k] == mine[k], (k, ev[k], mine[k])
        assert ev.get('gain', .32) == mine['gain']
        assert ev.get('offset_s', 0) == mine.get('offset_s', 0)
    offs = {o['id']: o['position'] for o in program.get('offscreen_emitters', [])}
    assert {p['id']: p['position'] for p in points} == offs
    return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('plan'); ap.add_argument('program'); ap.add_argument('out'); ap.add_argument('--name')
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text()); program = json.loads(Path(a.program).read_text())
    program['_plan_path'] = a.plan; program['_program_path'] = a.program
    scene = convert(plan, program, a.name or program.get('id') or plan['id'])
    check(scene, plan, program)
    Path(a.out).write_text(json.dumps(scene, indent=2, ensure_ascii=False) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
