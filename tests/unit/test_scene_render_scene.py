"""Fast checks of the scene JSON layer and of the conventions the README documents."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from avengine.scene_render.scene import SceneError, to_plan, validate

EXAMPLES = sorted((Path(__file__).resolve().parents[2] / "examples" / "scenes").glob("*.json"))


def _minimal():
    return {
        "format": "avengine_scene_v1", "name": "t", "renderer": "habitat",
        "camera": {"eye_m": [0, 1.6, 0], "forward": [0, 0, -1]},
        "house": {"dataset": "hm3d", "stage_glb": "/x.glb", "navmesh": "/x.navmesh"},
        "entities": [{"id": "p", "kind": "human", "body": "b", "position_m": [0, 0, -2]}],
        "sounds": [{"id": "s", "source_entity": "p", "file": "/a.wav", "start_s": 1, "duration_s": 2}],
    }


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_examples_convert(path):
    scene = json.loads(path.read_text())
    plan, points = to_plan(scene)
    assert len(plan["events"]) == len(scene["sounds"]) >= 2
    assert any(e["kind"] == "human" for e in scene["entities"])
    assert {p["id"] for p in points} <= {e["id"] for e in scene["entities"]} | {s["id"] for s in scene["sounds"]}
    assert plan["camera"]["hfov"] == 85.0


def test_position_only_sound_becomes_point_entity():
    scene = _minimal()
    scene["sounds"].append({"id": "bell", "position_m": [3, 1, 2], "file": "/b.wav", "start_s": 5, "duration_s": 1})
    plan, points = to_plan(scene)
    assert points == [{"id": "bell", "position": [3, 1, 2], "kind": "point"}]
    assert plan["events"][1]["endpoint"] == "bell"
    assert plan["events"][1]["gain"] == 0.32


@pytest.mark.parametrize("change, message", [
    (lambda s: s.update(duration_s=12), "duration_s"),
    (lambda s: s.update(fps=30), "fps"),
    (lambda s: s.update(renderer="blender"), "renderer"),
    (lambda s: s["sounds"][0].update(start_s=9.5), "start_s"),
    (lambda s: s["sounds"][0].update(position_m=[0, 0, 0]), "exactly one"),
    (lambda s: s["sounds"][0].update(source_entity="nobody"), "unknown source_entity"),
    (lambda s: s["entities"].append(copy.deepcopy(s["entities"][0])), "unique id"),
    (lambda s: s["entities"][0].pop("body"), "needs body"),
    (lambda s: s["entities"][0].update(action="stand"), "idle, sit or walk"),
    (lambda s: s["entities"][0].update(action="walk"), "end_position_m"),
])
def test_validation_rejects(change, message):
    scene = _minimal(); change(scene)
    with pytest.raises(SceneError, match=message):
        validate(scene)


def test_semantic_ids_are_assigned_without_clashes():
    scene = _minimal()
    scene["entities"] += [
        {"id": "a", "kind": "object", "glb": "/a.glb", "position_m": [1, 0, -2], "semantic_id": 600},
        {"id": "b", "kind": "object", "glb": "/b.glb", "position_m": [2, 0, -2]},
    ]
    plan, _ = to_plan(scene)
    assert [p["semantic_id"] for p in plan["props"]] == [600, 601]


def test_azimuth_is_left_positive_and_zero_ahead():
    from avengine.timeline.continuous_scene import published_bearing
    eye = np.array([0.0, 1.6, 0.0]); forward = [0.0, -0.3, -1.0]  # looking along -Z, pitched down
    assert published_bearing(np.array([0.0, 1.0, -3.0]), eye, forward) == pytest.approx(0.0, abs=1e-9)
    assert published_bearing(np.array([-2.0, 1.6, 0.0]), eye, forward) == pytest.approx(90.0)   # left
    assert published_bearing(np.array([2.0, 1.6, 0.0]), eye, forward) == pytest.approx(-90.0)   # right
    assert published_bearing(np.array([0.0, 1.6, 2.0]), eye, forward) == pytest.approx(-180.0)  # behind


def test_position_only_points_get_analytic_visibility():
    from avengine.scene_render.package import offscreen_points
    plan = {"camera": {"eye": [0, 1.6, 0], "forward": [0, 0, -1], "hfov": 85.0}}
    rows = [{"emitters": {}, "visibility": {}} for _ in range(3)]
    out = offscreen_points(plan, rows, [{"id": "front", "position": [0, 1.6, -3]}, {"id": "back", "position": [0, 1.6, 3]}])
    assert rows[0]["emitters"] == {}  # input not modified
    assert out[2]["visibility"]["front"]["state"] == "no_visible_mesh_in_view"
    assert out[2]["visibility"]["back"]["state"] == "out_of_view"
    assert out[1]["emitters"]["back"] == [0, 1.6, 3]


def test_per_source_tracks_sum_to_the_mix(tmp_path):
    sf = pytest.importorskip("soundfile")
    from avengine.scene_render.audio import write_stems
    rng = np.random.default_rng(0)
    stems = [(i, {"sound_id": f"s{i}"}, rng.standard_normal(160), rng.standard_normal((160, 4))) for i in range(3)]
    write_stems(tmp_path, stems, 0.5)
    total = sum(sf.read(tmp_path / "sources" / f"s{i}_foa.wav")[0] for i in range(3))
    assert np.allclose(total, 0.5 * sum(s[3] for s in stems), atol=1e-6)
    assert sf.read(tmp_path / "sources" / "s0_dry.wav")[0].ndim == 1
