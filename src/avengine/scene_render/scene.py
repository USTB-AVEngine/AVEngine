"""Scene description (JSON) -> internal render plan.

Units: metres, degrees, seconds. World frame = the house's own frame (Habitat/glTF: +Y up;
Kujiale scenes use the same metre frame as the stored house recipe, +Y up).
See README.md for every field.
"""
import copy
import json
from pathlib import Path

FORMAT = "avengine_scene_v1"
FIXED = dict(duration_s=10.0, fps=15, width=1280, height=720)

# Human keys that are renamed; every other key in "options" is passed to the actor unchanged.
_HUMAN_KEYS = {
    "position_m": "position", "face_target_m": "face_target", "yaw_deg": "yaw_deg",
    "seat_center_m": "seat_center", "end_position_m": "end_position", "phase_offset_s": "phase_offset_s",
    "action": "action", "body": "body", "clothing_color": "color", "asset_root": "skeletal_asset_root",
}
_HABITAT_OBJECT_KEYS = {
    "asset_id": "asset_id", "glb": "path", "position_m": "position", "anchor": "anchor", "yaw_deg": "yaw_deg",
    "scale": "scale", "semantic_id": "semantic_id", "object_type": "object_type", "color": "color",
    "emitter_offset_m": "emitter_local",
}
_UNREAL_OBJECT_KEYS = {
    "asset_id": "asset_id", "position_m": "root_m", "scale": "scale", "yaw_deg": "yaw_deg",
    "object_type": "object_type", "color": "color",
}


class SceneError(ValueError):
    pass


def load_scene(path):
    scene = json.loads(Path(path).read_text())
    validate(scene)
    return scene


def validate(scene):
    if scene.get("format") != FORMAT:
        raise SceneError(f"format must be {FORMAT!r}")
    for key, value in FIXED.items():
        if key in scene and float(scene[key]) != float(value):
            raise SceneError(f"{key} must be {value} (other values are not supported by this renderer)")
    renderer = scene.get("renderer")
    if renderer not in ("habitat", "unreal"):
        raise SceneError("renderer must be 'habitat' or 'unreal'")
    cam = scene.get("camera") or {}
    if len(cam.get("eye_m", [])) != 3 or len(cam.get("forward", [])) != 3:
        raise SceneError("camera.eye_m and camera.forward need 3 numbers each")
    ids = [e.get("id") for e in scene.get("entities", [])]
    if len(ids) != len(set(ids)) or not all(ids):
        raise SceneError("every entity needs a unique id")
    for e in scene.get("entities", []):
        if e.get("kind") not in ("human", "object", "animal", "point"):
            raise SceneError(f"entity {e.get('id')}: kind must be human, object, animal or point")
        if e["kind"] == "human" and not e.get("body"):
            raise SceneError(f"entity {e['id']}: human needs body")
        if "position_m" not in e:
            raise SceneError(f"entity {e['id']}: position_m is required")
        if e["kind"] == "human" and e.get("action", "idle") not in ("idle", "sit", "walk"):
            raise SceneError(f"entity {e['id']}: action must be idle, sit or walk")
        if e["kind"] == "human" and e.get("action") == "walk" and "end_position_m" not in e:
            raise SceneError(f"entity {e['id']}: walk needs end_position_m")
    sound_ids = [s.get("id") for s in scene.get("sounds", [])]
    if len(sound_ids) != len(set(sound_ids)) or not all(sound_ids):
        raise SceneError("every sound needs a unique id")
    for s in scene.get("sounds", []):
        if bool(s.get("source_entity")) == bool(s.get("position_m")):
            raise SceneError(f"sound {s['id']}: give exactly one of source_entity or position_m")
        if s.get("source_entity") and s["source_entity"] not in ids:
            raise SceneError(f"sound {s['id']}: unknown source_entity {s['source_entity']}")
        if not s.get("file"):
            raise SceneError(f"sound {s['id']}: file is required")
        start, dur = float(s.get("start_s", 0)), float(s.get("duration_s", 0))
        if start < 0 or dur <= 0 or start + dur > FIXED["duration_s"] + 1e-9:
            raise SceneError(f"sound {s['id']}: need 0 <= start_s and start_s + duration_s <= 10")


def _mapped(entity, table):
    out = {}
    for key, value in entity.items():
        if key in table:
            out[table[key]] = copy.deepcopy(value)
    out.update(copy.deepcopy(entity.get("options", {})))
    return out


def to_plan(scene):
    """Return (plan, points) for the renderers and the audio step."""
    validate(scene)
    cam = scene["camera"]
    house = scene.get("house", {})
    camera = dict(eye=list(cam["eye_m"]), forward=list(cam["forward"]), hfov=float(cam.get("hfov_deg", 85.0)))
    plan = dict(id=scene.get("name", "scene"), attempt="slim", family=house.get("dataset"), actors=[], props=[], native_props=[])
    if scene["renderer"] == "habitat":
        camera.update(stage=house["stage_glb"], nav=house["navmesh"])
    else:
        plan.update(house=house["house_id"], recipe=house["recipe"])
        plan.update(copy.deepcopy(house.get("unreal_options", {})))
    plan["camera"] = camera
    points = []
    for e in scene.get("entities", []):
        if e["kind"] == "human":
            spec = dict(id=e["id"]); spec.update(_mapped(e, _HUMAN_KEYS)); plan["actors"].append(spec)
        elif e["kind"] == "point":
            points.append(dict(id=e["id"], position=list(e["position_m"]), kind="point"))
        elif scene["renderer"] == "habitat":
            spec = dict(id=e["id"]); spec.update(_mapped(e, _HABITAT_OBJECT_KEYS)); spec.setdefault("kind", e["kind"])
            plan["props"].append(spec)
        else:
            spec = dict(id=e["id"]); spec.update(_mapped(e, _UNREAL_OBJECT_KEYS)); spec.setdefault("kind", e["kind"])
            plan["native_props"].append(spec); plan["props"].append(copy.deepcopy(spec))
    used = {p.get("semantic_id") for p in plan["props"]}
    next_id = 600
    for p in plan["props"]:
        if scene["renderer"] == "habitat" and not p.get("semantic_id"):
            while next_id in used:
                next_id += 1
            p["semantic_id"] = next_id; used.add(next_id)
    targets = scene.get("visibility_targets")
    plan["candidate_ids"] = list(targets) if targets is not None else [e["id"] for e in scene.get("entities", []) if e["kind"] != "point"]
    events = []
    for s in scene.get("sounds", []):
        endpoint = s.get("source_entity")
        if not endpoint:
            endpoint = s["id"]
            points.append(dict(id=endpoint, position=list(s["position_m"]), kind="point"))
        event = dict(sound_id=s["id"], endpoint=endpoint, path=s["file"], start=float(s["start_s"]), duration=float(s["duration_s"]),
                     gain=float(s.get("gain", 0.32)), **{"class": s.get("class", "unspecified")})
        if s.get("asset_id"):
            event["asset_id"] = s["asset_id"]
        if s.get("offset_s"):
            event["offset_s"] = float(s["offset_s"])
        if s.get("transcript"):
            event["transcript"] = s["transcript"]
        events.append(event)
    plan["events"] = events
    return plan, points
