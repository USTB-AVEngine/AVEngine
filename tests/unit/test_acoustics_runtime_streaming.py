"""The bounded verifier must retain every native V1 hash and rejection."""
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import pytest

from avengine.acoustics import runtime
from test_v1_acoustic_upload_reuse import _scene, _reference_canonical_world_geometry


@pytest.mark.parametrize("seed", [7, 13, 119])
def test_external_sort_preserves_exact_v1_bytes_across_many_runs(monkeypatch, tmp_path, seed):
    scene = _scene(seed=seed)
    reference = _reference_canonical_world_geometry(scene)
    # Force array chunks, multiple sorted runs and a second merge generation.
    monkeypatch.setattr(runtime, "_CANONICAL_SORT_BYTES", 180)
    monkeypatch.setattr(runtime, "_CANONICAL_ARRAY_ROWS", 2)
    monkeypatch.setattr(runtime, "_CANONICAL_MERGE_FAN_IN", 2)
    monkeypatch.setattr(runtime.tempfile, "tempdir", str(tmp_path))
    assert runtime._canonical_world_geometry(scene) == reference
    assert runtime._canonical_world_geometry_digest(scene) == (
        hashlib.sha1(reference).hexdigest(), len(reference)
    )
    assert list(tmp_path.iterdir()) == []


def test_upload_report_never_materializes_canonical_geometry(monkeypatch):
    scene = _scene()
    reference = _reference_canonical_world_geometry(scene)
    def reject_materialization(*args):
        raise AssertionError("production verifier built the complete canonical byte string")
    monkeypatch.setattr(runtime, "_canonical_world_geometry", reject_materialization)
    report = runtime._expected_upload_report(scene)
    assert report["expected_world_geometry_sha1"] == hashlib.sha1(reference).hexdigest()
    assert report["expected_canonical_byte_count"] == len(reference)
    runtime._verify_upload_report(scene, report)
    wrong = dict(report, expected_world_geometry_sha1="0" * 40)
    with pytest.raises(runtime.RuntimeContractError, match="expected_world_geometry_sha1"):
        runtime._verify_upload_report(scene, wrong)


def test_material_receipts_hash_the_same_full_index_stream(monkeypatch):
    scene = _scene()
    expected = []
    for item in scene.objects:
        faces = np.asarray(item["triangles"], dtype=np.uint32)
        ids = np.asarray(item["triangle_material_ids"], dtype=np.uint32)
        for material_id, category in enumerate(scene.material_categories):
            selected = np.ascontiguousarray(faces[ids == material_id].reshape(-1), dtype="<u4")
            if not len(selected):
                continue
            payload = (b"AVENGINE_RLR_ADD_MESH_INDICES_V1\0"
                + runtime._length_prefixed(str(item["object_id"]))
                + runtime._length_prefixed(category) + (3).to_bytes(8, "little")
                + len(selected).to_bytes(8, "little") + selected.tobytes())
            expected.append({
                "object_id": str(item["object_id"]), "material_category": category,
                "triangle_count": len(selected) // 3, "index_count": len(selected),
                "canonical_payload_byte_count": len(payload),
                "canonical_payload_sha1": hashlib.sha1(payload).hexdigest(),
            })
    monkeypatch.setattr(runtime, "_CANONICAL_ARRAY_ROWS", 2)
    assert runtime._expected_material_upload_receipts(scene) == expected


def test_external_sort_cleans_its_private_files_when_geometry_is_invalid(monkeypatch, tmp_path):
    scene = _scene()
    broken = dict(scene.objects[1])
    vertices = np.array(broken["vertices"], copy=True)
    vertices[0, 0] = np.inf
    broken["vertices"] = vertices
    scene = replace(scene, objects=(scene.objects[0], broken))
    monkeypatch.setattr(runtime, "_CANONICAL_SORT_BYTES", 180)
    monkeypatch.setattr(runtime.tempfile, "tempdir", str(tmp_path))
    with np.errstate(invalid="ignore"):
        with pytest.raises(runtime.RuntimeContractError, match="non-finite"):
            runtime._canonical_world_geometry_digest(scene)
    assert list(tmp_path.iterdir()) == []
