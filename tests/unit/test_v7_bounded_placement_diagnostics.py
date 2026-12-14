from copy import deepcopy
import hashlib,json
import numpy as np
import pytest
from avengine.capture import v7_placement_diagnostics as diagnostics
pytestmark=pytest.mark.fast_unit

def test_large_diagnostics_are_bounded_without_changing_live_inputs():
    vertices=np.arange(30000,dtype=float).reshape(-1,3)
    payload={'status':'rejected_layout_pass','failed_asset_id':'original_body','surface':'floor','search_pass':2,
             'candidates':300,'attempts':300,'rejection_counts':{'contact':300},
             'rejection_samples':[{'reason':'contact','detail':{'vertices':vertices,'gap_m':.001}}for _ in range(200)]}
    digest=hashlib.sha256(vertices.tobytes()).hexdigest();original_counts=deepcopy(payload['rejection_counts'])
    result=diagnostics.summarize_rejection(payload)
    assert len(result['rejection_samples'])==100
    assert result['rejection_counts']==original_counts
    assert result['diagnostic_summary']['rejection_sample_count']==200
    assert result['diagnostic_summary']['sample_reason_distribution']=={'contact':200}
    assert len(json.dumps(result))<2_000_000
    assert len(payload['rejection_samples'])==200 and payload['rejection_counts']==original_counts
    assert hashlib.sha256(vertices.tobytes()).hexdigest()==digest
    assert result['status']==payload['status'] and result['search_pass']==2

def test_existing_rejection_path_and_classifier_fields_are_retained(tmp_path,monkeypatch):
    seen=[];monkeypatch.setattr(diagnostics,'write_json',lambda path,value:seen.append((path,value)))
    original={'status':'fail','rejection_counts':{'body_contact':31},'rejection_samples':[{'reason':'body_contact'}]*120}
    path=diagnostics.record_placement_rejection(tmp_path,'voice1',2,original)
    assert path==tmp_path/'attachment_rejection_voice1_pass_002.json'
    assert seen[0][0]==path and seen[0][1]['rejection_counts']=={'body_contact':31}
    assert seen[0][1]['status']=='fail' and len(seen[0][1]['rejection_samples'])==100
    assert len(original['rejection_samples'])==120
