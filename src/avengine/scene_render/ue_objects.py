"""Transient base-color overrides on an unchanged admitted native StaticMesh."""
from pathlib import Path
import numpy as np
from .common import sha
from .ue_human import scene,xyz

def recolor(game,prop):
    spec=prop['spec'];path=Path(spec['basecolor_texture'])
    library=game.get_unreal_object(uclass='UKismetRenderingLibrary');system=game.get_unreal_object(uclass='UKismetSystemLibrary')
    texture=library.ImportFileAsTexture2D(Filename=str(path),as_unreal_object=True)
    game.unreal_service.add_object_to_root(uobject=texture);records=[]
    for runtime in prop['runtimes']:
        component=runtime['component'];assert int(component.GetNumMaterials())==1
        original=component.GetMaterial(ElementIndex=0,as_unreal_object=True)
        mid=component.CreateDynamicMaterialInstance(ElementIndex=0,SourceMaterial=original,as_unreal_object=True)
        before=mid.K2_GetTextureParameterValue(ParameterName='MetallicRoughnessTexture',as_unreal_object=True)
        before_path=str(system.GetPathName(Object=before))
        mid.SetTextureParameterValue(ParameterName='BaseColorTexture',Value=texture)
        observed=mid.K2_GetTextureParameterValue(ParameterName='BaseColorTexture',as_unreal_object=True)
        assert str(system.GetPathName(Object=observed))==str(system.GetPathName(Object=texture))
        after=mid.K2_GetTextureParameterValue(ParameterName='MetallicRoughnessTexture',as_unreal_object=True)
        assert before_path==str(system.GetPathName(Object=after))
        mesh=component.get_property_value(property_name='StaticMesh',as_unreal_object=True)
        game.unreal_service.add_object_to_root(uobject=mid)
        records.append(dict(static_mesh=str(system.GetPathName(Object=mesh)),basecolor_png=str(path),basecolor_sha256=sha(path),
            roughness_metallic_texture_before=before_path,roughness_metallic_texture_after=before_path,
            only_change='BaseColorTexture on new transient dynamic material instance; shared source material never edited'))
    return records

def observation(prop):
    runtimes=prop['runtimes'];assert len(runtimes)==1,'Multi-part emitters require an explicit authority rule'
    r=runtimes[0]
    mouth=scene(xyz(r['emitter_component'].K2_GetComponentLocation(as_dict=True))).tolist()
    root=scene(xyz(r['anchor'].K2_GetActorLocation(as_dict=True))).tolist()
    return dict(id=prop['spec']['id'],position_m=mouth,root_position_m=root,
        native_anchor_transform=r['anchor'].GetTransform(as_dict=True),geometry_asset_id=prop['asset']['asset_id'])
