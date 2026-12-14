"""Transient native UE helpers: real registered props, screen textures, and visible masks."""
import json,math
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation
from .common import P,camera_basis
from .ue_human import Human,value,field,xyz,ue,scene,rotator,set_actor
from avengine.backends.spear_ue.research_runtime import spawn_attached_static_actor
Q=P/'quality_20261031'
def camera_pose(cam,components,camera):
 f=np.asarray(camera['forward'],float);f/=np.linalg.norm(f);cam.K2_SetActorLocationAndRotation(NewLocation=dict(zip(('X','Y','Z'),ue(camera['eye']))),NewRotation={'Roll':0.,'Pitch':math.degrees(math.asin(f[1])),'Yaw':math.degrees(math.atan2(f[2],f[0]))},bSweep=False,bTeleport=True)
 for component in components.values():component.K2_SetRelativeLocationAndRotation(NewLocation={'X':0.,'Y':0.,'Z':0.},NewRotation={'Roll':0.,'Pitch':0.,'Yaw':0.},bSweep=False,bTeleport=True);component.set_property_value(property_name='FOVAngle',property_value=float(camera['hfov']))
def align_seat(human):
 if human.spec.get('action')!='sit' or 'seat_center' not in human.spec:return
 pelvis_name=next(n for n in human.names if n.endswith('Pelvis'));current=human.bone(pelvis_name);target=ue(human.spec['seat_center']);delta=target-current;delta[2]=0;location=xyz(human.actor.K2_GetActorLocation(as_dict=True));human.actor.K2_SetActorLocation(NewLocation=dict(zip(('X','Y','Z'),location+delta)),bSweep=False,bTeleport=True)
def material_paths(game,component):
 system=game.get_unreal_object(uclass='UKismetSystemLibrary');return [str(system.GetPathName(Object=component.GetMaterial(ElementIndex=i,as_unreal_object=True))) for i in range(int(component.GetNumMaterials()))]
def clothing_materials(game,actors):
 result={};evidence={}
 for body,color in sorted({(a['body'],a['color']) for a in actors if a.get('color')}):
  path=f'/Game/V7HumanActors/{body}/{color}/BP_{body}_{color}.BP_{body}_{color}_C'
  klass=game.unreal_service.load_class(uclass='AActor',name=path)
  actor=game.unreal_service.spawn_actor(uclass=klass,spawn_parameters={'SpawnCollisionHandlingOverride':'AlwaysSpawn'})
  actor.SetActorHiddenInGame(bNewHidden=True);actor.SetActorEnableCollision(bNewActorEnableCollision=False)
  components=game.unreal_service.get_components_by_class(actor=actor,uclass='UStaticMeshComponent')
  components=list(components.values()) if isinstance(components,dict) else list(components);found={}
  for component in components:
   for i,slot in enumerate(component.GetMaterialSlotNames()):found[str(slot).lower()]=component.GetMaterial(ElementIndex=i,as_unreal_object=True)
  assert found,(body,color);result[(body,color)]=found;evidence[body+'/'+color]=dict(blueprint=path,slots=list(found))
  actor.K2_DestroyActor()
 return result,evidence
def apply_clothing(human,materials):
 color=human.spec.get('color')
 if not color:return {'status':'original materials retained'}
 available=materials[(human.spec['body'],color)];used=[]
 for i,slot in enumerate(human.comp.GetMaterialSlotNames()):
  key=str(slot).lower();matches=[name for name in available if name==key]
  if not matches and 'body' in key:matches=[name for name in available if 'body' in name]
  if matches:human.comp.SetMaterial(ElementIndex=i,Material=available[matches[0]]);used.append(dict(slot=str(slot),source_slot=matches[0]))
 assert any('body' in u['slot'].lower() for u in used),(human.spec,used)
 return dict(status='exact same-body admitted material variant',body=human.spec['body'],color=color,slots=used)
def spawn_seat(game,spec):
 kind=spec.get('new_chair_kind','dining');asset=f'/Game/V7RosterChairs/v7_chair_{kind}/v7_chair_{kind}.v7_chair_{kind}'
 center=np.asarray(spec['seat_center'],float);target=np.asarray(spec['face_target'],float);delta=target-center
 # Existing roster chair geometry is authored with forward -Z, as the roster human source.
 yaw=math.degrees(math.atan2(-delta[0],-delta[2]))
 runtime=spawn_attached_static_actor(game,actor_id=spec['id']+'_chair',static_mesh_object_path=asset,
  position_ue_cm=ue(center).tolist(),yaw_ue_degrees=-yaw,actor_scale=1.,emitter_local_ue_cm=[0,0,0])
 return dict(runtime=runtime,source_asset=asset,seat_center_m=center.tolist(),yaw_deg=yaw)
def screen_plane(game,*,position,width,height,normal,texture_path=None,texture=None,brightness=256.,rotate_uv_180=True):
 actor=game.unreal_service.spawn_actor(uclass='AStaticMeshActor',spawn_parameters={'SpawnCollisionHandlingOverride':'AlwaysSpawn'});actor.SetActorEnableCollision(bNewActorEnableCollision=False);component=game.unreal_service.get_component_by_class(actor=actor,uclass='UStaticMeshComponent');component.SetMobility(NewMobility='Movable');mesh=game.unreal_service.load_object(uclass='UStaticMesh',name='/Engine/BasicShapes/Plane.Plane');assert component.SetStaticMesh(NewMesh=mesh);component.SetCollisionEnabled(NewType='NoCollision');component.SetCastShadow(NewCastShadow=False);n=np.array(normal,float);n/=np.linalg.norm(n);horizontal=np.cross([0.,0.,1.],n);horizontal/=np.linalg.norm(horizontal);vertical=np.cross(n,horizontal);R=np.stack((horizontal,vertical,n),axis=1);set_actor(actor,ue(position),R);actor.SetActorScale3D(NewScale3D={'X':float(width),'Y':float(height),'Z':1.})
 if rotate_uv_180:set_actor(actor,ue(position),np.stack((-horizontal,-vertical,n),axis=1))
 material=game.unreal_service.load_object(uclass='UMaterialInterface',name='/Engine/EngineMaterials/Widget3DPassThrough_Opaque.Widget3DPassThrough_Opaque');mid=component.CreateDynamicMaterialInstance(ElementIndex=0,SourceMaterial=material,as_unreal_object=True)
 if texture is None:
  library=game.get_unreal_object(uclass='UKismetRenderingLibrary');texture=library.ImportFileAsTexture2D(Filename=str(texture_path),as_unreal_object=True)
 game.unreal_service.add_object_to_root(uobject=texture);mid.SetTextureParameterValue(ParameterName='SlateUI',Value=texture);mid.SetVectorParameterValue(ParameterName='TintColorAndOpacity',Value={'R':float(brightness),'G':float(brightness),'B':float(brightness),'A':1.});mid.SetScalarParameterValue(ParameterName='OpacityFromTexture',Value=0.);component.SetMaterial(ElementIndex=0,Material=mid);game.unreal_service.add_object_to_root(uobject=mid)
 system=game.get_unreal_object(uclass='UKismetSystemLibrary');assigned=mid.K2_GetTextureParameterValue(ParameterName='SlateUI',as_unreal_object=True)
 audit={'position':list(position),'width_m':width,'height_m':height,'normal_ue':xyz(component.GetUpVector(as_dict=True)).tolist(),'texture_source':str(texture_path) if texture_path else 'native scene-capture render target','assigned_texture':str(system.GetPathName(Object=assigned)),'world_transform':component.K2_GetComponentToWorld(as_dict=True)}
 if texture_path:audit['texture_size']=[int(texture.Blueprint_GetSizeX()),int(texture.Blueprint_GetSizeY())]
 try:audit['native_component_bounds']=system.GetComponentBounds(Component=component,as_dict=True)
 except Exception as error:audit['bounds_query_error']=str(error)
 try:audit['native_tint']=mid.K2_GetVectorParameterValue(ParameterName='TintColorAndOpacity',as_dict=True)
 except Exception as error:audit['tint_query_error']=str(error)
 return {'actor':actor,'component':component,'texture':texture,'material':mid,'audit':audit}
def spawn_registered_prop(game,spec):
 record=next(a for a in json.loads((P/'evidence/kujiale_ue_asset_admission.json').read_text())['assets'] if a['asset_id']==spec['asset_id']);runtimes=[]
 for i,path in enumerate(record['ue_asset_paths']):runtimes.append(spawn_attached_static_actor(game,actor_id=spec['id']+'_'+str(i),static_mesh_object_path=path,position_ue_cm=ue(spec['root_m']).tolist(),yaw_ue_degrees=-float(spec.get('yaw_deg',0)),actor_scale=float(spec.get('scale',1.)),emitter_local_ue_cm=(ue(record.get('emitter_local_m',[0,0,0]))*float(spec.get('scale',1.))).tolist()))
 return {'spec':spec,'asset':record,'runtimes':runtimes}
def primary_visible_box(mask,anchor,padding=3):
 components,count=label(mask,np.ones((3,3),int))
 if anchor is None:ids,counts=np.unique(components[components>0],return_counts=True)
 else:
  cx,cy=np.round(anchor).astype(int);roi=components[max(0,cy-18):min(mask.shape[0],cy+19),max(0,cx-18):min(mask.shape[1],cx+19)];ids,counts=np.unique(roi[roi>0],return_counts=True)
 if not len(ids):return None
 chosen=ids[np.argmax(counts)];yy,xx=np.where(components==chosen)
 if len(xx)<25:return None
 return [max(0,int(xx.min())-padding),max(0,int(yy.min())-padding),min(mask.shape[1]-1,int(xx.max())+padding),min(mask.shape[0]-1,int(yy.max())+padding)]
def pixel(point,camera):
 f,r,u=camera_basis(camera['forward']);delta=np.asarray(point)-camera['eye'];distance=delta@f;focal=640/math.tan(math.radians(camera['hfov']/2));return np.array([640+focal*(delta@r)/distance,360-focal*(delta@u)/distance])
def depth_target_mask(instance,capture,depth_reader,actors,full_depth):
 try:
  with instance.begin_frame():
   capture.set_property_value(property_name='PrimitiveRenderMode',property_value='PRM_UseShowOnlyList');capture.ClearShowOnlyComponents()
   for actor in actors:capture.ShowOnlyActorComponents(InActor=actor,bIncludeFromChildActors=True)
  with instance.end_frame():target=np.asarray(depth_reader(capture),float).squeeze()
 finally:
  with instance.begin_frame():capture.ClearShowOnlyComponents();capture.set_property_value(property_name='PrimitiveRenderMode',property_value='PRM_RenderScenePrimitives')
  with instance.end_frame():pass
 assert target.shape==full_depth.shape
 valid=np.isfinite(target)&(target>0)&(target<65000);return valid&(abs(target-full_depth)<=np.maximum(.012,.002*target))
