"""Native Habitat world and articulated human actors (seated, standing idle, walking).

Moved unchanged from the November showcase renderer; only imports and shared paths
were rewired. All animation DOFs reach the native articulated skin.
"""
import json,math,copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
from .common import P,dump,normalized,bbox,camera_basis,habitat_runtime
from avengine.assets.glb import load_glb
from avengine.assets.roster_motion.io import read_glb
from avengine.assets.roster_motion.pose import pose,globals_at,animation_times
from avengine.assets.habitat import HabitatLinkJointBlock,build_habitat_asset_mapping
from avengine.assets.local_tr_habitat import build_local_tr_habitat_mapping,bind_local_tr_habitat_layout
from avengine.assets.habitat_capture import _apply_root_with_habitat
from avengine.assets.source_materials import configure_source_pbr
from avengine.assets.skinning import compile_skinning
from avengine.qa.v7_human_admission import skin_native_vertices
from avengine.assets.roster_motion.contact import FootPlant,two_bone,find_bone,rotate_subtree
def level_axis(a):
 a=normalized(a);k=np.cross(a,[0.,1.,0.]);K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]);return np.eye(3)+K+K@K/(1+a[1])
def ry(a):return Rotation.from_rotvec([0,a,0]).as_matrix()
class World:
 def __init__(self,camera):
  self.camera=camera;self.rt=habitat_runtime();self.hs,self.mn,self.qt=self.rt.habitat_sim,self.rt.magnum,self.rt.quaternion
  hs=self.hs;cfg=hs.SimulatorConfiguration();cfg.scene_id=camera['stage'];cfg.gpu_device_id=-1;cfg.enable_physics=True;cfg.load_semantic_mesh=True;cfg.physics_config_file=str(self.rt.physics_config_path)
  s=hs.CameraSensorSpec();s.uuid='rgb';s.sensor_type=hs.SensorType.COLOR;s.resolution=[720,1280];s.position=self.mn.Vector3(0);s.hfov=camera['hfov'];agent=hs.agent.AgentConfiguration();ids=hs.CameraSensorSpec();ids.uuid='instance_ids';ids.sensor_type=hs.SensorType.SEMANTIC;ids.resolution=[720,1280];ids.position=self.mn.Vector3(0);ids.hfov=camera['hfov'];agent.sensor_specifications=[s,ids];config=hs.Configuration(cfg,[agent]);self.sim=hs.Simulator(config)
  maps=Path('/proc/self/maps').read_text()
  if 'libEGL_nvidia' in maps or not any(t in maps for t in ('swrast_dri','libgallium')):raise RuntimeError('CPU-only native GL not verified')
  if not self.sim.pathfinder.load_nav_mesh(camera['nav']):raise ValueError('Source navmesh missing')
  camera_floor=np.array(camera['eye'])-[0,1.6,0];nav=np.asarray(self.sim.pathfinder.snap_point(camera_floor),float)
  if not np.isfinite(nav).all() or np.linalg.norm((nav-camera_floor)[[0,2]])>.18:raise ValueError('Camera is outside navigable floor')
  physical=self.floor(camera_floor)
  if abs(camera['eye'][1]-physical-1.6)>.05:raise ValueError('Camera eye is not 1.6 m above actual stage floor')
  forward,right,up=camera_basis(camera['forward']);state=hs.AgentState();state.position=camera['eye'];state.rotation=self.qt.from_rotation_matrix(np.stack((right,up,-forward),axis=1));self.sim.get_agent(0).set_state(state);sensor=self.sim._sensors['rgb']._sensor_object;self.view=np.linalg.inv(np.asarray(sensor.node.absolute_transformation(),float));self.projection=np.asarray(sensor.render_camera.projection_matrix,float);configure_source_pbr(config,hs,metadata_mediator=self.sim.metadata_mediator);self.actors=[];self.props=[]
 def floor(self,position):
  p=np.asarray(position,float);hits=self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(p+[0,.35,0]),self.mn.Vector3(0,-1,0)),3.0).hits
  if not hits:raise ValueError('No physical surface below '+str(position))
  return float(hits[0].point[1])
 def ray(self,origin,direction,length=20):return self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(origin),self.mn.Vector3(normalized(direction))),length).hits
 def pixels(self):return np.asarray(self.sim.get_sensor_observations()['rgb'])[...,:3].copy()
 def add_actor(self,spec):a=Actor(self,spec);self.actors.append(a);return a
 def add_prop(self,spec):
  path=spec['path'];d,b=read_glb(path);geometry,_=pose(d,b,canonical_flip=False,ground=False);vertices=np.concatenate([a['positions'] for a in geometry]);attrs=self.sim.get_object_template_manager().create_new_template('all8_'+spec['id']);attrs.render_asset_handle=path;attrs.collision_asset_handle=path;attrs.compute_COM_from_shape=False;attrs.is_collidable=False;attrs.shader_type='pbr';tid=self.sim.get_object_template_manager().register_template(attrs);obj=self.sim.get_rigid_object_manager().add_object_by_template_id(tid);obj.motion_type=self.hs.physics.MotionType.KINEMATIC
  scale=np.array([spec.get('scale',1.),spec.get('scale_y',spec.get('scale',1.)),spec.get('scale',1.)]);rotation=ry(math.radians(spec.get('yaw_deg',0)));matrix=np.eye(4);matrix[:3,:3]=rotation@np.diag(scale);matrix[:3,3]=np.asarray(spec['position'])
  if spec.get('anchor','bottom') in ('bottom','bottom_center'):matrix[1,3]-=float((vertices@matrix[:3,:3].T)[:,1].min())
  if spec.get('anchor')=='bottom_center':matrix[:3,3]-=rotation@np.array([(vertices[:,0].min()+vertices[:,0].max())/2*scale[0],0,(vertices[:,2].min()+vertices[:,2].max())/2*scale[2]])
  pose_matrix=matrix.copy();pose_matrix[:3,:3]=rotation;_apply_root_with_habitat(obj,pose_matrix,qt=self.qt,mn=self.mn)
  if np.any(scale!=1.):obj.root_scene_node.scaling=self.mn.Vector3(scale)
  record={'spec':spec,'object':obj,'vertices':vertices,'matrix':matrix};self.props.append(record);return record
 def row(self,index):
  boxes={};emitters={};actors=[]
  for a in self.actors:
   rec=a.apply(index);vertices=a.vertices();foot=np.median(vertices[vertices[:,1]<vertices[:,1].min()+.08],axis=0);head=np.median(vertices[vertices[:,1]>vertices[:,1].max()-.15],axis=0);axis=head-foot;rec['native_skin_sole_y_m']=float(vertices[:,1].min());rec['stage_floor_y_m']=float(a.position[1]);rec['native_skin_sole_gap_m']=float(vertices[:,1].min()-a.position[1]);rec['native_skin_body_axis_tilt_deg']=float(np.degrees(np.arctan2(np.linalg.norm(axis[[0,2]]),axis[1])));boxes[a.spec['id']]=bbox(vertices,self.view,self.projection);emitters[a.spec['id']]=rec['mouth'];actors.append(rec)
  for p in self.props:
   spec=p['spec'];matrix=p['matrix'].copy()
   if spec.get('parent_prop'):
    parent=next(x for x in self.props if x['spec']['id']==spec['parent_prop']);matrix=parent['matrix'].copy()
   if spec.get('attach_actor'):
    actor=next(a for a in self.actors if a.spec['id']==spec['attach_actor']);head_name=next(n for n in actor.links if n.endswith('Head'));head=np.asarray(actor.obj.get_link_scene_node(actor.links[head_name]).absolute_transformation(),float)[:3,3];r_name=next(n for n in actor.links if n.endswith('R Hand'));rh=np.asarray(actor.obj.get_link_scene_node(actor.links[r_name]).absolute_transformation(),float)[:3,3]
    if spec.get('attachment') in ('phone','phone_palm'):
     normal=rh-head;normal[1]=0;normal=normalized(normal);x=np.array([0.,1.,0.]);z=normalized(np.cross(x,normal));matrix[:3,:3]=np.stack((x,normal,z),axis=1);target=rh+[0,-.06,0]
     if spec.get('attachment')=='phone_palm':
      finger_name=next((n for n in actor.links if n.replace('_',' ').replace('-',' ').endswith(' R Finger1')),None)
      finger=np.asarray(actor.obj.get_link_scene_node(actor.links[finger_name]).absolute_transformation(),float)[:3,3] if finger_name else rh+[0,.035,0];target=(rh+finger)/2;matrix[:3,:3]*=float(spec.get('scale',1.))
    else:
     l_name=next(n for n in actor.links if n.endswith('L Hand'));lh=np.asarray(actor.obj.get_link_scene_node(actor.links[l_name]).absolute_transformation(),float)[:3,3];x=normalized(rh-lh);up=np.array([0.,1.,0.]);z=normalized(np.cross(x,up));up=normalized(np.cross(z,x));matrix[:3,:3]=np.stack((x,up,z),axis=1);target=(lh+rh)/2+[0,.006,0]
    center=(p['vertices'].min(0)+p['vertices'].max(0))/2;matrix[:3,3]=target-matrix[:3,:3]@center
   if spec.get('screen_phase') is not None and (index//30)%2!=spec['screen_phase']:matrix[1,3]-=50
   scales=np.linalg.norm(matrix[:3,:3],axis=0);native_pose=matrix.copy();native_pose[:3,:3]/=scales;_apply_root_with_habitat(p['object'],native_pose,qt=self.qt,mn=self.mn)
   if np.any(abs(scales-1)>1e-7):p['object'].root_scene_node.scaling=self.mn.Vector3(scales)
   if np.linalg.norm(np.asarray(p['object'].translation,float)-matrix[:3,3])>1e-5:raise ValueError('Native rigid emitter transform readback mismatch')
   verts=p['vertices']@matrix[:3,:3].T+matrix[:3,3];boxes[spec['id']]=bbox(verts,self.view,self.projection);emitters[spec['id']]=(matrix@np.r_[spec.get('emitter_local',[0,.15,0]),1])[:3].tolist()
  return {'frame_index':index,'time_s':index/15,'boxes':boxes,'emitters':emitters,'actors':actors}
 def close(self):self.sim.close()
class Actor:
 def __init__(self,w,spec):
  self.w=w;self.spec=spec;self.q=Path(spec['skeletal_asset_root']) if spec.get('skeletal_asset_root') else P/'skeletal_native'/spec['body'];self.q=self.q/'colors'/spec['color'] if spec.get('color') and not spec.get('skeletal_asset_root') else self.q;q=self.q;doc=load_glb(q/'root_local.glb');self.source,self.blob=read_glb(json.loads((q/'pose_reference.json').read_text())['source']);self.names={n['name']:i for i,n in enumerate(self.source['nodes']) if 'name' in n};self.parents={j:i for i,n in enumerate(self.source['nodes']) for j in n.get('children',[])}
  report=json.loads((q/'rebase.json').read_text());base=build_habitat_asset_mapping(doc,actor_from_skin_root=report['skin']['actor_from_canonical_root'],actor_from_skin_root_source=str(q/'rebase.json'));self.root_name=base.root_joint_id;self.compiled=compile_skinning(doc);self.skin_names=[doc.json['nodes'][j].get('name','') for j in self.compiled.joint_node_indices];self.order=base.runtime_joint_order;self.rootid=self.names[base.root_joint_id];self.motion=np.load(q/'idle_native.npz');actions=SimpleNamespace(source_glb_sha256=doc.sha256,runtime_joint_order=tuple(self.motion['runtime_joint_order']),translation_driven_joint_ids=tuple(self.motion['translation_driven_joint_ids']),rest_translations_m=self.motion['rest_translations_m'],actions=(SimpleNamespace(semantic_action_id='idle',translations_m=self.motion['translations_m'],rotations_xyzw=self.motion['rotations_xyzw']),));mapping=build_local_tr_habitat_mapping(doc,actions,actor_from_skin_root=base.actor_from_skin_root,actor_from_skin_root_source=str(q/'rebase.json'))
  tm=w.sim.metadata_mediator.ao_template_manager;loaded=tm.load_configs(str(spec.get('semantic_config_override',q/'human.ao_config.json')));handle=tm.get_template_handle_by_id(loaded[0]);self.obj=w.sim.get_articulated_object_manager().add_articulated_object_by_template_handle(handle);self.obj.motion_type=w.hs.physics.MotionType.KINEMATIC;blocks=[HabitatLinkJointBlock(link_name=self.obj.get_link_name(i),joint_position_offset=int(self.obj.get_link_joint_pos_offset(i)),joint_position_count=int(self.obj.get_link_num_joint_pos(i))) for i in self.obj.get_link_ids()];self.binding=bind_local_tr_habitat_layout(mapping,blocks,joint_position_count=len(self.obj.joint_positions));self.links={self.obj.get_link_name(i):i for i in self.obj.get_link_ids()};self.mouth_name=next(n for n in self.names if n.endswith('MUpperLip'));self.skin_entry={'bundle':SimpleNamespace(paths_by_role={'visual':q/'root_local.glb'}),'object':self.obj};self.action=spec.get('action','idle');self.clip=next(a for a in self.source['animations'] if a['name']=={'idle':'Standing_Idle','sit':'Sitting_Idle','walk':'Walking'}[self.action]);times=animation_times(self.source,self.blob,self.clip);self.start=float(times.min());self.duration=float(times.max()-times.min());self.position=np.asarray(spec['position'],float);self.position[1]=w.floor(self.position)
  nav=np.asarray(w.sim.pathfinder.snap_point(self.position),float)
  if self.action!='sit' and (not np.isfinite(nav).all() or np.linalg.norm((nav-self.position)[[0,2]])>.20):raise ValueError('Actor outside navigable floor: '+spec['id'])
  verts=np.load(q/'first_pose_vertices.npy');ref=json.loads((q/'pose_reference.json').read_text());foot=np.asarray(ref['foot_m']);head=np.asarray(ref['head_m']);lev=np.eye(3) if spec.get('uncorrected_reference') else level_axis(head-foot);yaw=math.radians(spec.get('yaw_deg',180))
  if 'face_target' in spec:
   initial=globals_at(self.source,self.blob,self.clip,self.start);head_id=next(i for n,i in self.names.items() if n.endswith('Head'));source_face=lev@(initial[self.names[self.mouth_name]][:3,3]-initial[head_id][:3,3]);desired=np.asarray(spec['face_target'])-np.asarray(spec.get('seat_center',self.position) if self.action=='sit' else self.position);yaw=math.atan2(desired[0],desired[2])-math.atan2(source_face[0],source_face[2])
  rot=ry(yaw)@lev;shifted=(verts-foot)@lev.T;floor_offset=-float(shifted[:,1].min());self.world=np.eye(4);self.world[:3,:3]=rot;self.world[:3,3]=self.position-rot@foot+[0,floor_offset,0];self.before_tilt=0. if spec.get('uncorrected_reference') else float(np.degrees(np.arccos(normalized(head-foot)[1])))
  if self.action=='sit':
   # Sitting is grounded from its own feet; standing correction is kept small.
   parts,_=pose(self.source,self.blob,self.clip,self.start,canonical_flip=False,ground=False);v=np.concatenate([p['positions'] for p in parts]);minimum=(v@rot.T)[:,1].min();self.world[:3,3]=self.position-[0,minimum,0]
   if 'seat_center' in spec:
    g0=globals_at(self.source,self.blob,self.clip,self.start);pelvis=g0[self.rootid][:3,3];seat=np.asarray(spec['seat_center']);self.world[[0,2],3]=seat[[0,2]]-(rot@pelvis)[[0,2]]
  self.footplant=None
  if self.action=='walk':
   end=np.asarray(spec['end_position'],float);end[1]=w.floor(end);path=np.linspace(self.position,end,150)
   for pt in path:
    nav=np.asarray(w.sim.pathfinder.snap_point(pt),float)
    if not np.isfinite(nav).all() or np.linalg.norm((nav-pt)[[0,2]])>.12:raise ValueError('Walking path leaves the actual source navmesh')
   delta=end-self.position;horizontal=np.linalg.norm(delta[[0,2]]);yaw=math.atan2(-delta[0],-delta[2]);rate=spec.get('play_rate',horizontal/10/.85);self.footplant=FootPlant(self.source,self.blob,self.clip,np.arange(150)/15,path,np.full(150,yaw),rate,self.start,self.duration,w.floor,emitter_bone=self.mouth_name);self.walk_positions=path
  self.native_level_receipt=None
  if self.action=='sit':
   self.apply(0);native=self.vertices();self.world[1,3]+=float(self.position[1]-native[:,1].min())
  if self.action=='idle' and not spec.get('uncorrected_reference'):
   self.apply(0);native=self.vertices();nf=np.median(native[native[:,1]<native[:,1].min()+.08],axis=0);nh=np.median(native[native[:,1]>native[:,1].max()-.15],axis=0);L=level_axis(nh-nf);changed=(native-nf)@L.T+nf;lift=float(self.position[1]-changed[:,1].min());H=np.eye(4);H[:3,:3]=L;H[:3,3]=nf-L@nf+[0,lift,0];self.world=H@self.world;axis=nh-nf;self.native_level_receipt={'native_additional_reference_tilt_deg':float(np.degrees(np.arctan2(np.linalg.norm(axis[[0,2]]),axis[1]))),'native_pivot_m':nf.tolist(),'native_floor_lift_m':lift,'method':'one fixed foot-pivot correction from observed native skin at the first idle pose; original animated root/joint tracks retained'}
 def vertices(self):
  missing=[n for n in self.skin_names if n not in self.links and n!=self.root_name]
  if missing:raise ValueError('Actual native skin has unmapped joints: '+str(missing))
  matrices=np.stack([np.asarray(self.obj.root_scene_node.absolute_transformation() if n==self.root_name else self.obj.get_link_scene_node(self.links[n]).absolute_transformation(),float) for n in self.skin_names]);vertices,_=skin_native_vertices(self.compiled,matrices);return np.concatenate(vertices) if isinstance(vertices,list) else np.asarray(vertices)
 def apply(self,index):
  if self.footplant is None:
   t=self.start+(index/15+self.spec.get('phase_offset_s',0))%self.duration;g=globals_at(self.source,self.blob,self.clip,t);world=self.world
  else:
   g,_,walk_receipt=self.footplant.frame(index);world=np.eye(4);world[:3,:3]=ry(float(walk_receipt['yaw_rad']))@np.diag([-1.,1.,-1.]);world[:3,3]=walk_receipt['world_root_m']
  if self.spec.get('seat_lower_m') or self.spec.get('seat_raise_m'):
   lower=float(self.spec.get('seat_lower_m',0))-float(self.spec.get('seat_raise_m',0));assert self.action=='sit' and -.2<=lower<=.12
   world=world.copy();world[1,3]-=lower
   for side in ('L','R'):
    thigh=find_bone(self.source,' '+side+' Thigh');calf=find_bone(self.source,' '+side+' Calf');foot=find_bone(self.source,' '+side+' Foot')
    target=g[foot][:3,3]+world[:3,:3].T@np.array([0.,lower,0.])
    two_bone(self.source,g,thigh,calf,foot,target,g[foot][:3,:3])
  if self.spec.get('seated_feet_targets_m'):
   assert self.action=='sit'
   for side,target_world in self.spec['seated_feet_targets_m'].items():
    thigh=find_bone(self.source,' '+side+' Thigh');calf=find_bone(self.source,' '+side+' Calf');foot=find_bone(self.source,' '+side+' Foot')
    target=(np.linalg.inv(world)@np.r_[target_world,1.])[:3]
    two_bone(self.source,g,thigh,calf,foot,target,g[foot][:3,:3])
  if self.spec.get('turn_at_s') is not None:
   fraction=np.clip((index/15-self.spec['turn_at_s'])/.8,0,1);angle=math.radians(self.spec.get('turn_head_deg',45))*fraction*float(1 if index/15<8.8 else max(0,(10-index/15)/1.2));head=next(i for n,i in self.names.items() if n.endswith('Head'));spine=next(i for n,i in self.names.items() if n.endswith('Spine2'))
   if self.spec.get('turn_torso_deg'):rotate_subtree(self.source,g,spine,ry(math.radians(self.spec['turn_torso_deg'])*fraction))
   rotate_subtree(self.source,g,head,ry(angle))
  if self.spec.get('book_hand'):
   chest=find_bone(self.source,' Spine2');head=find_bone(self.source,' Head');rotate_subtree(self.source,g,head,Rotation.from_rotvec([.12,0,0]).as_matrix())
   for side,sign in [('L',1),('R',-1)]:
    upper=find_bone(self.source,' '+side+' UpperArm');fore=find_bone(self.source,' '+side+' Forearm');hand=find_bone(self.source,' '+side+' Hand');target=g[chest][:3,3]+[sign*.13,.08,.22];two_bone(self.source,g,upper,fore,hand,target,g[hand][:3,:3])
  if self.spec.get('book_hand_anatomical') or self.spec.get('phone_hand_anatomical'):
   head=find_bone(self.source,' Head');front=g[self.names[self.mouth_name]][:3,3]-g[head][:3,3];front[1]=0;front=normalized(front);right=normalized(np.cross(front,[0.,1.,0.]));up=np.array([0.,1.,0.])
   if self.spec.get('book_hand_anatomical'):
    chest=find_bone(self.source,' Spine2');rotate_subtree(self.source,g,head,Rotation.from_rotvec(right*.12).as_matrix())
    for side,sign in [('L',-1),('R',1)]:
     upper=find_bone(self.source,' '+side+' UpperArm');fore=find_bone(self.source,' '+side+' Forearm');hand=find_bone(self.source,' '+side+' Hand');target=g[chest][:3,3]+front*.24-up*.08+right*(sign*.12);two_bone(self.source,g,upper,fore,hand,target,g[hand][:3,:3])
   if self.spec.get('phone_hand_anatomical'):
    upper=find_bone(self.source,' R UpperArm');fore=find_bone(self.source,' R Forearm');hand=find_bone(self.source,' R Hand');target=g[head][:3,3]+right*.13-front*.015-up*.025
    if self.spec['phone_hand_anatomical']=='speaker':target=g[head][:3,3]+right*.11+front*.22-up*.28
    relative_wrist=g[fore][:3,:3].T@g[hand][:3,:3];two_bone(self.source,g,upper,fore,hand,target,g[hand][:3,:3])
    if self.spec.get('preserve_relative_wrist'):rotate_subtree(self.source,g,hand,(g[fore][:3,:3]@relative_wrist)@g[hand][:3,:3].T)
  if self.spec.get('read_head_down_deg'):
   head=find_bone(self.source,' Head');front=g[self.names[self.mouth_name]][:3,3]-g[head][:3,3];front[1]=0;right=normalized(np.cross(normalized(front),[0.,1.,0.]));rotate_subtree(self.source,g,head,Rotation.from_rotvec(-right*math.radians(self.spec['read_head_down_deg'])).as_matrix())
  if self.spec.get('hand_target_world'):
   upper=find_bone(self.source,' R UpperArm');fore=find_bone(self.source,' R Forearm');hand=find_bone(self.source,' R Hand');target=(np.linalg.inv(world)@np.r_[self.spec['hand_target_world'],1])[:3];two_bone(self.source,g,upper,fore,hand,target,g[hand][:3,:3])
  if self.spec.get('phone_hand'):
   upper=find_bone(self.source,' R UpperArm');fore=find_bone(self.source,' R Forearm');hand=find_bone(self.source,' R Hand');head=find_bone(self.source,' Head');target=g[head][:3,3]+world[:3,:3].T@np.array([.13,-.045,0]);two_bone(self.source,g,upper,fore,hand,target,g[hand][:3,:3])
  translations=[];quats=[]
  for name in self.order:
   j=self.names[name];local=np.linalg.inv(g[self.parents[j]])@g[j];translations.append(local[:3,3]);quats.append(Rotation.from_matrix(local[:3,:3]).as_quat())
  translations=np.asarray(translations);quats=np.asarray(quats);quats/=np.linalg.norm(quats,axis=1,keepdims=True);quats[quats[:,3]<0]*=-1;rest=self.motion['rest_translations_m']
  if float(np.max(abs(translations-rest)))>2e-5:raise ValueError('Uncompiled joint translations in '+self.action)
  self.obj.joint_positions=np.asarray(self.binding.map_pose(rest,quats));_apply_root_with_habitat(self.obj,world@g[self.rootid],qt=self.w.qt,mn=self.w.mn);observed=np.asarray(self.obj.get_link_scene_node(self.links[self.mouth_name]).absolute_transformation(),float)[:3,3];expected=(world@g[self.names[self.mouth_name]])[:3,3];error=float(np.linalg.norm(observed-expected))
  if error>.002:raise ValueError('Native mouth FK disagreement: '+str(error))
  rec={'id':self.spec['id'],'body':self.spec['body'],'action':self.action,'mouth':observed.tolist(),'native_mouth_fk_error_m':error,'joint_positions':np.asarray(self.obj.joint_positions).tolist(),'upright_reference_correction_deg':self.before_tilt,'native_level_receipt':getattr(self,'native_level_receipt',None),'native_root':np.asarray(self.obj.root_scene_node.absolute_transformation(),float).tolist()}
  if self.footplant is not None:rec['gait']={k:walk_receipt[k] for k in ('source_phase_s','time_s','world_root_m','yaw_rad','feet','pelvis_lowering_m')}
  if self.spec.get('phone_hand'):
   hand_name=next(n for n in self.links if n.endswith('R Hand'));rec['phone_hand_world']=np.asarray(self.obj.get_link_scene_node(self.links[hand_name]).absolute_transformation(),float).tolist()
  return rec
