"""Native CPU Habitat capture with a second empty-scene instance-mask pass.

Moved from the November showcase renderer. Per frame it writes the RGB image and a
row with emitter positions, skeleton readbacks and per-entity visibility states.
"""
import copy,json,sys,traceback
from pathlib import Path
import numpy as np
from PIL import Image
from .common import P,N,FPS,dump,sha,utc,frame_paths,save_frame,bbox
from .motion import CachedMotion
from .habitat_actors import World,Actor

BaseWorld=World
class World(BaseWorld):
    def __init__(self,camera):
        super().__init__(camera)
        self.source_light_key='wave2_soft_daylight_native_sources'
        gfx=self.hs.gfx
        lights=[gfx.LightInfo(vector=self.mn.Vector4(*v,0.),color=self.mn.Color3(.35,.35,.35),model=gfx.LightPositionModel.Global) for v in [(1.,0.,0.),(-1.,0.,0.),(0.,1.,0.),(0.,-1.,0.),(0.,0.,1.),(0.,0.,-1.)]]
        self.sim.set_light_setup(lights,self.source_light_key)
    def add_prop(self,spec):
        p=super().add_prop(spec);p['object'].set_light_setup(self.source_light_key);return p

from avengine.assets.habitat_capture import _apply_root_with_habitat
from scipy.spatial.transform import Rotation
class BakedActor(Actor):
    def __init__(self,world,spec):
        base=copy.deepcopy(spec);base.update(action='idle',uncorrected_reference=True)
        super().__init__(world,base);self.spec=spec;self.cache=CachedMotion(spec['motion_cache'])
    def apply(self,index):
        if not hasattr(self,'cache'):return super().apply(index)
        g=self.cache.frames[index];translations=[];quats=[]
        for name in self.order:
            node=self.names[name];local=np.linalg.inv(g[self.parents[node]])@g[node]
            translations.append(local[:3,3]);quats.append(Rotation.from_matrix(local[:3,:3]).as_quat())
        translations=np.asarray(translations);rest=self.motion['rest_translations_m']
        assert np.max(np.abs(translations-rest))<2e-5,'Native skeletal joint translation mismatch'
        quats=np.asarray(quats);quats/=np.linalg.norm(quats,axis=1,keepdims=True);quats[quats[:,3]<0]*=-1
        self.obj.joint_positions=np.asarray(self.binding.map_pose(rest,quats))
        _apply_root_with_habitat(self.obj,g[self.rootid],qt=self.w.qt,mn=self.w.mn)
        required=[name for name in self.links if any(name.endswith(s) for s in ('MUpperLip','Head','Pelvis','L Foot','R Foot','L Hand','R Hand'))]
        actual={name:np.asarray(self.obj.get_link_scene_node(self.links[name]).absolute_transformation(),float)[:3,3] for name in required}
        error=max(float(np.linalg.norm(pos-g[self.names[name]][:3,3])) for name,pos in actual.items())
        assert error<.002,'Native Habitat FK error exceeds 2 mm'
        mouth=actual[self.mouth_name];root=np.asarray(self.obj.root_scene_node.absolute_transformation(),float)
        return dict(id=self.spec['id'],body=self.spec['body'],action='source_bone_animation',mouth=mouth.tolist(),
            root_position_m=root[:3,3].tolist(),native_root=root.tolist(),joint_positions=np.asarray(self.obj.joint_positions).tolist(),
            native_bones_m={k:v.tolist() for k,v in actual.items()},native_mouth_fk_error_m=error,native_fk_max_error_m=error,
            upright_reference_correction_deg=0.,source_motion_reference='original local Rocketbox Walking rotations; stance-driven root translation; no leg two-bone IK',
            source_frame=index,motion=self.cache.receipts[index],source_skin=self.cache.summaries[index])
class EmptyWorld(World):
    def __init__(self,camera,full):
        self.full=full;blank=copy.deepcopy(camera);blank['stage']='NONE';super().__init__(blank)
    def floor(self,position):return self.full.floor(position)
def add_actor(world,spec):
    a=BakedActor(world,spec) if spec.get('baked_motion') else Actor(world,spec)
    a.obj.set_light_setup(world.source_light_key);world.actors.append(a);return a
def measured_row(world,index):
    row=world.row(index)
    for a in world.actors:
        rec=next(r for r in row['actors'] if r['id']==a.spec['id'])
        suffixes=('Head','Neck','Spine2','MUpperLip','Pelvis','L Foot','R Foot','L Hand','R Hand','L UpperArm','R UpperArm','L Forearm','R Forearm','L Thigh','R Thigh','L Calf','R Calf')
        names=[n for n in a.links if any(n.replace('_',' ').replace('-',' ').endswith(q) for q in suffixes)]
        rec['native_bones_m']={n:np.asarray(a.obj.get_link_scene_node(a.links[n]).absolute_transformation(),float)[:3,3].tolist() for n in names}
        if a.root_name.endswith('Pelvis') and a.root_name not in rec['native_bones_m']:
            rec['native_bones_m'][a.root_name]=np.asarray(a.obj.root_scene_node.absolute_transformation(),float)[:3,3].tolist()
        rec['motion']=rec.get('motion',dict(locomotion=a.action=='walk',phase='native_sitting_mocap' if a.action=='sit' else 'source_walking_mocap'))
        if 'gait' in rec:rec['motion']['feet']=rec['gait'].get('feet',{})
    for p in world.props:
        s=p['spec']
        if s.get('attachment')!='speaker_two_hand':continue
        actor=next(a for a in world.actors if a.spec['id']==s['attach_actor'])
        hands=[]
        for suffix in ('L Hand','R Hand'):
            name=next(n for n in actor.links if n.endswith(suffix))
            hands.append(np.asarray(actor.obj.get_link_scene_node(actor.links[name]).absolute_transformation(),float)[:3,3])
        left,right=hands;across=right-left;across/=np.linalg.norm(across)
        up=np.array([0.,1.,0.]);front=np.cross(up,across);front/=np.linalg.norm(front);up=np.cross(across,front)
        rotation=np.stack((front,up,across),axis=1);assert np.linalg.det(rotation)>.99999
        matrix=np.eye(4);matrix[:3,:3]=rotation
        center=(p['vertices'].min(0)+p['vertices'].max(0))/2
        matrix[:3,3]=(left+right)/2-rotation@center
        _apply_root_with_habitat(p['object'],matrix,qt=world.qt,mn=world.mn)
        actual=np.asarray(p['object'].root_scene_node.absolute_transformation(),float)
        assert np.max(np.abs(actual-matrix))<1e-5
        p['matrix']=matrix
        row['emitters'][s['id']]=(actual@np.r_[s['emitter_local'],1])[:3].tolist()
        vertices=p['vertices']@actual[:3,:3].T+actual[:3,3]
        row['boxes'][s['id']]=bbox(vertices,world.view,world.projection)
        row.setdefault('props',[]).append(dict(id=s['id'],native_root=actual.tolist(),
            root_position_m=actual[:3,3].tolist(),two_hand_contact_points_m=[left.tolist(),right.tolist()],
            attachment='two-hand support, source speaker front +X aligned with walking direction'))
    return row
def isolated_ids(world,keep_id):
    saved=[]
    objects=[(a.spec['id'],a.obj) for a in world.actors]+[(p['spec']['id'],p['object']) for p in world.props]
    for ident,obj in objects:
        if ident==keep_id:continue
        position=np.asarray(obj.translation,float).copy();saved.append((obj,position));obj.translation=world.mn.Vector3(position+[0,-100,0])
    try:return np.asarray(world.sim.get_sensor_observations()['instance_ids']).copy()
    finally:
        for obj,position in saved:obj.translation=world.mn.Vector3(position)
def state_row(mask,target):
    y,x=np.where(mask);box=None if not len(x) else [int(x.min()),int(y.min()),int(x.max()),int(y.max())]
    v=int(mask.sum());count=int(target.sum())
    assert v<=count+4,'Full/target instance coverage disagree'
    count=max(v,count);fraction=None if not count else (count-v)/count
    state='out_of_view' if not count else 'fully_occluded' if not v else 'visible_clear' if fraction<=.1 else 'visible_occluded'
    return dict(visible_pixels=v,target_pixels=count,occlusion_fraction=fraction,state=state,bbox_xyxy=box,
        pixels_authority='native full-scene semantic IDs and matching empty-scene actor-only semantic IDs')
def render(plan,out,preview=False,path=None,actor_factory=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);world=target=None
    add=actor_factory or add_actor
    try:
        world=World(plan['camera']);target=EmptyWorld(plan['camera'],world)
        for j,original in enumerate(plan['actors']):
            spec=copy.deepcopy(original);q=Path(spec['skeletal_asset_root']) if spec.get('skeletal_asset_root') else P/'skeletal_native'/spec['body']
            if spec.get('color') and not spec.get('skeletal_asset_root'):q=q/'colors'/spec['color']
            config=json.loads((q/'human.ao_config.json').read_text());config['semantic_id']=101+j
            own=out/'configs'/('actor_'+str(j)+'.ao_config.json');dump(own,config);spec['semantic_config_override']=str(own)
            add(world,spec);add(target,spec)
        for spec in plan.get('props',[]):
            prop=world.add_prop(spec)
            if spec.get('semantic_id'):prop['object'].semantic_id=int(spec['semantic_id'])
            if spec.get('semantic_id'):
                clone=target.add_prop(spec);clone['object'].semantic_id=int(spec['semantic_id'])
        selected=plan.get('preview_indices',[15,60,105,135]) if preview else range(N)
        dump(out/'RENDER_PROFILE.json',dict(renderer='native Habitat CPU Mesa',camera=plan['camera'],temporal_antialiasing=False,motion_blur=False,source_lighting=plan.get('source_lighting'),native_source_light_readback=[dict(vector=list(v.vector),color=list(v.color),model=str(v.model)) for v in world.sim.get_light_setup(world.source_light_key)],stage_geometry_and_textures_unchanged=True))
        dump(out/'NATIVE_LAYOUT.json',dict(plan_sha256=sha(path) if path else None,camera=plan['camera'],renderer='Habitat CPU Mesa, no NVIDIA device exposed',
            native_masks='full-scene plus separate empty-stage target-only articulated clones',source_props=plan.get('props',[])))
        for index in selected:
            image_file,row_file=frame_paths(out,index)
            if image_file.exists() and row_file.exists():continue
            assert not image_file.exists() and not row_file.exists(),'Preserve incomplete old frame'
            row=measured_row(world,index);measured_row(target,index)
            observation=world.sim.get_sensor_observations();pixels=np.asarray(observation['rgb'])[...,:3].copy();ids=np.asarray(observation['instance_ids'])
            visibility={}
            for j,actor in enumerate(target.actors):
                isolated=isolated_ids(target,actor.spec['id'])
                visibility[actor.spec['id']]=state_row(ids==101+j,isolated==101+j)
            for spec in plan.get('props',[]):
                if spec.get('semantic_id'):
                    isolated=isolated_ids(target,spec['id']);sid=int(spec['semantic_id'])
                    visibility[spec['id']]=state_row(ids==sid,isolated==sid)
            for actor in row['actors']:
                if 'root_position_m' not in actor:actor['root_position_m']=np.asarray(actor['native_root'])[:3,3].tolist()
            row['roots']={a['id']:a['root_position_m'] for a in row['actors']};row['visibility']=visibility
            human_mask=np.isin(ids,[101+j for j in range(len(world.actors))])
            candidates=[101+j for j,a in enumerate(world.actors) if a.spec['id'] in plan.get('candidate_ids',[])]
            for spec in plan.get('props',[]):
                if spec['id'] in plan.get('candidate_ids',[]) and spec.get('semantic_id'):candidates.append(spec['semantic_id'])
            for folder,mask in [('human_masks',human_mask),('masks',np.isin(ids,candidates))]:
                (out/folder).mkdir(exist_ok=True);mp=out/folder/f'{index:04d}.png';assert not mp.exists();Image.fromarray((mask*255).astype(np.uint8)).save(mp)
            row['camera']=plan['camera'];save_frame(out,index,pixels,row)
            print('HABITAT_SHOWCASE_FRAME',plan['id'],index,flush=True)
        dump(out/('PREVIEW_DONE.json' if preview else 'NATIVE_DONE.json'),dict(utc=utc(),scene=plan['id'],frames=list(selected),
            plan_sha256=sha(path) if path else None,source='actual native Habitat articulated skin rendering',visual_review='pending'))
    except BaseException:
        dump(out/'CAPTURE_EVENT.json',dict(utc=utc(),traceback=traceback.format_exc()));raise
    finally:
        if target is not None:target.close()
        if world is not None:world.close()

