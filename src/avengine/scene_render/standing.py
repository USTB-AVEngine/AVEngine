"""Standing people with posture correction (moved from the November re-render scripts).

Existing Standing_Idle clip, foot-pivot leveling, native articulated binding and two-bone
foot IK. Adds: a constant lower-spine correction that removes backward lean, planted feet
grounded on the measured stage floor (shoe vertices 2 mm above it), optional fixed knee
planes (stable_knee_poles) and small clock-driven idle motion (head gaze/nod, torso sway).
Motion receives geometric source points only; no sound schedule or waveform is loaded here.

Required spec keys: target_mouth_m (where the mouth should be, metres), original_yaw_deg,
phase_offset_s. Optional: posture_mode ('pelvis' or default spine), stable_knee_poles,
contact_reach_guard, motion_amplitude_scale, arm_clearance_world_m, body_clearance_offset_world_m,
pin_mouth_horizontal, stance_axis_target_abs_deg.
"""
import copy,json,math
from pathlib import Path
import numpy as np
from .habitat_actors import Actor,ry
from avengine.assets.roster_motion.pose import globals_at
from avengine.assets.roster_motion.contact import find_bone,two_bone,rotate_subtree,rotation_between
from avengine.assets.habitat_capture import _apply_root_with_habitat
from scipy.spatial.transform import Rotation
class StandingActor(Actor):
 def __init__(self,world,spec):
  super().__init__(world,spec)
  self.anim_frames=[];self.target=np.array(spec['target_mouth_m']);self.phase=float(spec['phase_offset_s']);self.foot_ids={side:find_bone(self.source,' '+side+' Foot') for side in ['L','R']};self.head_id=find_bone(self.source,' Head');self.spine_id=find_bone(self.source,' Spine2');self.neck_id=find_bone(self.source,' Neck')
  phase0=self.start+self.phase%self.duration;initial=globals_at(self.source,self.blob,self.clip,phase0);base={j:self.world@m for j,m in initial.items()}
  source0=globals_at(self.source,self.blob,self.clip,.033333333);original_rotation=ry(math.radians(spec['original_yaw_deg']))@np.diag([-1.,1.,-1.]);original_translation=self.target-original_rotation@source0[self.names[self.mouth_name]][:3,3];self.original_pelvis=original_rotation@source0[self.rootid][:3,3]+original_translation
  for i in range(150):
   t=i/15;g0=globals_at(self.source,self.blob,self.clip,self.start+(t+self.phase)%self.duration);g={j:self.world@m for j,m in g0.items()}
   # Slow clock-only gaze and small torso adjustment, with independent per-person phase.
   phase=self.phase*1.7;motion_scale=float(spec.get('motion_amplitude_scale',1.))
   front=g[self.names[self.mouth_name]][:3,3]-g[self.head_id][:3,3];front[1]=0;front/=np.linalg.norm(front);right=np.cross(front,[0,1,0]);right/=np.linalg.norm(right)
   turn=math.radians(2.0)*motion_scale*math.sin(2*math.pi*t/5.1+phase);sway=math.radians(.8)*motion_scale*math.sin(2*math.pi*t/3.7+phase+.4)
   rotate_subtree(self.source,g,self.spine_id,Rotation.from_rotvec(np.array([0.,1.,0.])*turn+right*sway).as_matrix())
   gaze=math.radians(8.)*motion_scale*math.sin(2*math.pi*t/6.3+phase+.7);nod=math.radians(2.)*motion_scale*math.sin(2*math.pi*t/4.1+phase+1.)
   rotate_subtree(self.source,g,self.neck_id,Rotation.from_rotvec(np.array([0.,1.,0.])*gaze+right*nod).as_matrix());self.anim_frames.append(g)
  # Additional torso measurement: pelvis-to-Spine2, rather than the head-to-foot skin axis.
  # Fit one constant lower-spine correction; idle motion remains original and clock-only.
  front=np.array([-math.sin(math.radians(spec['original_yaw_deg'])),0.,-math.cos(math.radians(spec['original_yaw_deg']))]);right=np.cross(front,[0.,1.,0.]);lower=self.rootid if spec.get('posture_mode')=='pelvis' else find_bone(self.source,' Spine')
  raw_frames=self.anim_frames
  def mean_torso(angle):
   vals=[]
   for raw in raw_frames:
    g=copy.deepcopy(raw);rotate_subtree(self.source,g,lower,Rotation.from_rotvec(right*angle).as_matrix());axis=g[self.spine_id][:3,3]-g[self.rootid][:3,3];vals.append(math.degrees(math.atan2(axis@front,axis[1])))
   return float(np.mean(vals))
  self.torso_before_mean_deg=mean_torso(0.)
  lo,hi=math.radians(-15),math.radians(15)
  for _ in range(18):
   mid=(lo+hi)/2
   if mean_torso(mid)>-1.25:lo=mid
   else:hi=mid
  self.torso_correction_deg=math.degrees((lo+hi)/2)
  for g in self.anim_frames:
   rotate_subtree(self.source,g,lower,Rotation.from_rotvec(right*(lo+hi)/2).as_matrix())
   for side,offset in spec.get('arm_clearance_world_m',{}).items():
    upper=find_bone(self.source,' '+side+' UpperArm');fore=find_bone(self.source,' '+side+' Forearm');hand=find_bone(self.source,' '+side+' Hand');target=g[hand][:3,3]+np.array(offset);relative=g[fore][:3,:3].T@g[hand][:3,:3]
    two_bone(self.source,g,upper,fore,hand,target,g[hand][:3,:3]);desired=g[fore][:3,:3]@relative;rotate_subtree(self.source,g,hand,desired@g[hand][:3,:3].T)
  mouth_mean=np.mean([g[self.names[self.mouth_name]][:3,3] for g in self.anim_frames],axis=0);self.root_shift=self.target-mouth_mean;self.root_shift[1]-=.012
  for g in self.anim_frames:
   for m in g.values():m[:3,3]+=self.root_shift
  # Small physical wall clearance, checked against the unchanged original mouth point.
  clearance=np.array(spec.get('body_clearance_offset_world_m',[0.,0.,0.]),float)
  assert np.linalg.norm(clearance)<=.03,'Body clearance offset exceeds 3 cm'
  for g in self.anim_frames:
   for matrix in g.values():matrix[:3,3]+=clearance
  # Optional geometric mouth stabilization; it receives no sound/event clock.
  # The same tiny root counter-shift accompanies independent idle/head rotation.
  if spec.get('pin_mouth_horizontal',False):
   for g in self.anim_frames:
    delta=self.target-g[self.names[self.mouth_name]][:3,3];delta[1]=0.
    assert np.linalg.norm(delta)<=.06,'Mouth horizontal correction exceeds 6 cm'
    for matrix in g.values():matrix[:3,3]+=delta
  # Plant both feet at their phase-zero horizontal positions; use actual native shoe readback.
  self.knee_pole={}
  for side,j in self.foot_ids.items():
   toe=find_bone(self.source,' '+side+' Toe0');hint=self.anim_frames[0][toe][:3,3]-self.anim_frames[0][j][:3,3];hint[1]=0.;self.knee_pole[side]=hint/np.linalg.norm(hint)
  self.anchor={side:self.anim_frames[0][j].copy() for side,j in self.foot_ids.items()};self.ready=True;self.apply(0);v=self.vertices();feet=[self.anchor[s][:3,3] for s in ['L','R']]
  low=v[:,1]<min(x[1] for x in feet)+.14;dist=np.stack([np.linalg.norm(v[:,[0,2]]-p[[0,2]],axis=1) for p in feet],axis=1);side_index=np.argmin(dist,axis=1);self.shoe_indices={};self.shoe_floor={}
  for j,side in enumerate(['L','R']):
   ids=np.flatnonzero(low&(side_index==j)&(dist[:,j]<.30));assert len(ids)>20
   self.shoe_indices[side]=ids;foot=self.anchor[side][:3,3];lowest=v[ids[np.argmin(v[ids,1])]];floor=world.floor(lowest);self.shoe_floor[side]=floor;self.anchor[side][1,3]+=floor+.002-float(v[ids,1].min())
  # Keep the whole-body axis as well as the torso within its original gate.
  # Reposition the planted stance, then ground actual shoe vertices; mouth calibration stays fixed.
  axes=[]
  for frame in range(150):
   self.apply(frame);v=self.vertices();nf=np.median(v[v[:,1]<v[:,1].min()+.08],axis=0);nh=np.median(v[v[:,1]>v[:,1].max()-.15],axis=0);axes.append(nh-nf)
  axes=np.array(axes);mean_angle=math.degrees(math.atan2(float(np.mean(axes@front)),float(np.mean(axes[:,1]))));self.stance_shift_m=np.zeros(3)
  if abs(mean_angle)>1.9:
   target_abs=float(spec.get('stance_axis_target_abs_deg',1.));assert .5<=target_abs<=1.8;desired=target_abs if mean_angle>0 else -target_abs;offset=float(np.mean(axes@front-math.tan(math.radians(desired))*axes[:,1]));assert abs(offset)<=.08,'Required stance correction exceeds 8 cm'
   self.stance_shift_m=front*offset
   for anchor in self.anchor.values():anchor[:3,3]+=self.stance_shift_m
  for _ in range(3):
   self.apply(0);v=self.vertices()
   for side,ids in self.shoe_indices.items():
    lowest=v[ids[np.argmin(v[ids,1])]];floor=world.floor(lowest);self.shoe_floor[side]=floor;self.anchor[side][1,3]+=floor+.002-float(lowest[1])
  self.original_reference_tilt_deg=self.before_tilt
  self.motion_ready=True
 def apply(self,index):
  if not getattr(self,'ready',False):return super().apply(index)
  g=copy.deepcopy(self.anim_frames[index]);pelvis_lowering=0.
  if self.spec.get('contact_reach_guard',False):
   # Same leg-reach constraint used by the existing FootPlant contact adapter.
   # Lower the native root only when a planted ankle lies beyond an extended leg.
   for side,anchor in self.anchor.items():
    hip=g[find_bone(self.source,' '+side+' Thigh')][:3,3];knee=g[find_bone(self.source,' '+side+' Calf')][:3,3];foot=g[self.foot_ids[side]][:3,3];length=np.linalg.norm(knee-hip)+np.linalg.norm(foot-knee)-.003;horizontal=np.linalg.norm((hip-anchor[:3,3])[[0,2]]);assert horizontal<length
    allowed=anchor[1,3]+math.sqrt(max(0.,length*length-horizontal*horizontal));pelvis_lowering=max(pelvis_lowering,float(hip[1]-allowed))
   assert pelvis_lowering<=.05,'Required pelvis contact lowering exceeds 5 cm'
   for matrix in g.values():matrix[1,3]-=pelvis_lowering
  for side,anchor in self.anchor.items():
   if self.spec.get('stable_knee_poles',False):
    hip=find_bone(self.source,' '+side+' Thigh');knee=find_bone(self.source,' '+side+' Calf');axis=anchor[:3,3]-g[hip][:3,3];axis/=np.linalg.norm(axis);hint=self.knee_pole[side]-axis*(self.knee_pole[side]@axis);hint/=np.linalg.norm(hint);bend=g[knee][:3,3]-g[hip][:3,3];bend-=axis*(bend@axis)
    if np.linalg.norm(bend)<1e-7:
     rotate_subtree(self.source,g,hip,Rotation.from_rotvec(np.cross(axis,hint)*1e-4).as_matrix());bend=g[knee][:3,3]-g[hip][:3,3];bend-=axis*(bend@axis)
    rotate_subtree(self.source,g,hip,rotation_between(bend,hint))
   two_bone(self.source,g,find_bone(self.source,' '+side+' Thigh'),find_bone(self.source,' '+side+' Calf'),self.foot_ids[side],anchor[:3,3],anchor[:3,:3])
   if self.spec.get('stable_knee_poles',False):
    # Enforce the same fixed anatomical knee plane after the ankle solve,
    # rotating only about the solved hip-to-ankle axis so the ankle stays fixed.
    hip=find_bone(self.source,' '+side+' Thigh');knee=find_bone(self.source,' '+side+' Calf');axis=anchor[:3,3]-g[hip][:3,3];axis/=np.linalg.norm(axis);hint=self.knee_pole[side]-axis*(self.knee_pole[side]@axis);hint/=np.linalg.norm(hint);bend=g[knee][:3,3]-g[hip][:3,3];bend-=axis*(bend@axis)
    if np.linalg.norm(bend)>1e-9:
     bend/=np.linalg.norm(bend);angle=math.atan2(float(axis@np.cross(bend,hint)),float(bend@hint));rotate_subtree(self.source,g,hip,Rotation.from_rotvec(axis*angle).as_matrix());foot=self.foot_ids[side];rotate_subtree(self.source,g,foot,anchor[:3,:3]@g[foot][:3,:3].T)
  translations=[];quats=[]
  for name in self.order:
   j=self.names[name];local=np.linalg.inv(g[self.parents[j]])@g[j];translations.append(local[:3,3]);quats.append(Rotation.from_matrix(local[:3,:3]).as_quat())
  rest=self.motion['rest_translations_m'];assert np.max(np.abs(np.array(translations)-rest))<2e-5
  quats=np.array(quats);quats/=np.linalg.norm(quats,axis=1,keepdims=True);quats[quats[:,3]<0]*=-1;self.obj.joint_positions=np.array(self.binding.map_pose(rest,quats));_apply_root_with_habitat(self.obj,g[self.rootid],qt=self.w.qt,mn=self.w.mn)
  bones={n:np.asarray(self.obj.root_scene_node.absolute_transformation() if n==self.root_name else self.obj.get_link_scene_node(self.links[n]).absolute_transformation(),float)[:3,3] for n in self.skin_names}
  error=max(float(np.linalg.norm(bones[n]-g[self.names[n]][:3,3])) for n in bones);assert error<.002
  self.last_g=g
  return dict(pelvis_contact_lowering_m=pelvis_lowering,native_root_transform_m=np.asarray(self.obj.root_scene_node.absolute_transformation(),float).tolist(),id=self.spec['id'],body=self.spec['body'],color=self.spec['color'],mouth=bones[self.mouth_name].tolist(),root_position_m=g[self.rootid][:3,3].tolist(),native_bones_m={n:v.tolist() for n,v in bones.items()},native_fk_max_error_m=error,animation='Standing_Idle',source_phase_s=self.start+(index/15+self.phase)%self.duration,phase_offset_s=self.phase)
