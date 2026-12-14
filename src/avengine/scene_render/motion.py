"""Baked skeletal motion (Rocketbox clips + foot-plant IK) for the optional baked_motion mode. Moved from the showcase."""
import copy,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .common import P,FPS,N,dump,sha
from avengine.assets.roster_motion.io import read_glb
from avengine.assets.roster_motion.pose import globals_at,animation_times,pose
from avengine.assets.roster_motion.contact import FootPlant,find_bone,two_bone,rotate_subtree
def normalized(x):
    x=np.asarray(x,float);return x/np.linalg.norm(x)
def yaw(a):return Rotation.from_rotvec([0,a,0]).as_matrix()
def level(axis):
    a=normalized(axis);v=np.cross(a,[0.,1.,0.]);K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+K+K@K/(1+a[1])
class Floor:
    def __init__(self,y):self.y=float(y)
    def __call__(self,p):return self.y
    def many(self,points):return np.full(len(points),self.y)
class Motion:
    def __init__(self,spec):
        self.spec=spec;q=P/'skeletal_native'/spec['body'];ref=json.loads((q/'pose_reference.json').read_text())
        self.d,self.b=read_glb(ref['source']);self.names={n['name']:i for i,n in enumerate(self.d['nodes']) if 'name' in n}
        self.parents={j:i for i,n in enumerate(self.d['nodes']) for j in n.get('children',[])}
        self.node_order=[]
        def visit(i):
            self.node_order.append(i)
            for j in self.d['nodes'][i].get('children',[]):visit(j)
        for i in self.d['scenes'][self.d.get('scene',0)]['nodes']:visit(i)
        standing=next(a for a in self.d['animations'] if a['name']=='Standing_Idle')
        self.idle=next(a for a in self.d['animations'] if a['name']==('Sitting_Idle' if spec.get('action')=='sit' else 'Standing_Idle'))
        self.calibration=globals_at(self.d,self.b,standing,.033333333)
        self.foot=np.asarray(ref['foot_m']);self.lev=level(np.asarray(ref['head_m'])-self.foot)
        self.source_path=ref['source'];self.mouth=find_bone(self.d,' MUpperLip');self.head=find_bone(self.d,' Head')
        self.pelvis=find_bone(self.d,' Pelvis');self.floor=Floor(spec['position'][1])
        self.frames=[];self.receipts=[];self.gait=None
        start=np.asarray(spec['position'],float);end=np.asarray(spec.get('end_position',start),float)
        delta=end-start;delta[1]=0;length=float(np.linalg.norm(delta))
        self.length=length
        if length:
            direction=delta/length;walk_yaw=math.atan2(-direction[0],-direction[2])
            self.begin=int(round(spec.get('move_start_s',.5)*FPS));self.end=int(round(spec.get('move_end_s',5.1)*FPS))
            assert 0<=self.begin<self.end<N
            times=np.arange(self.end-self.begin+1)/FPS
            positions=np.linspace(start,end,len(times))
            clip=next(a for a in self.d['animations'] if a['name']=='Walking');ts=animation_times(self.d,self.b,clip)
            speed=length/(times[-1]-times[0]);assert .45<=speed<=1.7,'Walking speed outside authored household range'
            self.gait=FootPlant(self.d,self.b,clip,times,positions,np.full(len(times),walk_yaw),
                speed/.85,float(ts.min()),float(ts.max()-ts.min()),self.floor,emitter_bone=self.d['nodes'][self.mouth]['name'])
            facing=direction
        else:
            self.begin=self.end=-1
            facing=np.asarray(spec.get('face_target',start+[0,1,-1]))-start;facing[1]=0
        g0=self.calibration;front=self.lev@(g0[self.mouth][:3,3]-g0[self.head][:3,3])
        idle_yaw=math.atan2(facing[0],facing[2])-math.atan2(front[0],front[2])
        idle_rot=yaw(idle_yaw)@self.lev
        parts,_=pose(self.d,self.b,self.idle,.033333333,canonical_flip=False,ground=False)
        verts=np.concatenate([p['positions'] for p in parts]);lift=-float(((verts-self.foot)@self.lev.T)[:,1].min())
        sit0=globals_at(self.d,self.b,self.idle,.033333333)
        duration=float(animation_times(self.d,self.b,self.idle).max()-animation_times(self.d,self.b,self.idle).min())
        for index in range(N):
            t=index/FPS;anchor=start if index<=self.begin or not length else end
            if length and self.begin<=index<=self.end:
                raw,_,receipt=self.gait.frame(index-self.begin)
                world=np.eye(4);world[:3,:3]=yaw(receipt['yaw_rad'])@np.diag([-1.,1.,-1.]);world[:3,3]=receipt['world_root_m']
                g={j:world@m for j,m in raw.items()}
                receipt=dict(receipt,locomotion=True,phase='walking',frame_index=index)
            else:
                phase=.033333333+(t+spec.get('phase_offset_s',0))%duration
                raw=globals_at(self.d,self.b,self.idle,phase)
                world=np.eye(4);world[:3,:3]=idle_rot;world[:3,3]=anchor-idle_rot@self.foot+[0,lift,0]
                if spec.get('action')=='sit' and spec.get('seat_center'):
                    world[[0,2],3]=np.asarray(spec['seat_center'])[[0,2]]-(idle_rot@sit0[self.pelvis][:3,3])[[0,2]]
                g={j:world@m for j,m in raw.items()}
                receipt=dict(frame_index=index,locomotion=False,phase='idle',source_phase_s=phase,
                    world_root_m=anchor.tolist(),feet={},time_s=t)
            if spec.get('lively'):
                self.animate_upper_body(g,t,spec)
            if spec.get('carry_speaker'):
                head=g[self.head][:3,3];front=g[self.mouth][:3,3]-head;front[1]=0;front=normalized(front)
                right=normalized(np.cross(front,[0.,1.,0.]));chest=find_bone(self.d,' Spine2')
                for side,sign in [('L',-1),('R',1)]:
                    upper=find_bone(self.d,' '+side+' UpperArm');fore=find_bone(self.d,' '+side+' Forearm');hand=find_bone(self.d,' '+side+' Hand')
                    target=g[chest][:3,3]+front*.28+[0,-.22,0]+right*(sign*.115)
                    two_bone(self.d,g,upper,fore,hand,target,g[hand][:3,:3])
            self.frames.append(g);self.receipts.append(receipt)
        # Blend local joint rotations at idle/walk boundaries; no linear vertex morph.
        # Motion questions exclude these short transitions. Readback/foot QA records them.
        if length:
            for start_frame,end_frame,which in [(self.begin-3,self.begin+3,'start'),(self.end-3,self.end+3,'stop')]:
                a=max(0,start_frame);b=min(N-1,end_frame)
                left=copy.deepcopy(self.frames[a]);right=copy.deepcopy(self.frames[b])
                for i in range(a,b+1):
                    u=(i-a)/max(1,b-a);u=u*u*(3-2*u);g={}
                    for node in self.node_order:
                        parent=self.parents.get(node)
                        l=np.linalg.inv(left[parent])@left[node] if parent in left else left[node]
                        r=np.linalg.inv(right[parent])@right[node] if parent in right else right[node]
                        rotation=Slerp([0.,1.],Rotation.from_matrix(np.stack([l[:3,:3],r[:3,:3]])))([u]).as_matrix()[0]
                        m=np.eye(4);m[:3,:3]=rotation;m[:3,3]=(1-u)*l[:3,3]+u*r[:3,3]
                        g[node]=g[parent]@m if parent in g else m
                    self.frames[i]=g;self.receipts[i]['transition']=True
        self.summaries=[]
        for i,g in enumerate(self.frames):
            parts,_=pose(self.d,self.b,None,0,globals_override=g,canonical_flip=False,ground=False)
            verts=np.concatenate([p['positions'] for p in parts]);lowest=float(verts[:,1].min())
            if self.receipts[i].get('transition') and lowest<self.floor.y:
                shift=self.floor.y-lowest
                for m in g.values():m[1,3]+=shift
                verts[:,1]+=shift
            summary=dict(frame_index=i,root_position_m=g[self.pelvis][:3,3].tolist(),mouth_m=g[self.mouth][:3,3].tolist(),
                sole_y_m=float(verts[:,1].min()),floor_y_m=self.floor.y,locomotion=self.receipts[i]['locomotion'],
                transition=bool(self.receipts[i].get('transition')),vertices_bounds=[verts.min(0).tolist(),verts.max(0).tolist()])
            self.summaries.append(summary)
    def animate_upper_body(self,g,t,spec):
        phase=float(spec.get('phase_offset_s',0))*1.7
        front=g[self.mouth][:3,3]-g[self.head][:3,3];front[1]=0;front=normalized(front)
        right=normalized(np.cross(front,[0.,1.,0.]));up=np.array([0.,1.,0.])
        spine=find_bone(self.d,' Spine2');neck=find_bone(self.d,' Neck')
        # Clock-only, independent of event schedule and audio routing in every version.
        turn=math.radians(5.5)*math.sin(2*math.pi*t/5.1+phase)
        sway=math.radians(3.5)*math.sin(2*math.pi*t/3.7+phase+.4)
        rotate_subtree(self.d,g,spine,Rotation.from_rotvec(up*turn+right*sway).as_matrix())
        nod=math.radians(4.)*math.sin(2*math.pi*t/3.1+phase+1.)
        gaze=math.radians(8.)*math.sin(2*math.pi*t/6.3+phase+.7)
        rotate_subtree(self.d,g,neck,Rotation.from_rotvec(up*gaze+right*nod).as_matrix())
        if spec.get('carry_speaker') or (self.gait is not None and self.begin<=round(t*FPS)<=self.end):return
        chest=g[spine][:3,3]
        for side,sign in [('L',-1),('R',1)]:
            upper=find_bone(self.d,' '+side+' UpperArm');fore=find_bone(self.d,' '+side+' Forearm');hand=find_bone(self.d,' '+side+' Hand')
            wave=.5+.5*math.sin(2*math.pi*t/(4.7 if side=='L' else 5.9)+phase+sign*1.1)
            down=.28-.12*wave if side=='L' else .36-.10*wave
            if spec.get('action')=='sit':down+=.10
            target=chest+front*(.18+.055*wave)+right*(sign*(.24+.035*math.sin(2*math.pi*t/3.8+phase))) - up*down
            relative=g[fore][:3,:3].T@g[hand][:3,:3]
            two_bone(self.d,g,upper,fore,hand,target,g[hand][:3,:3])
            desired=g[fore][:3,:3]@relative
            rotate_subtree(self.d,g,hand,desired@g[hand][:3,:3].T)
    def save(self,out):
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        dump(out/'MOTION.json',dict(source=self.source_path,source_sha256=sha(self.source_path),body=self.spec['body'],
            path_length_m=self.length,frame_count=N,fps=FPS,summaries=self.summaries,receipts=self.receipts,
            method='existing Rocketbox source clips; existing FootPlant contact IK; local skeletal rotation blends; native skin rendering required'))
        np.savez_compressed(out/'world_poses.npz',nodes=np.array(self.node_order),
            world_poses=np.array([[g[j] for j in self.node_order] for g in self.frames]))
class CachedMotion:
    def __init__(self,root):
        root=Path(root);metadata=json.loads((root/'MOTION.json').read_text());data=np.load(root/'world_poses.npz')
        self.source_path=metadata['source'];self.d,self.b=read_glb(self.source_path)
        self.names={n['name']:i for i,n in enumerate(self.d['nodes']) if 'name' in n}
        idle=next(a for a in self.d['animations'] if a['name']=='Standing_Idle')
        self.calibration=globals_at(self.d,self.b,idle,.033333333)
        nodes=data['nodes'].tolist();self.frames=[dict(zip(nodes,frame)) for frame in data['world_poses']]
        self.receipts=metadata['receipts'];self.summaries=metadata['summaries'];self.length=metadata['path_length_m']
