"""Animate the actual UE skeletal skin with source bone poses and native readbacks."""
import copy,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .common import P
from .motion import Motion
from .ue_human import Human,field,value,xyz,scene,ue,rotator
def matrix(transform):
    transform=value(transform);r=field(transform,'rotation');t=xyz(field(transform,'translation'))
    q=np.array([float(field(r,k)) for k in ('x','y','z','w')]);R=Rotation.from_quat(q).as_matrix()
    try:s=xyz(field(transform,'scale3d'))
    except StopIteration:s=np.ones(3)
    m=np.eye(4);m[:3,:3]=R@np.diag(s);m[:3,3]=t;return m
def transform(m):
    s=np.linalg.norm(m[:3,:3],axis=0);r=m[:3,:3]/s
    assert np.linalg.det(r)>.999,'UE target rotation contains a reflection'
    q=Rotation.from_matrix(r).as_quat()
    return dict(Translation=dict(zip(('X','Y','Z'),map(float,m[:3,3]))),
        Rotation=dict(zip(('X','Y','Z','W'),map(float,q))),Scale3D=dict(zip(('X','Y','Z'),map(float,s))))
def key(name):return name.replace('-',' ').replace('_',' ')
class PoseableHuman:
    def __init__(self,game,spec,motion):
        self.game=game;self.spec=spec;self.motion=motion
        calibration_spec=copy.deepcopy(spec);calibration_spec.update(action='idle',phase_offset_s=0.)
        self.original=Human(game,calibration_spec);self.actor=self.original.actor
        self.comp=None;self.index=None
    def calibrate(self):
        g=self.motion.calibration;lookup={key(n):i for n,i in self.motion.names.items()}
        self.names=self.original.names
        self.head=next(n for n in self.names if n.endswith('Head'))
        self.mouth=next(n for n in self.names if n.endswith('MUpperLip'))
        self.mapping={n:lookup[key(n)] for n in self.names if key(n) in lookup}
        assert len(self.mapping)>=len(self.names)*.95,'Unmapped UE skeleton bones'
        observed={n:matrix(self.original.comp.GetBoneTransform(InBoneName=n,TransformSpace='RTS_World',as_dict=True)) for n in self.mapping}
        chosen=[n for n in self.mapping if any(key(n).endswith(s) for s in ('Head','L Hand','R Hand','L Foot','R Foot','Pelvis','L Clavicle','R Clavicle'))]
        a=np.array([g[self.mapping[n]][:3,3] for n in chosen]);b=np.array([observed[n][:3,3] for n in chosen])
        fit=np.linalg.lstsq(np.c_[a,np.ones(len(a))],b,rcond=None)[0];U,s,Vt=np.linalg.svd(fit[:3].T)
        M=100*(U@Vt);t=b.mean(0)-M@a.mean(0)
        residual=float(np.max(np.linalg.norm(a@M.T+t-b,axis=1)))
        if residual>=1.:
            import tempfile;from .common import dump,utc;W=Path(tempfile.gettempdir())
            dump(W/'evidence'/('CALIBRATION_FAILURE_'+str(self.spec['id'])+'_'+str(__import__('os').getpid())+'.json'),
                dict(utc=utc(),names=chosen,source_positions=a.tolist(),native_positions_cm=b.tolist(),
                    residual_cm=residual,singular_values=s.tolist(),source_animation_clock=self.original.comp.GetPosition()))
        assert residual<1.,'Source/UE skeleton fit exceeds 1 cm: '+str(residual)
        A=np.eye(4);A[:3,:3]=M;A[:3,3]=t
        self.bridge={n:np.linalg.inv(g[j])@np.linalg.inv(A)@observed[n] for n,j in self.mapping.items()}
        self.U=np.eye(4);self.U[:3,:3]=100*np.array([[1,0,0],[0,0,1],[0,1,0]])
        klass=self.game.unreal_service.load_class(uclass='UActorComponent',name='/Script/Engine.PoseableMeshComponent')
        identity=dict(Rotation=dict(X=0.,Y=0.,Z=0.,W=1.),Translation=dict(X=0.,Y=0.,Z=0.),Scale3D=dict(X=1.,Y=1.,Z=1.))
        self.comp=self.actor.AddComponentByClass(Class=klass,bManualAttachment=False,RelativeTransform=identity,
            bDeferredFinish=False,as_unreal_object=True)
        mesh=self.game.unreal_service.load_object(uclass='USkeletalMesh',name=f"/Game/V7RosterMotionV3/{self.spec['body']}/final_ue_root.final_ue_root")
        self.comp.SetSkinnedAssetAndUpdate(NewMesh=mesh,bReinitPose=True)
        self.comp.SetMobility(NewMobility='Movable');self.comp.SetCastShadow(NewCastShadow=True)
        self.comp.SetComponentTickEnabled(bEnabled=True)
        self.correction=dict(method='source-world bone transforms, calibrated per-bone importer basis, true UE PoseableMesh skeletal skin',
            native_source_calibration_max_cm=residual,bone_count=len(self.mapping),native_scale_singular_values=s.tolist(),
            source_motion='Rocketbox Walking/Standing_Idle with existing FootPlant IK')
    def activate(self):
        self.comp.CopyPoseFromSkeletalComponent(InComponentToCopy=self.original.comp)
        self.original.comp.SetVisibility(bNewVisibility=False,bPropagateToChildren=False)
        self.original.comp.SetCastShadow(NewCastShadow=False)
        self.comp.SetVisibility(bNewVisibility=True,bPropagateToChildren=False)
    def sample(self,index):
        self.index=index;g=self.motion.frames[index];self.target={}
        anchor=self.motion.receipts[index]['world_root_m']
        self.actor.K2_SetActorLocation(NewLocation=dict(zip(('X','Y','Z'),map(float,ue(anchor)))),bSweep=False,bTeleport=True)
        for name in self.names:
            if name not in self.mapping:continue
            m=self.U@g[self.mapping[name]]@self.bridge[name];self.target[name]=m
            scales=np.linalg.norm(m[:3,:3],axis=0)
            if index==0 and not self.target.get('_first_written'):
                print('POSEABLE_FIRST_BONE',name,'location',flush=True)
            self.comp.SetBoneLocationByName(BoneName=name,InLocation=dict(zip(('X','Y','Z'),map(float,m[:3,3]))),BoneSpace='WorldSpace')
            self.comp.SetBoneRotationByName(BoneName=name,InRotation=rotator(m[:3,:3]/scales),BoneSpace='WorldSpace')
            self.comp.SetBoneScaleByName(BoneName=name,InScale3D=dict(zip(('X','Y','Z'),map(float,scales))),BoneSpace='WorldSpace')
            if index==0 and not self.target.get('_first_written'):
                print('POSEABLE_FIRST_BONE',name,'written',flush=True)
                self.target['_first_written']=True
    def bone(self,name):
        return xyz(self.comp.GetBoneLocationByName(BoneName=name,BoneSpace='WorldSpace',as_dict=True))
    def row(self):
        required=[n for n in self.mapping if any(key(n).endswith(s) for s in ('Head','Neck','Spine2','MUpperLip','Pelvis',
            'L Foot','R Foot','L Hand','R Hand','L UpperArm','R UpperArm','L Forearm','R Forearm','L Thigh','R Thigh','L Calf','R Calf','L Toe0','R Toe0'))]
        actual={n:self.bone(n) for n in required}
        error=max(float(np.linalg.norm(actual[n]-self.target[n][:3,3]))/100 for n in required)
        assert error<.002,'Poseable native skeletal FK error exceeds 2 mm'
        mouth=next(n for n in self.names if n.endswith('MUpperLip'));head=next(n for n in self.names if n.endswith('Head'))
        pelvis=next(n for n in self.names if key(n).endswith('Pelvis'))
        return dict(id=self.spec['id'],body=self.spec['body'],action='source_bone_animation',
            mouth=scene(actual[mouth]).tolist(),head=scene(actual[head]).tolist(),root_position_m=scene(actual[pelvis]).tolist(),
            native_root_transform=self.actor.GetTransform(as_dict=True),locomotion_anchor_m=list(self.motion.receipts[self.index]['world_root_m']),
            native_bones_m={n:scene(v).tolist() for n,v in actual.items()},native_fk_max_error_m=error,
            source_frame=self.index,motion=self.motion.receipts[self.index],source_skin=self.motion.summaries[self.index],
            correction=self.correction,actual_ue_component='UPoseableMeshComponent')
