"""Unreal human wrapper variant that reads the November pose references. Moved from the showcase."""
import sys,json,math,itertools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .common import P
from .config import PATHS
from avengine.assets.roster_motion.io import read_glb
from avengine.assets.roster_motion.pose import globals_at,pose
def value(x):
    return x.get('ReturnValue', x) if isinstance(x, dict) else x

def field(x, name):
    x = value(x)
    return next((v for (k, v) in x.items() if k.lower() == name.lower()))

def xyz(x):
    return np.array([float(field(x, k)) for k in ('x', 'y', 'z')])

def ue(p):
    return np.asarray(p)[[0, 2, 1]] * 100

def scene(p):
    return np.asarray(p)[[0, 2, 1]] / 100

def level(a):
    a = a / np.linalg.norm(a)
    v = np.cross(a, [0.0, 1.0, 0.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + a[1])

def rotator(R):
    return {'Yaw': math.degrees(math.atan2(R[1, 0], R[0, 0])), 'Pitch': math.degrees(math.asin(np.clip(R[2, 0], -1, 1))), 'Roll': math.degrees(math.atan2(-R[2, 1], R[2, 2]))}

def set_actor(actor, p, R):
    actor.K2_SetActorLocationAndRotation(NewLocation=dict(zip(('X', 'Y', 'Z'), map(float, p))), NewRotation=rotator(R), bSweep=False, bTeleport=True)

class Human:

    def __init__(self, game, spec):
        self.spec = spec
        self.game = game
        self.actor = game.unreal_service.spawn_actor(uclass='ASkeletalMeshActor', spawn_parameters={'SpawnCollisionHandlingOverride': 'AlwaysSpawn'})
        self.actor.SetActorEnableCollision(bNewActorEnableCollision=False)
        cs = game.unreal_service.get_components_by_class(actor=self.actor, uclass='USkeletalMeshComponent')
        self.comp = list(cs.values())[0] if isinstance(cs, dict) else list(cs)[0]
        self.comp.SetMobility(NewMobility='Movable')
        self.comp.SetComponentTickEnabled(bEnabled=True)
        body = spec['body']
        mesh = game.unreal_service.load_object(uclass='USkeletalMesh', name=f'/Game/V7RosterMotionV3/{body}/final_ue_root.final_ue_root')
        self.comp.SetSkeletalMeshAsset(NewMesh=mesh)
        self.comp.SetCastShadow(NewCastShadow=True)
        self.clip = 'Sitting_Idle' if spec.get('action') == 'sit' else 'Standing_Idle'
        self.animation = game.unreal_service.load_object(uclass='UAnimationAsset', name=f'/Game/V7RosterMotionV3/{body}/{self.clip}.{self.clip}')
        game.unreal_service.add_object_to_root(uobject=self.animation)
        self.duration = float(self.animation.GetPlayLength())
        self.comp.PlayAnimation(NewAnimToPlay=self.animation, bLooping=True)
        self.comp.Stop()
        self.comp.SetPosition(InPos=0.033333333, bFireNotifies=False)
        set_actor(self.actor, ue(spec['position']), np.eye(3))
        self.names = [str(self.comp.GetBoneName(BoneIndex=i)) for i in range(int(self.comp.GetNumBones()))]
        self.by_normalized = {n.replace('-', ' ').replace('_', ' '): n for n in self.names}
        self.mouth = next((n for n in self.names if n.endswith('MUpperLip')))
        self.head = next((n for n in self.names if n.endswith('Head')))
        self.correction = None

    def bone(self, name):
        return xyz(field(self.comp.GetBoneTransform(InBoneName=name, TransformSpace='RTS_World', as_dict=True), 'translation'))

    def face_target(self):
        actual = self.bone(self.mouth) - self.bone(self.head)
        target = ue(self.spec.get('face_target', [self.spec['position'][0] + 1, 1.4, self.spec['position'][2]])) - ue(self.spec['position'])
        angle = math.atan2(target[1], target[0]) - math.atan2(actual[1], actual[0])
        set_actor(self.actor, ue(self.spec['position']), Rotation.from_rotvec([0, 0, angle]).as_matrix())

    def straighten(self):
        q = Path(PATHS['ue_pose_references']) / self.spec['body']
        ref = json.loads((q / 'pose_reference.json').read_text())
        (d, b) = read_glb(ref['source'])
        action = next((a for a in d['animations'] if a['name'] == self.clip))
        g = globals_at(d, b, action, 0.033333333)
        source_names = {n['name'].replace('-', ' ').replace('_', ' '): i for (i, n) in enumerate(d['nodes']) if 'name' in n}
        keys = [k for k in self.by_normalized if k in source_names and any((k.endswith(s) for s in ('Head', 'L Hand', 'R Hand', 'L Foot', 'R Foot', 'Pelvis', 'L Clavicle', 'R Clavicle')))]
        a = np.array([g[source_names[k]][:3, 3] for k in keys])
        observed = np.array([self.bone(self.by_normalized[k]) for k in keys])
        fit = np.linalg.lstsq(np.c_[a, np.ones(len(a))], observed, rcond=None)[0]
        M = fit[:3].T
        t = fit[3]
        (U, s, Vt) = np.linalg.svd(M)
        M = 100 * (U @ Vt)
        t = observed.mean(0) - M @ a.mean(0)
        residual = float(np.max(np.linalg.norm(a @ M.T + t - observed, axis=1)))
        if residual > 1.0:
            raise ValueError('Native/source anatomical basis residual exceeds 1 cm: ' + str(residual))
        lev = level(np.array(ref['head_m']) - ref['foot_m'])
        L = M @ lev @ np.linalg.inv(M)
        (parts, _) = pose(d, b, action, 0.033333333, canonical_flip=False, ground=False)
        verts = np.concatenate([p['positions'] for p in parts])
        foot = M @ np.asarray(ref['foot_m']) + t
        ground = self.spec['position'][1] * 100
        corrected = (verts @ M.T + t - foot) @ L.T + foot
        lift = ground - float(corrected[:, 2].min())
        actor_t = value(self.actor.GetTransform(as_dict=True))
        rotation = field(actor_t, 'rotation')
        R = Rotation.from_quat([field(rotation, k) for k in ('x', 'y', 'z', 'w')]).as_matrix()
        location = xyz(field(actor_t, 'translation'))
        newp = foot + L @ (location - foot) + [0, 0, lift]
        set_actor(self.actor, newp, L @ R)
        self.correction = {'source_body_tilt_deg': float(np.degrees(np.arccos((np.asarray(ref['head_m']) - ref['foot_m'])[1] / np.linalg.norm(np.asarray(ref['head_m']) - ref['foot_m'])))), 'source_to_native_bone_fit_max_cm': residual, 'source_to_native_scale_singular_values': s.tolist(), 'pivot_native_ue_cm': foot.tolist(), 'floor_lift_cm': lift, 'actor_position_ue_cm': newp.tolist(), 'method': 'original standing vertex axis leveled about its foot median, composed onto measured UE anatomical basis; lowest sampled source shoe placed on target floor'}

    def sample(self, index):
        t = (0.033333333 + index / 15 + self.spec.get('phase_offset_s', 0)) % self.duration
        self.comp.Stop()
        self.comp.SetPosition(InPos=t, bFireNotifies=False)
        observed = float(self.comp.GetPosition())
        if abs(observed - t) > 0.0001:
            raise ValueError('Native UE animation clock mismatch')

    def row(self):
        rec={'id': self.spec['id'], 'body': self.spec['body'], 'action': self.clip, 'mouth': scene(self.bone(self.mouth)).tolist(), 'head': scene(self.bone(self.head)).tolist(), 'native_animation_position_s': float(self.comp.GetPosition()), 'correction': self.correction,'native_root_transform':self.actor.GetTransform(as_dict=True)}
        try:
            rec['native_local_pose_snapshot']=self.comp.SnapshotPose(Snapshot={},as_dict=True)
        except Exception as error:
            rec['native_pose_snapshot_error']=str(error)
            rec['native_key_bone_transforms']={n:self.comp.GetBoneTransform(InBoneName=n,TransformSpace='RTS_World',as_dict=True) for n in self.names if any(n.endswith(s) for s in ('Head','Neck','Pelvis','L Foot','R Foot','L Hand','R Hand','L Clavicle','R Clavicle','L Calf','R Calf'))}
        return rec
