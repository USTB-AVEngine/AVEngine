"""Use existing UE mocap UAnimSequence directly; observe rather than rewrite bones."""
import copy
from .ue_human_private import Human,scene
class NativeMocapHuman(Human):
    def __init__(self,game,spec):
        self.requested_phase=float(spec.get('phase_offset_s',0))
        ref=copy.deepcopy(spec);ref['phase_offset_s']=0.
        super().__init__(game,ref)
    def activate_actual_phase(self):self.spec['phase_offset_s']=self.requested_phase
    def row(self):
        suffixes=('Head','Neck','Spine2','MUpperLip','Pelvis','L Foot','R Foot','L Hand','R Hand',
            'L UpperArm','R UpperArm','L Forearm','R Forearm','L Thigh','R Thigh','L Calf','R Calf')
        bones={n:scene(self.bone(n)).tolist() for n in self.names if any(n.replace('_',' ').replace('-',' ').endswith(s) for s in suffixes)}
        pelvis=next(v for n,v in bones.items() if n.replace('_',' ').replace('-',' ').endswith('Pelvis'))
        return dict(id=self.spec['id'],body=self.spec['body'],action=self.clip,
            mouth=bones[self.mouth],head=bones[self.head],root_position_m=pelvis,native_bones_m=bones,
            native_animation_position_s=float(self.comp.GetPosition()),native_root_transform=self.actor.GetTransform(as_dict=True),
            correction=self.correction,motion=dict(locomotion=False,phase='native_sitting_mocap',phase_offset_s=self.requested_phase),
            animation_authority='Existing UE UAnimSequence, actual skeletal skin, clock independently sampled; no custom bone writes')
