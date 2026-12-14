"""Private capture profiles. No production settings are changed."""
from .common import deghost

def apply_profile(game,component,plan):
    profile=plan.get('render_profile',{})
    deghost(game,component,plan.get('fixed_ev100',9.))
    system=game.get_unreal_object(uclass='UKismetSystemLibrary')
    commands=profile.get('console_commands',[])
    observed={}
    for command in commands:
        system.ExecuteConsoleCommand(Command=command)
        key=command.split()[0]
        try:observed[key]=float(system.GetConsoleVariableFloatValue(VariableName=key))
        except Exception as exc:observed[key]={'readback':'unverified','error_type':type(exc).__name__}
    component.set_property_value(property_name='bAlwaysPersistRenderingState',property_value=True)
    return dict(requested=profile,console_readback=observed,
        motion_blur_amount=float(component.get_property_value(property_name='PostProcessSettings.MotionBlurAmount')),
        persist_rendering_state=bool(component.get_property_value(property_name='bAlwaysPersistRenderingState')),
        actor_clock='sample once per output frame; original UAnimSequence stopped at that time during all internal frames')

PROFILES={
 'fxaa_freeze':dict(name='FXAA; deterministic temporal random sequences; no temporal histories',
    warmup_frames=180,internal_frames=4,reset_camera_history_each_output=False,
    console_commands=['r.AntiAliasingMethod 1','r.Test.FreezeTemporalSequences 1','r.Test.FreezeTemporalHistories 0']),
 'taa_accum32':dict(name='TAA and Lumen temporal accumulation; frozen pose; cut history per output',
    warmup_frames=180,internal_frames=32,reset_camera_history_each_output=True,
    console_commands=['r.AntiAliasingMethod 2','r.Test.FreezeTemporalSequences 0','r.Test.FreezeTemporalHistories 0',
      'r.Lumen.ScreenProbeGather.Temporal 1','r.Lumen.Reflections.Temporal 1',
      'r.Shadow.Denoiser.TemporalAccumulation 1','r.Reflections.Denoiser.TemporalAccumulation 1',
      'r.AmbientOcclusion.Denoiser.TemporalAccumulation 1'])
}
