"""Native Unreal (SPEAR) capture for Kujiale houses: fixed 85-degree camera, daylight,
animated skeletal people, registered props; paired full/target-only depth for visibility.

Moved from the November showcase renderer. Needs one NVIDIA GPU (Vulkan) and a private
UE project directory (created by prepare_ue_runtime) because UE writes caches into it.
"""
import copy,json,math,os,shutil,sys,traceback
from pathlib import Path
import numpy as np
from PIL import Image
from .common import P,WIDTH,HEIGHT,FPS,N,dump,utc,sha,frame_paths,save_frame,deghost,camera_basis
from .config import PATHS
sys.path.insert(0,PATHS['spear_python_sdk'])
from .ue_helpers import Human,camera_pose,align_seat,clothing_materials,apply_clothing,screen_plane,spawn_registered_prop,scene,xyz,spawn_seat
from .ue_human import field
from .motion import CachedMotion
from .ue_poseable import PoseableHuman
from .ue_native_human import NativeMocapHuman
from .ue_profile import apply_profile
from .ue_objects import recolor,observation
from avengine.capture.kujiale_spear_runtime import launch_native,camera_helpers,configure_scene_lighting,apply_native_rgb_profile,close_native
from avengine.capture.kujiale_native_exposure import bind_histogram_profile
from avengine.capture.kujiale_pilot_environment import verify_gpu
from avengine.capture.kujiale_vulkan_devices import enumerate_vulkan_devices
def target_visibility(inst,components,depth_reader,actor,full_depth):
    try:
        with inst.begin_frame():
            capture=components['depth'];capture.set_property_value(property_name='PrimitiveRenderMode',property_value='PRM_UseShowOnlyList')
            capture.ClearShowOnlyComponents()
            for one in (actor if isinstance(actor,list) else [actor]):capture.ShowOnlyActorComponents(InActor=one,bIncludeFromChildActors=True)
        with inst.end_frame():target=np.asarray(depth_reader(capture),float).squeeze()
    finally:
        with inst.begin_frame():
            capture.ClearShowOnlyComponents();capture.set_property_value(property_name='PrimitiveRenderMode',property_value='PRM_RenderScenePrimitives')
        with inst.end_frame():pass
    valid=np.isfinite(target)&(target>0)&(target<65000)
    visible=valid&(np.abs(target-full_depth)<=np.maximum(.012,.002*target))
    yy,xx=np.where(visible);box=None if len(xx)<10 else [int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
    count=int(valid.sum());v=int(visible.sum());fraction=None if not count else (count-v)/count
    state='out_of_view' if not count else 'fully_occluded' if not v else 'visible_clear' if fraction<=.1 else 'visible_occluded'
    return dict(visible_pixels=v,target_pixels=count,occlusion_fraction=fraction,state=state,bbox_xyxy=box,
        pixels_authority='native paired full-scene and target-only depth'),visible
def _private_ddc(ini,root):
    """Point the writable UE derived-data cache at root/private_ddc/Local; the template's
    own cache stays a read-only layer, so nothing is written outside root."""
    import re
    text=ini.read_text();local=str(root/'private_ddc'/'Local')
    writable=sorted(set(re.findall(r'Local=\(Type=FileSystem, ReadOnly=false,[^\n]*?Path="([^"]+)"\)',text)))
    for old in writable:
        if old!=local:text=text.replace('Path="'+old+'")','Path="'+local+'")')
    readonly=[old for old in writable if old!=local and Path(old).is_dir()]
    if readonly:
        for section in ('KUJIALEOwnDDC','DerivedDataBackendGraph'):
            hierarchy=re.findall(r'^\[(?:'+section+r')\]\n(?:(?!\[)[^\n]*\n)*?Hierarchy=(\([^\n]*\))',text,flags=re.M)
            if not hierarchy:continue
            last=hierarchy[-1].replace('Inner=EnginePak,','Inner=EnginePak, Inner=TemplateReadOnly,',1)
            text+='\n; Template project cache, read-only.\n['+section+']\nHierarchy='+last+'\nTemplateReadOnly=(Type=FileSystem, ReadOnly=true, Clean=false, Flush=false, DeleteUnused=false, Path="'+readonly[0]+'")\n'
    ini.write_text(text);(root/'private_ddc'/'Local').mkdir(parents=True,exist_ok=True)
def prepare_ue_runtime(root):
    """Private UE project under root/ue_v1/runtime: shared read-only Binaries/Content/Source,
    copied Config and .uproject, writable caches. Reused across runs if it already exists."""
    root=Path(root);project=root/'ue_v1/runtime/SpearSim';template=Path(PATHS['ue_project_template'])
    if not (project/'SpearSim.uproject').exists():
        project.mkdir(parents=True,exist_ok=True)
        for name in ('Binaries','Content','Source'):
            if not (project/name).exists():(project/name).symlink_to((template/name).resolve())
        if not (project/'Config').exists():shutil.copytree(template/'Config',project/'Config')
        _private_ddc(project/'Config'/'DefaultEngine.ini',root.resolve())
        for name in ('DerivedDataCache','Intermediate','Saved'):(project/name).mkdir(exist_ok=True)
        shutil.copy2(template/'SpearSim.uproject',project/'SpearSim.uproject')
    return project/'SpearSim.uproject'
def render(plan,out,gpu,gpu_uuid,ue_root,preview=False,path=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    inst=cam=components=None
    try:
        recipe=json.loads(Path(plan['recipe']).read_text());root=Path(ue_root).resolve();gpu=int(gpu);uuid=str(gpu_uuid);uproject=prepare_ue_runtime(root)
        u=bind_histogram_profile(recipe['house']['input']['ue_config'],scene_seed=recipe['seed_row']['scene_id'])
        u.update(uproject=str(uproject),output_root=str(root),rpc_port=0,
            unreal_editor=PATHS['ue_editor'],physical_gpu_index=gpu,
            unpause_animation_sampling=True,offscreen_viewport_resolution_hw=[64,64])
        u['graphics_adapter']=next(d['vulkan_index'] for d in enumerate_vulkan_devices() if d['gpu_uuid']==uuid)
        light=root/('source_authored_lighting_'+plan['house']+'.json')
        if not light.exists():shutil.copy2(u['native_lighting_audit'],light)
        u['native_lighting_audit']=str(light)
        dump(root/'kujiale_native_gpu_policy.json',dict(schema='kujiale_native_gpu_policy_v1',allowed_gpu_indices=[gpu],
            gpu_uuids={str(gpu):uuid},measured_peak_mib=12288,headroom_mib=4096,minimum_disk_free_bytes=100*1024**3,
            legacy_measured_peak_field_is_resource_budget_not_measurement=True))
        inst,game,launch=launch_native(u,recipe['house']['input']['ue_map_path'])
        dump(out/'NATIVE_LAUNCH.json',launch)
        launch['actual_graphics_gpu']=verify_gpu(u,launch);dump(out/'NATIVE_LAUNCH.json',launch)
        spawn,depth_reader,rgb_reader,*_=camera_helpers()
        with inst.begin_frame():
            cam,components=spawn(game,horizontal_fov_deg=85.,width=WIDTH,height=HEIGHT);camera_pose(cam,components,plan['camera'])
            configure_scene_lighting(game,json.loads(Path(u['acceptance_plan_path']).read_text()),u);apply_native_rgb_profile(components['rgb'],u)
            profile_receipt=apply_profile(game,components['rgb'],plan)
            native_forward=xyz(components['rgb'].GetForwardVector(as_dict=True));expected=np.asarray(plan['camera']['forward'])[[0,2,1]]
            assert np.dot(native_forward/np.linalg.norm(native_forward),expected/np.linalg.norm(expected))>.99999
            assert abs(float(components['rgb'].get_property_value(property_name='FOVAngle'))-85.)<1e-5
            humans=[]
            for spec in plan['actors']:
                humans.append(PoseableHuman(game,spec,CachedMotion(spec['motion_cache'])) if spec.get('baked_motion') else NativeMocapHuman(game,spec))
            seats=[spawn_seat(game,spec) for spec in plan['actors'] if spec.get('new_chair_kind')]
            props=[spawn_registered_prop(game,spec) for spec in plan.get('native_props',[])]
            prop_materials={p['spec']['id']:recolor(game,p) for p in props if p['spec'].get('basecolor_texture')}
            boards=[screen_plane(game,**{k:b[k] for k in ('position','width','height','normal','texture_path','brightness')}) for b in plan['daytime_window_boards']]
            if plan.get('screen'):screen_plane(game,**plan['screen'])
        with inst.end_frame():pass
        dump(out/'RENDER_PROFILE.json',profile_receipt)
        print('SHOWCASE_STAGE spawned_reference_humans',flush=True)
        # Source skeletal reference poses need native ticks before calibrating
        # the importer basis. Render explicitly, including when actor origin is offscreen.
        for warm in range(12):
            with inst.begin_frame():
                for h in humans:
                    if isinstance(h,PoseableHuman):h.original.sample(0)
                    else:h.sample(0)
            with inst.end_frame():rgb_reader(components['rgb'])
        with inst.begin_frame():
            for h in humans:
                if isinstance(h,PoseableHuman):h.original.face_target()
                else:h.face_target()
        with inst.end_frame():pass
        print('SHOWCASE_STAGE source_reference_facing',flush=True)
        with inst.begin_frame():
            for h in humans:
                if isinstance(h,PoseableHuman):h.original.straighten()
                else:h.straighten();align_seat(h)
        with inst.end_frame():pass
        print('SHOWCASE_STAGE source_reference_straightened',flush=True)
        with inst.begin_frame():
            for h in humans:
                if isinstance(h,PoseableHuman):h.calibrate()
        with inst.end_frame():pass
        print('SHOWCASE_STAGE poseable_calibrated_and_created',flush=True)
        with inst.begin_frame():
            for h in humans:
                if isinstance(h,PoseableHuman):h.activate()
                elif isinstance(h,NativeMocapHuman):h.activate_actual_phase()
            palette,evidence=clothing_materials(game,plan['actors']);assign={h.spec['id']:apply_clothing(h,palette) for h in humans}
        with inst.end_frame():pass
        print('SHOWCASE_STAGE poseable_activated_and_materials_assigned',flush=True)
        dump(out/'NATIVE_LAYOUT.json',dict(plan_sha256=sha(path) if path else None,camera=plan['camera'],corrections={h.spec['id']:h.correction for h in humans},
            clothing=assign,clothing_sources=evidence,added_seats=[{k:v for k,v in s.items() if k!='runtime'} for s in seats],prop_materials=prop_materials,private_project=u['uproject'],daylight=True,original_furniture=True))
        def sample(index):
            for h in humans:h.sample(index)
        def rgb():return rgb_reader(components['rgb'])[:,:,::-1].copy()
        with inst.begin_frame():sample(0)
        with inst.end_frame():rgb()
        for warm in range(int(plan.get('render_profile',{}).get('warmup_frames',120))):
            if warm%30==0:print('NATIVE_WARMUP',plan['id'],warm,flush=True)
            with inst.begin_frame():pass
            with inst.end_frame():rgb()
        selected=plan.get('preview_indices',[60]) if preview else plan.get('capture_indices',range(N))
        for index in selected:
            image_file,row_file=frame_paths(out,index)
            if image_file.exists() and row_file.exists():continue
            assert not image_file.exists() and not row_file.exists(),'Preserve incomplete previous frame'
            for hold in range(int(plan.get('render_profile',{}).get('internal_frames',4))):
                with inst.begin_frame():
                    if hold==0:
                        sample(index)
                        if plan.get('render_profile',{}).get('reset_camera_history_each_output',False):
                            components['rgb'].set_property_value(property_name='bCameraCutThisFrame',property_value=True)
                with inst.end_frame():pixels=rgb()
            with inst.begin_frame():
                actors=[h.row() for h in humans]
                prop_rows=[observation(p) for p in props]
                for a in actors:
                    if 'root_position_m' not in a:
                        a['root_position_m']=scene(xyz(field(a['native_root_transform'],'translation'))).tolist()
            with inst.end_frame():depth=np.asarray(depth_reader(components['depth']),float).squeeze()
            visibility={};boxes={};candidate_mask=np.zeros((HEIGHT,WIDTH),dtype=bool);human_mask=candidate_mask.copy()
            for h in humans:
                vis,mask=target_visibility(inst,components,depth_reader,h.actor,depth);visibility[h.spec['id']]=vis;boxes[h.spec['id']]=vis['bbox_xyxy']
                human_mask|=mask
                if h.spec['id'] in plan.get('candidate_ids',[]):candidate_mask|=mask
            for p in props:
                eid=p['spec']['id'];vis,mask=target_visibility(inst,components,depth_reader,[r['visual_actor'] for r in p['runtimes']],depth)
                visibility[eid]=vis;boxes[eid]=vis['bbox_xyxy']
                if eid in plan.get('candidate_ids',[]):candidate_mask|=mask
            emitters={a['id']:a['mouth'] for a in actors};emitters.update({p['id']:p['position_m'] for p in prop_rows})
            row=dict(frame_index=index,time_s=index/FPS,actors=actors,props=prop_rows,emitters=emitters,
                roots={a['id']:a['root_position_m'] for a in actors},
                visibility=visibility,boxes=boxes,camera=plan['camera'])
            masks=out/'masks';masks.mkdir(exist_ok=True);mask_path=masks/f'{index:04d}.png'
            assert not mask_path.exists();Image.fromarray(candidate_mask.astype(np.uint8)*255).save(mask_path)
            human_masks=out/'human_masks';human_masks.mkdir(exist_ok=True)
            human_mask_path=human_masks/f'{index:04d}.png';assert not human_mask_path.exists()
            Image.fromarray(human_mask.astype(np.uint8)*255).save(human_mask_path)
            save_frame(out,index,pixels,row);print('SHOWCASE_NATIVE_FRAME',plan['id'],index,flush=True)
        dump(out/('PREVIEW_DONE.json' if preview else 'NATIVE_DONE.json'),dict(utc=utc(),scene=plan['id'],frames=list(selected),
            plan_sha256=sha(path) if path else None,source='actual native UE skeletal rendering',visual_review='pending'))
    except BaseException:
        dump(out/'CAPTURE_EVENT.json',dict(utc=utc(),traceback=traceback.format_exc()));raise
    finally:
        if inst is not None:close_native(inst,cam,components)

