"""Packaging: silent video from frames, preview mp4 with sound, and the per-frame truth file.

video_from_frames/display/build_truth are moved from the November showcase packager
(question generation removed). complete_root_bones adds the pelvis readback for actors
whose native root link has no child-link id.
"""
import copy,json,math,shutil,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from .common import P,N,FPS,SR,WIDTH,HEIGHT,dump,sha,utc,camera_basis
from avengine.timeline.continuous_scene import published_bearing
def run(args):
    return subprocess.run(list(map(str,args)),check=True,stdin=subprocess.DEVNULL,capture_output=True)
def probe(path):return json.loads(run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',path]).stdout)
def complete_root_bones(rows):
    result=copy.deepcopy(rows)
    for r in result:
        for a in r['actors']:
            names=a['native_bones_m']
            if any(n.replace('_',' ').endswith('Pelvis') for n in names):continue
            urdf=P/'skeletal_native'/a['body']/'human.urdf';doc=ET.fromstring(urdf.read_text())
            children={e.attrib['link'] for j in doc.findall('joint') for e in j.findall('child')}
            roots=[e.attrib['name'] for e in doc.findall('link') if e.attrib['name'] not in children]
            assert len(roots)==1 and roots[0].endswith('Pelvis'),roots
            matrix=np.asarray(a['native_root'],float);assert matrix.shape==(4,4)
            names[roots[0]]=matrix[:3,3].tolist()
            a['root_bone_readback_provenance']=dict(bone=roots[0],source='Persisted actual native articulated root_scene_node.absolute_transformation; native URDF sole root link is Pelvis',urdf=str(urdf),not_interpolated=True)
    return result
def video_from_frames(native,dest):
    if not dest.exists():run(['ffmpeg','-nostdin','-v','error','-n','-framerate',FPS,'-i',native/'frames/%04d.png',
        '-frames:v',N,'-an','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',dest])
def display(video,binaural,out):
    if not (out/'display.mp4').exists():
        run(['ffmpeg','-nostdin','-v','error','-n','-i',video,'-i',binaural,'-map','0:v:0','-map','1:a:0',
            '-vf','scale=1280:720','-r',FPS,'-c:v','libx264','-threads','2','-preset','slow',
            '-b:v','900k','-maxrate','950k','-bufsize','1800k','-pix_fmt','yuv420p','-c:a','aac','-b:a','96k',
            '-ar','32000','-ac','2','-t','10','-map_metadata','-1','-map_chapters','-1',
            '-fflags','+bitexact','-flags:v','+bitexact','-flags:a','+bitexact',
            '-metadata','encoder=','-metadata:s:v:0','encoder=','-metadata:s:a:0','encoder=',
            '-movflags','+faststart',out/'display.mp4'])
    if not (out/'poster.png').exists():run(['ffmpeg','-nostdin','-v','error','-n','-i',video,
        '-vf',"select='eq(n,60)',scale=1280:720",'-frames:v','1',out/'poster.png'])
    if not (out/'sheet.jpg').exists():run(['ffmpeg','-nostdin','-v','error','-n','-i',video,
        '-vf',"select='eq(n,15)+eq(n,60)+eq(n,105)+eq(n,135)',scale=640:360,tile=2x2",'-frames:v','1','-q:v','3',out/'sheet.jpg'])
    if not (out/'sheet8.jpg').exists():run(['ffmpeg','-nostdin','-v','error','-n','-i',video,
        '-vf',"select='eq(n,8)+eq(n,30)+eq(n,53)+eq(n,75)+eq(n,98)+eq(n,120)+eq(n,135)+eq(n,147)',scale=640:360,tile=4x2",'-frames:v','1','-q:v','3',out/'sheet8.jpg'])
def root(a):
    if 'root_position_m' in a:return a['root_position_m']
    if 'native_root' in a:return np.asarray(a['native_root'])[:3,3].tolist()
    t=a['native_root_transform'];t=t.get('ReturnValue',t);t=next(v for k,v in t.items() if k.lower()=='translation')
    return [float(t['x'])/100,float(t['z'])/100,float(t['y'])/100]
def build_truth(plan,rows,audio,out,version=None,legacy=False):
    camera=copy.deepcopy(plan['camera']);forward,right,up=camera_basis(camera['forward']);eye=np.asarray(camera['eye'])
    entities={};specs=copy.deepcopy(plan['actors'])
    specs += [s for s in plan.get('props',[]) if s['id'] in rows[0]['emitters']]
    for spec in specs:
        eid=spec['id'];trajectory=[];actor_rows=[]
        for r in rows:
            a=next((a for a in r['actors'] if a['id']==eid),None)
            if a is not None:actor_rows.append(a)
            position=np.asarray(r['emitters'][eid],float)
            rp=np.asarray(root(a) if a else next((p['root_position_m'] for p in r.get('props',[]) if p['id']==eid),position),float)
            delta=position-eye;distance=float(np.linalg.norm(delta));front=float(delta@forward);xx=float(delta@right);yy=float(delta@up)
            h=math.tan(math.radians(camera['hfov']/2));in_fov=front>0 and abs(xx)<=front*h and abs(yy)<=front*h*HEIGHT/WIDTH
            vis=r.get('visibility',{}).get(eid)
            if vis is None and legacy:
                candidate=next((b for b in r.get('candidate_boxes',[]) if b['actor_id']==eid),None)
                visible=bool(candidate and candidate['visible_candidate_pixels']>0)
                vis=dict(state='visible_partially_occluded' if visible and spec.get('action')=='sit' else 'visible_clear' if visible else 'not_measured',
                    bbox_xyxy=None if candidate is None else [round(x*2/3) for x in candidate['bbox_xyxy']],
                    visible_pixels=None if candidate is None else candidate['visible_candidate_pixels'],
                    occlusion_fraction=None,authority='old per-frame native visible candidate masks; table/cushion occlusion by sampled visual review',
                    fraction_unavailable=True)
            if vis is None:vis=dict(state='not_measured',occlusion_fraction=None)
            moving=bool(a and a.get('motion',{}).get('locomotion',False))
            if not a and spec.get('attach_actor'):
                parent=next(x for x in r['actors'] if x['id']==spec['attach_actor']);moving=bool(parent.get('motion',{}).get('locomotion',False))
            trajectory.append(dict(frame_index=r['frame_index'],time_s=r['frame_index']/FPS,position_m=position.tolist(),root_position_m=rp.tolist(),
                distance_m=distance,azimuth_left_positive_deg=float(published_bearing(position,eye,camera['forward'])),
                screen_projected_azimuth_left_positive_deg=float(np.degrees(np.arctan2(-xx,front))),
                elevation_deg=float(np.degrees(np.arctan2(yy,np.hypot(front,xx)))),in_camera_fov=bool(in_fov),moving=moving,
                is_visible=bool(vis.get('visible_pixels',0)) if vis.get('visible_pixels') is not None else None,
                is_occluded=(None if vis.get('occlusion_fraction') is None else vis['occlusion_fraction']>0),visibility=vis))
        entities[eid]=dict(kind='human' if spec.get('body') else spec.get('kind','object'),body=spec.get('body'),color=spec.get('color'),
            candidate=eid in plan.get('candidate_ids',[a['id'] for a in plan['actors']]),
            trajectory=trajectory,geometry_authority='persisted native rendered-frame emitter and root readbacks')
    sounds=[]
    for i,event in enumerate(audio['sources']):
        assert event['endpoint'] in entities,'Source must have an entity in TRUTH: '+event['endpoint']
        sounds.append(dict(event_id='sound_'+str(i),source_id=event['endpoint'],sound_class=event['class'],start_s=event['start_s'],
            end_s=event['end_s'],active_frames=event['active_frames'],sound_asset_id=event['sound_asset_id'],
            source_sha256=sha(event['source_path']),encoding_angular_error_max_deg=event['encoding_angular_error_max_deg'],language='English' if event['class']=='speech_playback' else 'non-speech'))
    result=dict(schema='scene_render_truth_v1',scene_id=plan['id'],version=version,window_id='showcase_20261118_'+plan['id']+'__'+(version or 'v0_a0')+'__w00',
        camera=camera,media=dict(width=WIDTH,height=HEIGHT,fps=FPS,frame_count=N,duration_s=10,sample_rate_hz=SR,foa_format='ACN_WYZX_SN3D_camera'),
        camera_fixed=True,entities=entities,sounds=sounds,planned_quiet_interval=plan.get('planned_quiet_interval',[7,9]),
        query_time_s=plan.get('query_time_s',3.),selected_sound_event_index=plan.get('selected_event_index',0),
        sbe_primary_kind=plan.get('sbe_primary_kind','first_actor' if plan['id']=='SBE_kitchen_sbe' else 'same_class_actor'),
        legacy_source_reuse=legacy,formal_hfov_deg=85.,actual_hfov_deg=camera['hfov'],
        audio_spatialization=audio['method'],source_truth_sha256=sha(out/'rows.json'))
    result['audio_method']=audio.get('audio_method','direct_path_FOA_native_trajectories_MIT_KEMAR_binaural_no_room_RIR')
    if audio.get('audio_method'):
        result['room_acoustic_receipt']={k:audio[k] for k in ('setup_seconds','acoustic_extra_seconds','within15min','existing_geometry_identity','unique_rir_count','qualification_limit')}
    return result

def offscreen_points(plan,rows,points):
    """Sound sources given only by a fixed position: add them as emitters in every row.
    Same rule as the showcase's authored offscreen voices; visibility is analytic (no mesh)."""
    rows=copy.deepcopy(rows);camera=plan['camera'];forward,right,up=camera_basis(camera['forward']);eye=np.asarray(camera['eye'],float)
    for point in points:
        position=np.asarray(point['position'],float);delta=position-eye;front=float(delta@forward);xx=float(delta@right);yy=float(delta@up)
        h=math.tan(math.radians(camera['hfov']/2));in_fov=front>0 and abs(xx)<=front*h and abs(yy)<=front*h*HEIGHT/WIDTH
        state='no_visible_mesh_in_view' if in_fov else 'out_of_view'
        for r in rows:
            r['emitters'][point['id']]=list(point['position'])
            r.setdefault('visibility',{})[point['id']]=dict(state=state,visible_pixels=0,occlusion_fraction=None,bbox_xyxy=None,authority='Position-only sound source; no visible mesh rendered')
    return rows
