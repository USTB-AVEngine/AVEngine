"""Spatial audio: direct-path first-order ambisonics (FOA) plus binaural preview.

Moved from the November showcase audio step. Each sound is scheduled on a silent 10 s
track, peak-normalised and scaled by its gain, then encoded per sample into ACN/SN3D
FOA (W, Y=left, Z=up, X=front) from the emitter trajectory measured in the rendered
frames, with 1/max(1 m, distance) attenuation and a yaw-only camera basis. No room
reverberation. Binaural = the existing MIT KEMAR FOA decoder. FOA and binaural share
one gain set by EBU R128 loudness (-16 LUFS, -1.5 dBTP).
"""
import json,math,re
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve,resample_poly
from .config import PATHS
from .common import P,SR,FPS,FRAMES,sh,dump,normalized_rows
from avengine.timeline.continuous_scene import camera_basis
def speech_records():
 rows=json.loads((P/'evidence/dry_source_admission.json').read_text())['records']
 q=Path(PATHS['speech_batch_root'])
 for f in sorted((q/'records').glob('*.json')):
  d=json.loads(f.read_text());s=d.get('sound',{});n=d.get('normalization',{});path=n.get('path')
  if d.get('status')=='pass' and path and Path(path).is_file():rows.append(dict(s,sound_asset_id=d['sound_asset_id'],sound_class='speech_playback',path=path,record_path=str(f)))
 return rows
def choose_sound(event,rows):
 if event.get('path'):return {'sound_asset_id':event.get('asset_id',Path(event['path']).stem),'sound_class':event['class'],'path':event['path'],'transcript':event.get('transcript')}
 pool=[r for r in rows if r.get('sound_class')==event['class'] and Path(r.get('path','')).is_file()]
 if event.get('asset_id'):pool=[r for r in pool if r['sound_asset_id']==event['asset_id']]
 if event.get('gender'):pool=[r for r in pool if str(r.get('voice_gender',r.get('gender',''))).lower() in (event['gender'],event['gender'][0])]
 if event.get('text_contains'):pool=[r for r in pool if event['text_contains'].lower() in str(r.get('transcript','')).lower()]
 if event.get('minimum_source_duration_s'):pool=[r for r in pool if sf.info(r['path']).duration>=event['minimum_source_duration_s']]
 if not pool:raise ValueError('No existing v7 dry sound meets '+str(event))
 if event['class']=='speech_playback':
  # Authored English household utterances precede generic corpus passages.
  pool.sort(key=lambda r:(not bool(r.get('record_path')),r['sound_asset_id']))
 else:pool.sort(key=lambda r:r['sound_asset_id'])
 index=event.get('pick',0)%len(pool);return pool[index]
def _original_direct_audio(q,plan,frames,audio_swap=False,gain_override=None,stems=None):
 rows=speech_records();eye=np.asarray(plan['camera']['eye']);forward,right,up=camera_basis(plan['camera']['forward']);n=SR*10;foa=np.zeros((n,4));receipts=[]
 for ei,event in enumerate(plan['events']):
  record=choose_sound(event,rows);x,rate=sf.read(record['path'],always_2d=True);x=x.mean(1)
  if rate!=SR:g=math.gcd(rate,SR);x=resample_poly(x,SR//g,rate//g)
  offset=round(event.get('offset_s',0)*SR);x=x[offset:]
  if not len(x) or np.max(abs(x))<1e-8:raise ValueError('Empty source waveform')
  x=x/(np.max(abs(x))+1e-12)*event.get('gain',.32);start=round(event['start']*SR);length=min(round(event['duration']*SR),len(x),n-start);dry=np.zeros(n)
  if length<=0:raise ValueError('Empty scheduled event')
  dry[start:start+length]=x[:length];fade=min(160,length//3);dry[start:start+fade]*=np.linspace(0,1,fade);dry[start+length-fade:start+length]*=np.linspace(1,0,fade)
  endpoint=event['endpoint'];endpoint=plan.get('audio_swap',{}).get(endpoint,endpoint) if audio_swap else endpoint
  if 'position' in event:positions=np.tile(event['position'],(FRAMES,1))
  else:positions=np.array([r['emitters'][endpoint] for r in frames])
  delta=positions-eye;distance=np.linalg.norm(delta,axis=1);unit=delta/distance[:,None];coeff=np.c_[np.ones(FRAMES),-unit@right,unit@up,unit@forward]/np.maximum(1.,distance[:,None]);sample_times=np.arange(n)/SR
  encoded=dry[:,None]*np.stack([np.interp(sample_times,np.arange(FRAMES)/FPS,coeff[:,c]) for c in range(4)],axis=1);foa+=encoded
  if stems is not None:stems.append((ei,event,dry,encoded))
  energy=np.array([float(np.max(abs(dry[round(i*SR/FPS):round((i+1)*SR/FPS)]))) for i in range(FRAMES)]);activity=energy>max(1e-5,.02*energy.max());activity=np.convolve(activity.astype(int),[1,1,1],mode='same')>0
  decoded_direction=coeff[:,[3,1,2]]*distance[:,None];expected=np.c_[unit@forward,-unit@right,unit@up];angular=np.degrees(np.arccos(np.clip(np.sum(normalized_rows(decoded_direction)*expected,axis=1),-1,1)))
  receipts.append({'event_id':ei,'endpoint':endpoint,'sound_asset_id':record['sound_asset_id'],'class':event['class'],'source_path':record['path'],'source_record':record,'start_s':start/SR,'end_s':(start+length)/SR,'positions_m':positions.tolist(),'azimuth_left_positive_deg':np.degrees(np.arctan2(-unit@right,unit@forward)).tolist(),'active_frames':activity.tolist(),'encoding_angular_error_max_deg':float(angular.max())})
 if not np.isfinite(foa).all() or np.max(abs(foa))<=0:raise ValueError('Empty/nonfinite FOA')
 kernel=np.load(PATHS['binaural_decoder_npy']);f32=resample_poly(foa,2,1,axis=0);stereo=np.stack([sum(fftconvolve(f32[:,c],kernel[e,c])[:len(f32)] for c in range(4)) for e in range(2)],axis=1)
 sf.write(q/'pre_master_stereo.wav',stereo,32000,subtype='FLOAT');meter=sh(['ffmpeg','-nostdin','-hide_banner','-i',q/'pre_master_stereo.wav','-af','loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json','-f','null','-']);stats=json.loads(re.findall(r'\{\s*"input_i".*?\}',meter.stderr.decode(),re.S)[-1]);gain=min(10**((-16-float(stats['input_i']))/20),10**((-1.5-float(stats['input_tp']))/20),.99/(np.max(abs(foa))+1e-12)) if gain_override is None else float(gain_override);foa*=gain;stereo*=gain
 sf.write(q/'audio_foa.wav',foa,SR,subtype='FLOAT');sf.write(q/'audio_mono.wav',foa[:,0],SR,subtype='FLOAT');sf.write(q/'binaural.wav',stereo,32000,subtype='PCM_24')
 if stems is not None:write_stems(q,stems,gain)
 meta={'format':'ACN_WYZX_SN3D_camera','channels':['W','Y_left','Z_up','X_front'],'sample_rate_hz':SR,'listener':eye.tolist(),'forward':forward.tolist(),'right':right.tolist(),'up':up.tolist(),'method':'samplewise direct-path FOA from actual native emitter trajectories; existing MIT KEMAR HRTF; no room RIR','decoder_path':PATHS['binaural_decoder_npy'],'shared_foa_and_stereo_constant_gain':gain,'loudness_input_measurement':stats,'sources':receipts,'stereo_peak':float(np.max(abs(stereo)))};dump(q/'audio_receipt.json',meta);return receipts

def write_stems(q,stems,gain):
 # Per-source tracks with the same shared gain: sources/<id>_dry.wav (mono, before spatialisation)
 # and sources/<id>_foa.wav (4 ch). Summing all *_foa.wav gives audio_foa.wav up to float rounding.
 d=Path(q)/'sources';d.mkdir(exist_ok=True)
 for ei,event,dry,encoded in stems:
  name=str(event.get('sound_id') or ('sound_'+str(ei)))
  sf.write(d/(name+'_dry.wav'),dry*gain,SR,subtype='FLOAT');sf.write(d/(name+'_foa.wav'),encoded*gain,SR,subtype='FLOAT')
def make_direct_audio(out,plan,rows):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 assert not (out/'audio_receipt.json').exists()
 _original_direct_audio(out,plan,rows,stems=[])
 receipt=json.loads((out/'audio_receipt.json').read_text())
 receipt['method']='analytic direct-path FOA in unchanged formal yaw-only camera basis; existing MIT KEMAR binaural; no room RIR'
 receipt['coordinate_basis_authority']='unchanged avengine.timeline.continuous_scene.camera_basis (horizontal forward, gravity up)'
 receipt['room_acoustics_evaluation']={'result':'direct path explicitly selected for scan scene','reason':'Existing authored scan scene plan does not link a validated same-geometry compiled acoustic package; no room-RIR qualification claimed.'}
 dump(out/'audio_receipt.json',receipt)
 return receipt
