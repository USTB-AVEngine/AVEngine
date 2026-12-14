"""Owner-authorized occlusion semantics, 2026-10-17.

Raw modal/target-only masks and their four exact states remain unchanged.
Question semantics use these thresholds; intermediate ratios are unclassified.
State-only legacy diagnostic facts retain their old interpretation, but may
never certify a new native construction (callers use legacy_state_only=False).
"""
import math

OCCLUDED_FRACTION_MIN = .40
CLEAR_FRACTION_MAX = .10
RECOGNIZABLE_PIXELS_MIN = 0  # owner 20261018: no visible-pixel count gate
PARTIAL_FRACTION_MAX = 1.0
REVISION = 'partial-occlusion-40-clear-10-no-visible-pixel-floor-v2'


def measurements(frame):
    """Return measured (visible pixels, hidden fraction), or None; no invention."""
    visible=frame.get('visible_pixels',frame.get('context_pixels'))
    target=frame.get('target_pixels',frame.get('target_only_pixels'))
    fraction=frame.get('occlusion_fraction')
    if frame.get('state')=='unknown':return None
    if ('target_pixels'in frame or 'target_only_pixels'in frame)and target is None:return None
    if type(visible)is not int or visible<0:return None
    if target is not None:
        if type(target)is not int or target<visible or target<0:return None
        if target==0:return None
        ratio=(target-visible)/target
        if fraction is not None and (type(fraction)not in (int,float)or not math.isfinite(fraction)or abs(fraction-ratio)>1e-9):return None
        fraction=ratio
    if type(fraction)not in (int,float)or not math.isfinite(fraction)or not 0<=fraction<=1:return None
    return visible,float(fraction)


def _state_only(frame):
    return not any(k in frame for k in ('visible_pixels','context_pixels','target_pixels','target_only_pixels','occlusion_fraction'))


def partly_hidden(frame,*,legacy_state_only=True):
    measured=measurements(frame)
    if measured is None:return legacy_state_only and _state_only(frame)and frame.get('state')=='visible_occluded'
    visible,fraction=measured
    return visible>=RECOGNIZABLE_PIXELS_MIN and OCCLUDED_FRACTION_MIN-1e-9<=fraction<1


def clearly_visible(frame,*,legacy_state_only=True):
    measured=measurements(frame)
    if measured is None:return legacy_state_only and _state_only(frame)and frame.get('state')=='visible_clear'
    visible,fraction=measured
    return visible>=RECOGNIZABLE_PIXELS_MIN and fraction<=CLEAR_FRACTION_MAX+1e-9


def substantially_hidden(frame,*,legacy_state_only=True):
    """Recognizable partial occlusion OR a measured complete in-view occlusion."""
    if partly_hidden(frame,legacy_state_only=legacy_state_only):return True
    measured=measurements(frame)
    if measured is not None:return measured==(0,1.) and frame.get('state')!='out_of_view'
    return legacy_state_only and _state_only(frame)and frame.get('state')=='fully_occluded'


def question_visibility_state(frame):
    """QA08 only: retain four answer values; ambiguous middle band is deferred."""
    if frame.get('state')not in {'visible_clear','visible_occluded','fully_occluded','out_of_view'}:return None
    if frame.get('state')=='out_of_view':return 'out_of_view'
    if clearly_visible(frame):return 'visible_clear'
    if partly_hidden(frame):return 'visible_occluded'
    if substantially_hidden(frame):return 'fully_occluded'
    return None


def prediction_frame(prediction,index):
    """Geometric proxy only, never a native pixel certificate."""
    return {'frame_index':index,'state':prediction.state,
            'visible_pixels':int(prediction.visible_pixels_estimate or prediction.visible_pixels_upper),
            'pixels_authority':'geometric_estimate_or_envelope_upper_bound',
            'occlusion_fraction':float(prediction.occluded_fraction)}


def occluded_frames(ordered):
    return [r.get('frame_index')for r in ordered if
            (r.get('state')=='fully_occluded'if _state_only(r)else substantially_hidden(r))]


def recovery_transitions(ordered):
    """Follow blocked -> middle band -> clear, without requiring a pixel jump."""
    result=[];blocked=None
    for row in ordered:
        if partly_hidden(row):blocked=row
        elif blocked is not None and clearly_visible(row):
            if int(row.get('frame_index',-1))>int(blocked.get('frame_index',-1)):
                result.append((blocked,row));blocked=None
    return result


def clear_after_occlusion(ordered,hidden):
    return [r.get('frame_index')for r in ordered if
            (r.get('state')in {'visible_clear','visible_occluded'}if _state_only(r)else clearly_visible(r))
            and any(int(i)<int(r.get('frame_index',-1))for i in hidden)]
