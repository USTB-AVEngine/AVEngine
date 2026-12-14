"""Append-only native layout diagnostics across automatic reconstruction passes."""
from pathlib import Path
from avengine.timeline.continuous_pilot import write_json


def record_placement_rejection(directory,endpoint,search_pass,payload):
    path=Path(directory)/('attachment_rejection_'+str(endpoint)+'_pass_'+str(search_pass).zfill(3)+'.json')
    return write_rejection_diagnostic(path,payload)


def summarize_rejection(payload, sample_limit=100):
    """Keep decisions/counts; bound only the diagnostic copy and its examples."""
    import math
    from collections import Counter
    import numpy as np
    omitted={};budget=[10000]
    def compact(value,path):
        budget[0]-=1
        if budget[0]<0:
            omitted[path]='node_budget';return {'omitted':'diagnostic_node_budget'}
        if isinstance(value,np.generic):return compact(value.item(),path)
        if isinstance(value,np.ndarray):
            if value.nbytes<=4096:return compact(value.tolist(),path)
            omitted[path]={'shape':list(value.shape),'items':int(value.size)}
            return {'shape':list(value.shape),'dtype':str(value.dtype),'sample_values':compact(value.flat[:sample_limit].tolist(),path+'.sample_values'),'remaining_values_stored':False}
        if isinstance(value,dict):
            items=list(value.items());selected=items[:sample_limit]
            if len(items)>len(selected):omitted[path]={'mapping_items':len(items),'stored':len(selected)}
            return {str(k):compact(v,path+'.'+str(k))for k,v in selected}
        if isinstance(value,(list,tuple)):
            if len(value)>sample_limit:omitted[path]={'sequence_items':len(value),'stored':sample_limit}
            return [compact(x,path+'['+str(i)+']')for i,x in enumerate(value[:sample_limit])]
        if isinstance(value,str)and len(value)>1024:
            omitted[path]={'characters':len(value),'stored':1024};return value[:1024]
        if isinstance(value,float)and not math.isfinite(value):return repr(value)
        return value
    # These original fields are consumed by the existing error classifier.
    # They stay exact. All live placement checks use the original payload.
    exact={'status','failed_asset_id','surface','stage','search_pass','candidates','attempts','rejection_counts'}
    result={key:value if key in exact else compact(value,key)for key,value in payload.items()}
    samples=payload.get('rejection_samples',[])
    result['diagnostic_summary']={'schema':'native_rejection_summary_v1','sample_limit':sample_limit,
        'rejection_sample_count':len(samples),'sample_reason_distribution':dict(Counter(str(x.get('reason','unknown'))for x in samples if isinstance(x,dict))),
        'full_attempt_reason_counts':dict(payload.get('rejection_counts',{})),
        'omitted_record_only_fields':omitted,'remaining_raw_lists_stored':False,
        'placement_predicates_or_runtime_input_changed':False}
    return result


def write_rejection_diagnostic(path,payload):
    write_json(path,summarize_rejection(payload))
    return path
