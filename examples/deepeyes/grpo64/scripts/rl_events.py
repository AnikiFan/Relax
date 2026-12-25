"""Passive measurements from Relax's private job copy. No reward or output overrides."""
import hashlib, json, math, os, time, uuid, statistics, gzip
from pathlib import Path
def base():return Path(os.environ['RL_RUN'])
def put(path,data):
    packed=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    if path.name.endswith('.gz'):packed=gzip.compress(packed,compresslevel=2,mtime=0)
    tmp=path.with_suffix('.'+uuid.uuid4().hex+'.part')
    tmp.write_bytes(packed)
    os.replace(tmp,path)

def emit(step,fields):
    now=time.time_ns()
    name=f'{now}-{os.getpid()}-{uuid.uuid4().hex[:10]}'
    scalars={}
    for k,v in fields.items():
        if isinstance(v,(float,int)) and math.isfinite(v):scalars[k]=float(v)
    if scalars:
        put(base()/'events'/(name+'.json'),dict(event=name,timestamp=now//1000000,step=max(0,int(step)),metrics=scalars))

def observed(data,key):
    if key not in data:return
    try:step=int(data[key])+1
    except (TypeError,ValueError):return
    fields={k:v for k,v in data.items() if k!=key and k.startswith(('train/','rollout/','perf/','timing/','memory/'))}
    emit(step,fields)

def save_response(sample,payload,reply,reward):
    meta=sample.metadata
    assert reply['raw']==reward['judge_response'] and float(reply['raw'])==reward['acc']
    calls=meta.get('rollout_traces',[])
    infos=[r.get('env_step',{}).get('info',{}) for r in calls]
    assert sample.response_length==len(sample.loss_mask)==len(sample.rollout_log_probs)
    index=sample.index
    step=index//int(os.environ['RL_BATCH'])+1
    fields=dict(index=index,group=sample.group_index,step=step,judge_request=reply['request'],
            raw=reply['raw'],elapsed=reply['elapsed'],reward=reward,turns=len(calls),
            executed=sum(bool(v.get('tool_executed')) for v in infos),failed=sum(v.get('status')=='failed' for v in infos),
            images=sum(1 for v in infos if v.get('crop') is not None),
            version=sample.weight_versions,generated=sum(sample.loss_mask),length=sample.response_length,
            truncated=int(sample.status.value=='truncated'),input_tokens=len(sample.tokens)-sample.response_length,
            source=Path(meta['v1_source']).name,geometry=meta['v1_dims'],
            finished=time.time(),prompt_sha256=hashlib.sha256(sample.prompt.encode()).hexdigest())
    put(base()/'traces'/f'{index:08d}.json.gz',dict(record=fields,token_ids=sample.tokens,rollout_ids=sample.rollout_tokens,
        loss_mask=sample.loss_mask,logprobs=sample.rollout_log_probs,turns=calls,stop=meta.get('rollout_stop_reason')))
    put(base()/'responses'/f'{index:08d}.json',fields)
    return reward

def after_step(model,step,grad):
    import torch,torch.distributed as dist
    rank=dist.get_rank()
    evidence={}
    for name,p in model.named_parameters():
        if not name.endswith(('layers.35.mlp.down_proj.weight','visual.patch_embed.proj.weight','visual.merger.linear_fc2.weight')):continue
        local=p.to_local() if hasattr(p,'to_local') else p
        with torch.no_grad():
            buf=local.detach().flatten()[:65536].cpu().contiguous().view(torch.uint8).numpy().tobytes()
        evidence[name]=dict(sha256_prefix=hashlib.sha256(buf).hexdigest(),nbytes=len(buf),dtype=str(local.dtype),trainable=p.requires_grad)
    free,total=torch.npu.mem_get_info()
    row=dict(step=step,rank=rank,grad_norm=grad,samples=evidence,peak=torch.npu.max_memory_allocated()/2**30,
        reserved=torch.npu.memory_reserved()/2**30,die_used=(total-free)/2**30,ts=time.time())
    import sys
    if 'rl_nll' in sys.modules:row['host_nll']=sys.modules['rl_nll'].counts()
    put(base()/'optim'/f'{step:05d}-rank{rank}.json',row)
    if rank==0:
        emit(step,{'optim/steps':step,'optim/grad_norm':grad,'memory/rank0_peak_gib':row['peak'],
             'memory/rank0_reserved_gib':row['reserved'],'memory/die0_used_gib':row['die_used']})

def on_sync(step,updater):
    import torch.distributed as dist
    if dist.get_rank()==0:
        fields={'sync/completed_update':step}
        version=getattr(updater,'weight_version',None)
        if version is not None:fields['sync/weight_version']=int(version)
        emit(step,fields)
