"""Once per published step verify the distribution, optimizer and sampler metadata, without changing checkpoints."""
import os,sys,hashlib,json,time,math,re,torch
from pathlib import Path
from export import checkpoint_layout,model_names,check_optim,digest,read
import rl_events
os.umask(0o077)
root=Path(__file__).resolve().parents[1]
name=sys.argv[1]
assert re.fullmatch('r[0-9]+',name)
d=root/'sessions'/name
os.environ['RL_RUN']=str(d)
cfg=read(d/'params.json')
parent=root/'baseline/models/Thinking'
ref=read(parent/'model.safetensors.index.json')['weight_map']
pin=read(root/'baseline/evidence/checkpoint-Thinking.json')
folder=d/'checkpoint-receipts'
folder.mkdir(exist_ok=True)
def verify(step):
    t0=time.monotonic()
    q=d/'checkpoints'/str(step-1)
    assert (q/'config.json').is_file()
    meta=checkpoint_layout(q,step)
    keys=model_names(meta,ref)
    shapes={k:list(meta.state_dict_metadata[key].size) for k,key in keys.items()}
    assert hashlib.sha256(json.dumps(shapes,sort_keys=True).encode()).hexdigest()==pin['shape_sha256']
    counts=check_optim(meta)
    dataset=q.parent/'dataset'/f'global_dataset_state_dict_{step-1}.pt'
    # Relax records the two parquet slices in its resume contract.
    with torch.serialization.safe_globals([slice]):
        state=torch.load(dataset,map_location='cpu',weights_only=True)
    scheduler=torch.load(q/'lr_scheduler.pt',map_location='cpu',weights_only=True)
    assert state['use_streaming'] and state['sample_index']==step*cfg['batch_size']
    assert state['sample_group_index']==step*cfg['prompts']
    assert all(abs(v-cfg['lr'])<1e-12 for v in scheduler['_last_lr'])
    shards={p.name:p.stat().st_size for p in sorted(q.glob('*.distcp'))}
    assert len(shards)>=cfg['train_dies']
    result=dict(checked=time.time(),step=step,policy_tensors=len(keys),shape_digest=pin['shape_sha256'],
        optimizer=counts,shards=shards,parts_bytes=sum(shards.values()),learning_rate=scheduler['_last_lr'],scheduler_epoch=scheduler['last_epoch'],
        meta_sha256=digest(q/'.metadata'),dataset_sha256=digest(dataset),stream=state['streaming_state'],
        rollout_sample_index=state['sample_index'],rollout_group_index=state['sample_group_index'],time_spent=time.monotonic()-t0)
    rl_events.put(folder/f'{step:05d}.json',result)
    rl_events.emit(step,{'checkpoint/verified_step':step,'checkpoint/size_gib':result['parts_bytes']/2**30,
        'checkpoint/num_shards':len(shards),'checkpoint/num_parameter_tensors':len(keys),
        'checkpoint/num_adam_moments':counts['exp_avg']+counts['exp_avg_sq'],
        'checkpoint/next_sample_index':state['sample_index'],'checkpoint/stream_position':state['streaming_state']['position']})
    print('VERIFIED',name,step,len(shards),'shards',len(keys),'policy tensors',counts['exp_avg'],'moment pairs, next sample',state['sample_index'],flush=True)
verify(int(sys.argv[2]))
