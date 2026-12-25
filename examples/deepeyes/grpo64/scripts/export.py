"""Read the policy subset of a complete Relax DCP and export contiguous BF16 tensors for inference."""
import argparse, collections, hashlib, json, os, re, shutil, time
from pathlib import Path

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(path,x):
    with path.open('x') as f:json.dump(x,f,allow_nan=False,indent=2,ensure_ascii=False);f.write('\n')
def checkpoint_layout(d,expected_step):
    import torch.distributed.checkpoint as dcp
    assert int((d/'latest_checkpointed_iteration.txt').read_text())==expected_step-1
    assert (d/'lr_scheduler.pt').is_file()
    reader=dcp.FileSystemReader(d)
    meta=reader.read_metadata()
    for val in meta.storage_data.values():
        p=d/val.relative_path
        assert p.resolve().parent==d.resolve() and p.stat().st_size>=val.offset+val.length
    state={'app':{'rollout_id':-1}}
    dcp.load(state,storage_reader=reader,no_dist=True)
    assert state['app']['rollout_id']==expected_step-1
    return meta
def model_names(meta,reference):
    raw=meta.state_dict_metadata
    keys=[k for k in raw if k.startswith('app.model.')]
    for prefix in ('app.model.model.','app.model.'):
        mapping={k[len(prefix):]:k for k in keys if k.startswith(prefix)}
        if len(mapping)==len(keys) and set(reference)==mapping.keys():return mapping
    raise ValueError(('Unmapped DCP model tensors',len(keys),sorted(keys)[:3],sorted(reference)[:3]))
def load_subset(d,meta,names):
    import torch, torch.distributed.checkpoint as dcp
    state={}
    for key in names:
        info=meta.state_dict_metadata[key]
        assert info.properties.dtype in (torch.float32,torch.bfloat16)
        state[key.removeprefix('app.model.')]=torch.empty(info.size,dtype=info.properties.dtype,device='cpu')
    data={'app':{'model':state}}
    dcp.load(data,checkpoint_id=d,no_dist=True)
    return data['app']['model']
def check_optim(meta):
    counts=collections.Counter()
    for k in meta.state_dict_metadata:
        if k.startswith('app.optim.state.'):counts[k.split('.')[-1]]+=1
    assert counts['exp_avg']==counts['exp_avg_sq']>0,counts
    return dict(counts)
def convert(d,reference,out,meta,names):
    import torch, safetensors.torch as st
    from safetensors import safe_open
    changes={}
    for file in sorted(set(reference.values())):
        assert re.fullmatch(r'model-\d+-of-\d+\.safetensors',file)
        subset={k:names[k] for k,f in reference.items() if f==file}
        t0=time.monotonic()
        data=load_subset(d,meta,subset.values())
        pack={}
        for k,name in subset.items():
            tensor=data.pop(name.removeprefix('app.model.'))
            # Limit temporary float32 workspace for the largest embedding and vocabulary matrices.
            for block in tensor.view(-1).split(2**23):
                assert torch.isfinite(block).all().item(),k
            pack[k]=tensor.to(dtype=torch.bfloat16).contiguous()
        assert not data
        shard=out/file
        st.save_file(pack,shard,metadata={'format':'pt'})
        with safe_open(shard,framework='pt',device='cpu') as f:
            assert set(f.keys())==set(pack)
            for k,t in pack.items():
                assert torch.equal(t,f.get_tensor(k)),k
        del tensor,block,t,pack
        changes[file]=dict(sha256=digest(shard),bytes=shard.stat().st_size,tensors=len(subset))
        print('DCP to BF16, verified',file,changes[file]['tensors'],round(time.monotonic()-t0,2),'s',flush=True)
    return changes
def main():
    import torch
    os.umask(0o077)
    torch.set_num_threads(8)
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('step',type=int)
    ap.add_argument('--check',action='store_true',help='check metadata, model layout and optimizer presence only')
    args=ap.parse_args()
    assert re.fullmatch(r'r[0-9]+',args.name) and args.step>0
    root=Path(__file__).resolve().parents[1]
    parent=root/'baseline/models/Thinking'
    run=root/'sessions'/args.name
    params=read(run/'params.json')
    d=run/'checkpoints'/str(args.step-1)
    idx='model.safetensors.index.json'
    ref=read(parent/idx)['weight_map']
    pin=read(root/'baseline/evidence/checkpoint-Thinking.json')
    assert digest(parent/idx)==pin['files'][idx]['sha256']
    meta=checkpoint_layout(d,args.step)
    mapping=model_names(meta,ref)
    shapes={k:list(meta.state_dict_metadata[key].size) for k,key in mapping.items()}
    shape_hash=hashlib.sha256(json.dumps(shapes,sort_keys=True).encode()).hexdigest()
    assert shape_hash==pin['shape_sha256']
    optim=check_optim(meta)
    manifest=dict(run=args.name,step=args.step,dcp=str(d),model_tensors=len(mapping),metadata_sha256=digest(d/'.metadata'),
           optimizer=optim,shape_sha256=shape_hash,storage_bytes=sum(x.stat().st_size for x in d.glob('*.distcp')),
           shards=len(list(d.glob('*.distcp'))),parent_revision=pin['revision'])
    print('DCP verified',json.dumps(manifest,sort_keys=True),flush=True)
    if args.check:return
    assert args.step==params['steps'] and int((run/'rc').read_text())==0
    assert len(list((run/'optim').glob(f'{args.step:05d}-rank*.json')))==params['train_dies']
    assert (run/"checkpoint-receipts"/f"{args.step:05d}.json").is_file()
    out=root/'exports'/f'{args.name}-step{args.step}-bf16'
    temp=out.with_name('.'+out.name+'-'+str(os.getpid()))
    assert not out.exists()
    temp.mkdir(parents=True,exist_ok=False)
    manifest['files']=convert(d,ref,temp,meta,mapping)
    for key,fileinfo in pin['files'].items():
        if not key.endswith(('.txt','.json')):continue
        assert Path(key).name==key
        shutil.copyfile(parent/key,temp/key)
        assert digest(temp/key)==fileinfo['sha256']
        manifest['files'][key]=fileinfo
    assert digest(d/'.metadata')==manifest['metadata_sha256']
    manifest['path']=str(out)
    put(temp/'training-provenance.json',manifest)
    temp.rename(out)
    print('EXPORT COMPLETE',out,flush=True)
if __name__=='__main__':main()
