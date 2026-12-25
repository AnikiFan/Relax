"""Register read-only, merged HF BF16 weights under a fresh name and keep the parent inference template.
Cannot infer training provenance from weights. The training run and declared parent must be provided by the operator.
"""
from pathlib import Path
import argparse, hashlib,os,re,struct,math,json,sys
root=Path(__file__).resolve().parents[1]
os.chdir(root);os.umask(0o077)
def get(path):return json.loads(path.read_text())
def inspect(rootdir):
    idx=rootdir/'model.safetensors.index.json'
    if idx.exists():
        mapping=get(idx)['weight_map']
        names=sorted(set(mapping.values()))
    else:
        names=['model.safetensors'];mapping=None
    assert names and all(re.fullmatch(r'model(?:-\d+-of-\d+)?\.safetensors',n) for n in names)
    assert set(names)=={p.name for p in rootdir.glob('*.safetensors')},'Use a complete dense checkpoint (merge adapters before export).'
    shapes={};digests={};files={};params=0
    for name in names:
        p=rootdir/name
        before=p.stat()
        with p.open('rb') as f:
            h=hashlib.sha256()
            size=f.read(8);num=struct.unpack('<Q',size)[0];assert 0<num<32*1024**2
            data=f.read(num);h.update(size+data)
            header=json.loads(data);header.pop('__metadata__',None)
            previous=0
            for k,v in sorted(header.items(),key=lambda x:x[1]['data_offsets']):
                i,j=v['data_offsets']
                assert i==previous and j>i and j<=before.st_size-8-num
                assert k not in shapes and (mapping is None or mapping[k]==name)
                assert v['dtype']=='BF16' and j-i==2*math.prod(v['shape'])
                shapes[k]=v['shape'];params+=(j-i)//2;previous=j
                t=hashlib.sha256();n=j-i
                while n>0:
                    block=f.read(min(4*2**20,n));assert block
                    n-=len(block);t.update(block);h.update(block)
                digests[k]=t.hexdigest()
            assert previous+8+num==before.st_size
        assert before.st_mtime_ns==p.stat().st_mtime_ns and p.stat().st_size==before.st_size
        files[name]={'bytes':before.st_size,'sha256':h.hexdigest()}
    assert (mapping is None or mapping.keys()==shapes.keys()) and params==8767123696
    if idx.exists():files[idx.name]={'bytes':idx.stat().st_size,'sha256':hashlib.sha256(idx.read_bytes()).hexdigest()}
    return files,shapes,digests
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('parent',choices=['Thinking'])
    ap.add_argument('model_path',type=Path,help='HF checkpoint with merged full BF16 weights')
    ap.add_argument('label',help='new post-* alias')
    ap.add_argument('--training-run',required=True,help='non-secret training run / step reference')
    ap.add_argument('--validate-only',action='store_true')
    a=ap.parse_args()
    assert re.fullmatch(r"post-[a-z0-9-]{1,31}",a.label) and a.training_run.strip()
    src=a.model_path.resolve(strict=True)
    parent=root/'models'/a.parent
    parent_record=get(root/'evidence'/f'checkpoint-{a.parent}.json')
    dest=root/'models'/a.label
    proof=root/'evidence'/f'checkpoint-{a.label}.json'
    assert src.is_dir() and not dest.exists() and not dest.is_symlink() and not proof.exists()
    assert not (src/'adapter_config.json').exists(), 'A merged checkpoint is required'
    assert (src/'config.json').is_file()
    cfg=get(src/'config.json');before=get(parent/'config.json')
    for k in ('architectures','model_type','image_token_id','video_token_id','tie_word_embeddings'):
        assert cfg.get(k)==before.get(k),('config',k)
    for group,fields in [('text_config','hidden_size intermediate_size num_attention_heads num_hidden_layers num_key_value_heads vocab_size head_dim rms_norm_eps'),
                          ('vision_config','depth hidden_size num_heads patch_size out_hidden_size spatial_merge_size')]:
        for k in fields.split():
            assert cfg[group].get(k)==before[group].get(k),(group,k)
    a_files,a_shapes,a_dig=inspect(parent)
    for n,val in a_files.items():assert val==parent_record['files'][n]
    assert hashlib.sha256(json.dumps(a_shapes,sort_keys=True).encode()).hexdigest()==parent_record['shape_sha256']
    if src==parent.resolve():files,shapes,dig=a_files,a_shapes,a_dig
    else:files,shapes,dig=inspect(src)
    assert shapes==a_shapes
    changed=sorted(k for k in dig if dig[k]!=a_dig[k])
    meta={n:v for n,v in parent_record['files'].items() if n.endswith(('.json','.txt')) and n!='model.safetensors.index.json'}
    for n,v in meta.items():assert hashlib.sha256((parent/n).read_bytes()).hexdigest()==v['sha256']
    out=dict(parent=a.parent,parent_revision=parent_record['revision'],declared_training_run=a.training_run,
        model_path=str(src),tensors=len(shapes),changed_tensors=len(changed),changed_names=changed,metadata_from=a.parent,
        shape_sha256=parent_record['shape_sha256'],source_config_sha256=hashlib.sha256((src/'config.json').read_bytes()).hexdigest(),
        files={**meta,**files},label=a.label)
    print(a.label,'tensors',len(shapes),'changed',len(changed),'validate_only',a.validate_only,flush=True)
    if a.validate_only:return
    assert changed,'Weights are identical to the baseline'
    dest.mkdir()
    for n in files:(dest/n).symlink_to(src/n)
    for n in meta:(dest/n).symlink_to(parent/n)
    with proof.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2);f.write('\n')
    print('registered',dest,'evidence',proof)
if __name__=='__main__':main()
