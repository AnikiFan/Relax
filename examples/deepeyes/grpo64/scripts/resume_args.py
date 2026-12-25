"""Require the exact, published sampler and policy state before passing a prior DCP root to Relax."""
import json,pathlib,re,sys,hashlib
from pathlib import Path
def load(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def parents(root,cfg):
    if not cfg.get('resume_from'):
        assert not cfg.get('resume_step')
        return None
    name=cfg['resume_from']
    assert re.fullmatch(r'r[0-9]+',name)
    step=int(cfg['resume_step'])
    assert 0<step<cfg['steps']
    run=root/'sessions'/name
    assert (run/'rc').is_file()
    prev=load(run/'params.json')
    for field in ['batch_size','prompts','samples_per_prompt','data','lr','weight_decay','precision','resize',
                  'max_turns','max_context','max_prompt_len','response_budget','training_backend','train_dies']:
        assert prev[field]==cfg[field],field
    receipt=load(run/'checkpoint-receipts'/f'{step:05d}.json')
    assert receipt['step']==step and receipt['rollout_sample_index']==step*cfg['batch_size']
    directory=run/'checkpoints'
    for path in [directory,directory/str(step-1)]:assert int((path/'latest_checkpointed_iteration.txt').read_text())==step-1
    state=directory/'dataset'/f'global_dataset_state_dict_{step-1}.pt'
    assert digest(state)==receipt['dataset_sha256']
    assert digest(directory/str(step-1)/'.metadata')==receipt['meta_sha256']
    assert max(int(p.name) for p in directory.iterdir() if p.name.isdecimal())==step-1
    assert all((directory/str(step-1)/k).is_file() and (directory/str(step-1)/k).stat().st_size==v for k,v in receipt['shards'].items())
    return directory
if __name__=='__main__':
    output=parents(Path(sys.argv[1]),load(Path(sys.argv[2])))
    if output is not None:print(output)
