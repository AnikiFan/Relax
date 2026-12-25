"""Build the run's private training checkout. Do not edit the baseline or installed packages."""
import difflib, os, shutil, subprocess, sys
from pathlib import Path
root=Path(os.environ['WORK'])
run=Path(os.environ['RUN'])
source=root/'baseline/training/upstream'
out=Path(os.environ['RELAXROOT'])
assert not out.exists() and out.parent==Path(os.environ['TMPDIR'])
shutil.copytree(source,out,ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
def patch(name,changes):
    dest=out/name
    data=dest.read_text()
    updated=data
    for old,new in changes:
        assert updated.count(old)==1,(name,old[:98],updated.count(old))
        updated=updated.replace(old,new)
    compile(updated,name,'exec')
    dest.write_text(updated)
    with (run/'runtime.patch').open('a') as f:
        f.writelines(difflib.unified_diff(data.splitlines(True),updated.splitlines(True),fromfile='a/'+name,tofile='b/'+name))

patch('relax/utils/utils.py',[('serve_url = f"http://{head_ip}:{8000}{route_prefix}"','serve_url = f"http://127.0.0.1:8000{route_prefix}"')])
patch('relax/utils/tracking_utils.py',[('def log(args, metrics, step_key: str):','def log(args, metrics, step_key: str):\n    from rl_events import observed\n    observed(metrics, step_key)')])
anchor='                self.optimizer.step()\n                if self.lr_scheduler is not None:'
sync='            with timer("update_weights"):\n                self.update_weights()'
import json
extra=[]
cfg=json.loads((run/'params.json').read_bytes())
if 'host_nll_threshold' in cfg:
    threshold=int(cfg['host_nll_threshold'])
    assert threshold>=8192 and cfg['precision'].startswith('BF16') and not cfg.get("entropy_coef")
    original='    shifted_logits = logits[:, :-1]  # view [B, T-1, V]'
    prefix=f'''    if torch.is_grad_enabled() and logits.requires_grad and logits.shape[1]>={threshold}:
        # This run uses a single padded sequence, unsharded vocabulary and no entropy bonus.
        from rl_nll import single_sequence_nll
        if entropy_stash is not None:
            entropy_stash["entropy"] = _flat_logits_entropy(
                logits[0,:-1],input_ids[0,1:],temperature).reshape(1,-1)
        return single_sequence_nll(logits,input_ids,temperature,_NLL_CHUNK_ROWS)
'''
    patch("relax/backends/fsdp_turbo/model_utils.py",[(original,prefix+original)])
    shutil.copyfile(run/'scripts'/'rl_nll.py',out/'rl_nll.py')
if 'actor_allocator_fraction' in cfg:
    frac=cfg['actor_allocator_fraction']
    assert isinstance(frac,float) and 0.7<=frac<=0.95
    after='        super().init(args, role, with_ref=with_ref, with_opd_teacher=with_opd_teacher)'
    extra.append((after,after+f'''
        import torch_npu
        torch_npu.npu.set_per_process_memory_fraction({frac})
        cap=torch_npu.npu.get_per_process_memory_fraction()
        print("ACTOR_ALLOCATOR_FRACTION",dist.get_rank(),cap,flush=True)
        from rl_events import emit
        emit(0,{{f"allocator/rank_{{dist.get_rank()}}_target_fraction":{frac},
                f"allocator/rank_{{dist.get_rank()}}_observed_fraction":float(cap)}})'''))
patch('relax/backends/fsdp_turbo/actor.py',extra+[
    (anchor,anchor.replace('                if self.lr_scheduler','                from rl_events import after_step\n                after_step(self.turbo,rollout_id+1,grad_norm_value)\n                if self.lr_scheduler')),
    (sync,sync+'\n                from rl_events import on_sync\n                on_sync(rollout_id+1,self.weight_updater)')])
anchor='    return dict(score=0.8*acc+0.2*fmt+1.2*tool, acc=acc, format=fmt, tool=tool, judge_response=reply["raw"])'
patch('examples/deepeyes/training_v1.py',[(anchor,'    from rl_events import save_response\n    return save_response(sample,payload,reply,'+anchor.split('return ')[1]+')')])
anchor='            _update_routed_experts(sample, meta_info, args)'
patch('examples/deepeyes/rollout.py',[(anchor,anchor+'\n            if "weight_version" in meta_info:\n                sample.weight_versions.append(str(meta_info["weight_version"]))')])
shutil.copyfile(run/'scripts'/'rl_events.py',out/'rl_events.py')
print('Prepared verified Relax training checkout',out)
