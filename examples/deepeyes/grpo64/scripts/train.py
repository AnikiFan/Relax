"""Run upstream Relax within an isolated, local Ray cluster."""
from pathlib import Path
import json,os,sys,time, socket
import rl_events
run=Path(os.environ['RUN'])
cfg=json.loads((run/'params.json').read_bytes())
n=cfg['train_dies']
start=time.time()
def note(phase,**kw):
    obs=dict(phase=phase,elapsed=round(time.time()-start,2),**kw)
    print('PHASE',obs,flush=True)
    with (run/'phases.jsonl').open('a') as f:f.write(json.dumps(obs)+'\n')
    rl_events.emit(0,{'startup/'+phase:obs['elapsed']})
note('parse_start',pid=os.getpid())
from relax.entrypoints import train
from relax.utils.arguments import parse_args
from relax.backends.fsdp_turbo.turbo_config_utils import load_turbo_config,validate_turbo_config
from relax.utils.utils import post_process_env
from relax.utils.misc import load_function
from transformers import AutoConfig
import torch, ray, yaml
from ray import serve
args=parse_args()
snap={k:getattr(args,k,None) for k in ('train_backend','resource','lr','weight_decay','adam_beta1','adam_beta2','eps_clip','eps_clip_high',
     'use_tis','temperature','global_batch_size','rollout_batch_size','n_samples_per_prompt','custom_rm_path','custom_prompt_path',
     'custom_generate_function_path','hf_checkpoint','advantage_estimator','rollout_num_gpus_per_engine','rollout_max_context_len',
     'rollout_max_response_len','rollout_max_prompt_len','max_turns','max_tokens_per_gpu','micro_batch_size','save','save_interval',
     'sglang_max_total_tokens','data_source_path','max_staleness','num_rollout','use_streaming_dataset','rollout_temperature',
     'sglang_device','sglang_attention_backend','v1_trajectory_tokens','eval_interval','distributed_backend',
     'load','start_rollout_id','distributed_timeout_minutes','no_load_optim','no_save_optim','offload_train','offload_rollout')}
(run/'parsed.json').write_text(json.dumps(snap,default=str,indent=2)+'\n')
assert args.train_backend=='fsdp_turbo' and args.colocate and args.advantage_estimator=='grpo'
assert args.resource['actor']==[1,n] and args.resource['rollout']==[1,n]
assert args.global_batch_size==cfg['batch_size']==args.rollout_batch_size*args.n_samples_per_prompt
assert args.num_rollout==cfg['steps'] and args.rollout_num_gpus_per_engine==cfg['rollout_tp']
assert not args.eval_interval and not args.eval_prompt_data
assert args.sglang_device=='npu' and args.sglang_attention_backend=='ascend'
assert args.distributed_backend=='hccl' and args.max_staleness==0
assert args.micro_batch_size==1 and not args.max_tokens_per_gpu
assert args.rollout_max_context_len==28672 and args.rollout_max_prompt_len==8192 and args.rollout_max_response_len==10240
assert args.custom_rm_path=='examples.deepeyes.training_v1.reward_func'
assert args.use_tis and args.lr==1e-6 and args.kl_coef==args.entropy_coef==0
if cfg.get('resume_from'):
    assert args.start_rollout_id==cfg['resume_step'] and Path(args.load).parent.name==cfg['resume_from']
    assert not args.no_load_optim and not args.no_save_optim
if cfg.get('checkpoint_staging'):
    assert args.save==(run/'staging-path.txt').read_text().strip()
    assert args.distributed_timeout_minutes==cfg['distributed_timeout_minutes']
base=Path(os.environ['RELAXROOT'])
assert Path(train.__file__).is_relative_to(base)
for key in ('custom_rm_path','custom_prompt_path','custom_generate_function_path'):
    hook=load_function(getattr(args,key))
    assert Path(sys.modules[hook.__module__].__file__).is_relative_to(base)
turbo=load_turbo_config(args.turbo_config)
validate_turbo_config(turbo)
hf=AutoConfig.from_pretrained(args.hf_checkpoint,local_files_only=True)
assert hf.model_type=='qwen3_vl' and hf.text_config.num_hidden_layers==36
note('validated',model_type=hf.model_type,updates=cfg['steps'],group=cfg['samples_per_prompt'])
if os.environ.get('CHECK_ONLY')=='1':sys.exit(0)
runtime_env=post_process_env(args,yaml.safe_load((base/'configs/env.yaml').read_text()))
for k in ('RL_RUN','DEEPEYES_ORIGINALS','DEEPEYES_V1_JUDGE_URL','RL_BATCH'):
    assert runtime_env['env_vars'][k]==os.environ[k]
assert not ray.is_initialized() and not os.environ.get('RAY_ADDRESS')
with socket.socket() as sk:sk.bind(('127.0.0.1',8000))
try:
    ray.init(address='local',include_dashboard=False,num_cpus=12*n,object_store_memory=24*1024**3,
             _temp_dir='/tmp/deepgrpo-'+str(os.getpid()),_node_ip_address='127.0.0.1',
             log_to_driver=True,runtime_env=runtime_env,namespace='deep-grpo-'+str(os.getpid()))
    resources=ray.cluster_resources()
    note('ray_ready',npu=resources.get('NPU'),cpus=resources.get('CPU'))
    assert resources.get('NPU')==n
    rl_events.emit(0,{'system/dies':n,'system/cpus':resources['CPU']})
    serve.start(http_options={'host':'127.0.0.1','port':8000})
    note('enter_relax')
    train.main(args)
    note('train_returned')
finally:
    if ray.is_initialized():ray.shutdown()
note('complete')
