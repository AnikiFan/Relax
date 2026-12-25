"""Use Relax's actual processor, dataset row builder and DeepEyes rollout without a training actor."""
from pathlib import Path
from argparse import ArgumentParser
import json, os, hashlib, random

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'configs/protocol.json').read_text())
PROMPTS = json.loads((ROOT/'configs/prompts.json').read_text())
RUN = Path(os.environ.get('RUN',ROOT/'logs'))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,default=str)+'\n')

def dataset():
    return [json.loads(x) for x in (ROOT/'configs/questions.jsonl').read_text().splitlines()]

def make(model,port,concurrency=8):
    import numpy as np, torch, yaml
    from relax.utils.arguments import get_slime_extra_args_provider
    from relax.engine.rollout import sglang_rollout as sg
    from examples.deepeyes import rollout as roll, env_v1, vision_v1
    from relax.utils.data.data_utils import process_raw_sample
    from relax.utils.misc import load_function
    for m in (sg,roll,env_v1,vision_v1):
        assert Path(m.__file__).resolve().is_relative_to(ROOT/'upstream')
    seed=CFG['seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    parser=get_slime_extra_args_provider()(ArgumentParser(allow_abbrev=False,conflict_handler='resolve'))
    cli=['--rollout-num-gpus-per-engine','2','--rollout-num-gpus','2','--input-key','prompt',
         '--metadata-key','extra_info','--apply-chat-template','--multimodal-keys','{"image":"images"}',
         '--custom-generate-function-path','examples.deepeyes.rollout.generate',
         '--custom-prompt-path','examples.deepeyes.vision_v1.prepare_row',
         '--custom-config-path',str(ROOT/'upstream/examples/deepeyes/deepeyes_v1.yaml'),
         '--rollout-max-context-len',str(CFG['decode']['context']),'--rollout-max-response-len','10240',
         '--rollout-max-prompt-len','16384','--rollout-temperature','0','--rollout-seed',str(seed)]
    args,unknown=parser.parse_known_args(cli)
    assert not unknown,unknown
    for k,v in yaml.safe_load(Path(args.custom_config_path).read_text()).items():
        setattr(args,k,v)
    assert args.eval_custom_prompt_path==args.custom_prompt_path
    assert load_function(args.custom_generate_function_path) is roll.generate
    assert load_function(args.custom_prompt_path) is vision_v1.prepare_row
    assert args.normalize_bbox and vision_v1.FOLLOWUP==PROMPTS['user_tools']
    args.hf_checkpoint=str(ROOT/'models'/model)
    args.sglang_router_ip='127.0.0.1'
    args.sglang_router_port=port
    args.sglang_server_concurrency=concurrency
    args.sglang_dp_size=1
    args.sglang_enable_deterministic_inference=False
    args.encode_max_workers=3
    args.max_turns=CFG['policy']['tools']['max_turns']
    state=sg.GenerateState(args)
    ip=state.processor.image_processor
    assert ip.patch_size==16 and ip.merge_size==2 and ip.size.shortest_edge==65536 and ip.size.longest_edge==16777216
    assert not args.partial_rollout and not args.use_rollout_routing_replay and not args.apply_chat_template_kwargs
    write(RUN/'relax-args.json',cli)
    return args,state,roll

def make_raw(row,mode):
    assert mode in CFG['policy']
    text=row['question']+PROMPTS['user_'+mode]
    return dict(prompt=[{'role':'system','content':PROMPTS['system_'+mode]},
                        {'role':'user','content':'<image>'+text}],
                images=[str(ROOT/row['image'])],
                extra_info=dict(final_dataset=row['dataset'],final_protocol=mode,uid=row['uid']))

def sample_for(row,mode,state):
    from relax.utils.data.data_utils import process_raw_sample
    from examples.deepeyes.vision_v1 import prepare_row
    sample=process_raw_sample(make_raw(row,mode),state.tokenizer,state.processor,
          prompt_key='prompt',multimodal_keys={'image':'images'},metadata_key='extra_info',
          apply_chat_template=True,custom_prompt_func=prepare_row)
    assert sample.label is None and set(sample.metadata)=={'final_dataset','final_protocol','uid','v1_dims','v1_source'}
    assert sample.prompt.endswith('<|im_start|>assistant\n<think>\n')
    assert sample.prompt.count('<|image_pad|>')==1
    assert list(sample.multimodal_inputs['images'][0].size)==list(sample.metadata['v1_dims']['model_wh'])
    return sample

def sampling(dataset):
    dec=CFG['decode']
    options={k:dec[k] for k in ('temperature','top_p','top_k','skip_special_tokens','no_stop_trim','spaces_between_special_tokens')}
    options.update(max_new_tokens=dec['max_new_tokens'][dataset],stop=dec['stop'][dataset],stop_token_ids=None)
    return options
