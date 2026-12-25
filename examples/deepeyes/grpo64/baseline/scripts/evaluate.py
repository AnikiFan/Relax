"""Label-blind DeepEyes final-set inference. One irrevocable, complete trace per item."""
import asyncio, base64, collections, copy, gzip, hashlib, importlib.metadata as md
import os, sys, json, time, re, traceback, socket, io
from contextvars import ContextVar
from pathlib import Path
import httpx
from PIL import Image
from protocol import ROOT, RUN, CFG, dataset, make, sample_for, sampling, write, sha

active = ContextVar('active_trace')
def read(p):
    return p.read_text().strip()
def encode(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def append(path,obj):
    with path.open('ab') as f:f.write(encode(obj)+b'\n')
def store_once(path,obj):
    temp=path.with_name('.'+path.name+'-'+RUN.name+'.tmp')
    b=gzip.compress(encode(obj),compresslevel=3,mtime=0)
    temp.write_bytes(b)
    os.link(temp,path)
    temp.unlink()
    return sha(b)
def image_signature(b64):
    b=base64.b64decode(b64,validate=True)
    with Image.open(io.BytesIO(b)) as im:
        assert im.mode=='RGB' and im.format=='PNG'
        w,h=im.size
    assert w%32==h%32==0
    return {'size':[w,h],'tokens':w*h//1024,'sha256':sha(b),'bytes':len(b)}
def verifications(t,sample):
    calls=t['calls']
    traces=sample.metadata['rollout_traces']
    assert len(calls)==len(traces)==sample.metadata['rollout_turns']>0
    assert len(calls)<=CFG['policy'][t['mode']]['max_turns']
    assert sample.status.value in ('completed','truncated')
    assert len(sample.loss_mask)==len(sample.rollout_log_probs)==sample.response_length
    init=len(sample.tokens)-sample.response_length
    assert init==calls[0]['output']['meta_info']['prompt_tokens']
    assert sum(sample.loss_mask)==sum(c['output']['meta_info']['completion_tokens'] for c in calls)
    assert calls[0]['images'][0]['size']==list(t['dims']['model_wh'])
    previous=[]
    for n,(c,trace) in enumerate(zip(calls,traces,strict=True)):
        pay=c['payload']
        before=pay['input_ids']
        meta=c['output']['meta_info']
        assert meta['prompt_tokens']==len(before)-len(c['images'])+sum(p['tokens'] for p in c['images'])
        assert before==sample.rollout_tokens[:len(before)]
        assert before[:len(previous)]==previous
        previous=before+c['output']['output_ids']
        assert previous==sample.rollout_tokens[:len(previous)]
        assert trace['inference']['output']['response_text']==c['output']['text']
        if n:
            assert c['images'][:-1]==calls[n-1]['images']
            info=traces[n-1]['env_step']['info']
            assert info['tool_executed'] and c['images'][-1]['size']==list(info['crop']['model_wh'])
    assert t['mode']=='tools' or len(calls)==1
    info_list=[u.get('env_step',{}).get('info',{}) for u in traces]
    return dict(turns=len(calls),executed=sum(bool(u.get('tool_executed')) for u in info_list),
                failed=sum(u.get('status')=='failed' for u in info_list),
                prompt_tokens=init,generated=sum(sample.loss_mask),image_tokens=calls[0]['images'][0]['tokens'],
                status=sample.status.value,stop=sample.metadata['rollout_stop_reason'])
async def main():
    service,lane=sys.argv[1:3]
    plan=json.loads((ROOT/'configs/shards.json').read_text())[lane]
    job=ROOT/'jobs'/service
    model=read(job/'model')
    assert re.fullmatch('Thinking|post-[a-z0-9-]+',model)
    assert socket.gethostname()==read(job/'host')==read(RUN/'host')
    port=int(read(job/'port'))
    assert plan['port']==port and plan['mask'].split(',')[0]==os.environ['ASCEND_RT_VISIBLE_DEVICES']
    generation=sha((ROOT/'configs/generation.sha256').read_bytes())
    modelhash=sha((ROOT/'evidence'/f'checkpoint-{model}.json').read_bytes())
    directory=ROOT/'results'/model/'policy'
    directory.mkdir(parents=True,exist_ok=True)
    rows={x['id']:x for x in dataset()}
    assigned=plan['ids']
    pending=[]
    for key in assigned:
        target=directory/(key+'.json.gz')
        if target.exists():
            with gzip.open(target,'rt') as f:old=json.load(f)
            assert old['key']==key and old['modelhash']==modelhash and old['generation']==generation
        else:pending.append(key)
    count=len(pending)
    print("PLAN",service,lane,len(assigned),count,flush=True)
    concurrency=8
    args,state,roll=make(model,port,concurrency)
    from relax.utils import http_utils as http
    http.init_http_client(args)
    sample_source=state.post_generate
    endpoint=f'http://127.0.0.1:{port}'
    async with httpx.AsyncClient(trust_env=False,timeout=60) as client:
        info=(await client.get(endpoint+'/get_model_info')).raise_for_status().json()
        assert Path(info['model_path']).resolve()==(ROOT/'models'/model).resolve()
        write(RUN/'policy-info.json',info)
    cfg=dict(start=time.time(),model=model,modelhash=modelhash,generation=generation,service=service,
             host=socket.gethostname(),lane=lane,port=port,pending=pending,concurrency=concurrency,
             dependencies={m:md.version(m) for m in ('torch','torch-npu','transformers','sglang','Pillow','pyarrow','numpy','httpx')})
    write(RUN/'run.json',cfg)
    async def post(url,payload,**kw):
        t=active.get()
        assert url==endpoint+'/generate' and payload['return_logprob']
        images=await asyncio.to_thread(lambda:list(map(image_signature,payload['image_data'])))
        sent=dict(time=time.time(),images=images,payload=copy.deepcopy({k:v for k,v in payload.items() if k!='image_data'}))
        t['calls'].append(sent)
        try:
            output=await asyncio.wait_for(sample_source(url,payload,**kw),timeout=2400)
        except httpx.HTTPStatusError as exc:
            (RUN/(t['key']+'.http-error')).write_bytes(exc.response.content)
            raise
        sent.update(output=output,finished=time.time())
        meta=output['meta_info']
        assert meta['finish_reason']['type'] in ('stop','length'),meta['finish_reason']
        assert len(output['output_ids'])==meta['completion_tokens']>0
        assert output['output_ids']==[a[1] for a in meta['output_token_logprobs']]
        assert meta['image_tokens']==sum(p['tokens'] for p in images)
        assert meta.get('weight_version')=='default'
        return output
    state.post_generate=post
    left=collections.deque(pending)
    finished=0
    errors=[]
    async def one(key):
        nonlocal finished
        uid,mode=key.rsplit('-',1)
        row=rows[uid]
        trace=dict(key=key,model=model,modelhash=modelhash,generation=generation,job=RUN.name,service=service,lane=lane,
                   uid=row['uid'],source_sha256=row['sha256'],mode=mode,start=time.time(),calls=[])
        context=active.set(trace)
        try:
            sample=await asyncio.to_thread(sample_for,row,mode,state)
            trace['dims']=sample.metadata['v1_dims']
            trace['prompt']=sample.prompt
            result=await roll.generate(args,sample,sampling(row['dataset']))
            trace.update(traces=result.metadata['rollout_traces'],rollout_tokens=result.rollout_tokens,
                         loss_mask=result.loss_mask,expanded_tokens_sha256=sha(encode(result.tokens)),response=result.response)
            trace['stats']=verifications(trace,result)
            trace['finished']=time.time()
            digest=await asyncio.to_thread(store_once,directory/(key+'.json.gz'),trace)
            compact=dict(key=key,time=trace['finished'],elapsed=trace['finished']-trace['start'],sha256=digest,**trace['stats'])
            append(RUN/'completed.jsonl',compact)
            finished+=1
            if finished<=4 or finished%8==0 or finished==count:
                print("DONE",time.strftime("%FT%TZ",time.gmtime()),lane,finished,count,key,compact['turns'],compact['generated'],flush=True)
        except Exception as exc:
            errors.append(key)
            traceback.print_exc()
            store_once(RUN/('failed-'+key+'.json.gz'),trace)
            print('INCOMPLETE',key,type(exc).__name__,flush=True)
        finally:
            active.reset(context)
    async def worker():
        while left and not errors:
            await one(left.popleft())
    try:
        await asyncio.gather(*(worker() for _ in range(concurrency)))
    finally:
        await http._http_client.aclose()
    write(RUN/'status.json',dict(finished=finished,planned=count,errors=errors,elapsed=time.time()-cfg['start']))
    assert finished==count and not errors,(finished,count,errors)
if __name__=='__main__':asyncio.run(main())
