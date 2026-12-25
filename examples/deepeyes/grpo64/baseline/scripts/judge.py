"""Read finalized EFS traces, issue one actual judge generation for each and persist the reply."""
from pathlib import Path
import json,time,sys,os,re,gzip,subprocess,socket,importlib.metadata as md
from protocol import CFG, ROOT, RUN, dataset, sha, write
from judging import BinaryJudge, messages, answer_for_judge

model,device_lane,physical=sys.argv[1:4]
assert re.fullmatch(r'Thinking|post-[a-z0-9-]+',model)
assert device_lane in ('0','1')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='0'
subprocess.run(['sha256sum','-c','--quiet','configs/judging.sha256'],check=True)
subprocess.run(['sha256sum','-c','--quiet','evidence/judge.sha256'],check=True)
subprocess.run([sys.executable,'-u','scripts/slot_guard.py','0',physical],check=True)
judge_id=sha((ROOT/'configs/judging.sha256').read_bytes())
generation=sha((ROOT/'configs/generation.sha256').read_bytes())
modelhash=sha((ROOT/'evidence'/f'checkpoint-{model}.json').read_bytes())
base=ROOT/'results'/model
out=base/'judge'
out.mkdir(parents=True,exist_ok=True)
questions={x['id']:x for x in dataset()}
keys={x['id']:x for x in map(json.loads,open('configs/keys.jsonl'))}
assert set(keys)==set(questions)
needed={row+'-'+m for i,row in enumerate(questions) if i%2==int(device_lane) for m in ('direct','tools')}
for p in out.glob('*.json.gz'):
    key=p.name[:-8]
    if key not in needed:continue
    with gzip.open(p,'rt') as f:y=json.load(f)
    assert y['key']==key and y['judge_id']==judge_id and y['modelhash']==modelhash and y['policy_sha256']==sha((base/'policy'/p.name).read_bytes())
    needed.remove(key)
print("JUDGE_PLAN",model,device_lane,len(needed),flush=True)
engine=BinaryJudge()
start=time.time()
write(RUN/'run.json',dict(start=start,model=model,modelhash=modelhash,judge_id=judge_id,host=socket.gethostname(),
                         device_lane=device_lane,judge=engine.meta,items=len(needed),cfg=CFG['judge'],
                         dependencies={m:md.version(m) for m in ('torch','torch-npu','transformers','tokenizers')}))
print('QWEN35_4B_READY',engine.meta['parameters'],engine.meta['precision'],flush=True)
n=0
last=time.time()
while needed:
    ready=sorted({x[:-8] for x in os.listdir(base/'policy') if x.endswith('.json.gz') and not x.startswith('.')}&needed)
    if not ready:
        if time.time()-last>3600:
            raise RuntimeError(f"No new policy completions for 1h. Remaining {len(needed)}")
        time.sleep(5)
        continue
    for key in ready:
        row=key.rsplit('-',1)[0]
        raw=(base/'policy'/(key+'.json.gz')).read_bytes()
        trace=json.loads(gzip.decompress(raw))
        q=questions[row];ref=keys[row]
        assert trace['generation']==generation and trace['modelhash']==modelhash and trace['model']==model
        assert trace['key']==key and trace['uid']==q['uid']==ref['uid']
        candidate,method=answer_for_judge(trace['calls'][-1]['output']['text'])
        chat=messages(q['question'],ref['standard'],candidate)
        decision=engine.verdict(chat)
        rec=dict(key=key,uid=q['uid'],judge_id=judge_id,modelhash=modelhash,policy_sha256=sha(raw),
                 method=method,conversation=chat,response=decision,job=RUN.name)
        filename=key+'.json.gz'
        temp=out/('.'+filename+'-'+RUN.name+'.tmp')
        data=gzip.compress(json.dumps(rec,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode(),compresslevel=3,mtime=0)
        temp.write_bytes(data)
        os.link(temp,out/filename)
        temp.unlink()
        last=time.time()
        needed.remove(key);n+=1
        with (RUN/'completed.jsonl').open('a') as f:
            f.write(json.dumps(dict(key=key,sha256=sha(data),time=last,elapsed=decision['elapsed'],tokens=len(decision['input_ids'])))+'\n')
        if n<=2 or n%32==0 or not needed:
            print('JUDGED',time.strftime('%FT%TZ',time.gmtime()),n,'remaining',len(needed),round(decision['elapsed'],3),flush=True)
write(RUN/'status.json',dict(finished=n,remaining=len(needed),elapsed=time.time()-start))
