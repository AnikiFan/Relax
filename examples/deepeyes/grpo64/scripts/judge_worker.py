"""Single-Die Qwen3.5-4B evaluator. EFS carries request/response files, never a public endpoint."""
import os, sys, re, time, json, hashlib, traceback, resource
from pathlib import Path
os.umask(0o077)
root=Path(os.environ['WORK'])
folder=root/'queue'
os.chdir(root/'baseline')
sys.path.insert(0,str(Path.cwd()/'scripts'))
from judging import BinaryJudge, messages
from protocol import CFG
run=Path(os.environ['RUN'])
assert os.environ["ASCEND_RT_VISIBLE_DEVICES"]=='0'
assert not any(folder.glob("*.request"))
worker=BinaryJudge()
assert worker.meta['parameters']==4539265536
(run/'judge-meta.json').write_text(json.dumps(worker.meta,sort_keys=True,indent=2))
def commit(dst,obj):
    tmp=dst.with_suffix('.pending')
    with tmp.open('x') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    os.link(tmp,dst)
    tmp.unlink()
commit(run/'ready.json',dict(start=time.time(),hardware=worker.meta['device'],pid=os.getpid()))
print('READY Qwen3.5-4B',worker.meta['device'],flush=True)
n=0
while True:
    files=sorted(folder.glob('*.request'))
    if not files:
        if (run/'finish').is_file():break
        time.sleep(.15)
        continue
    for req in files:
        tag=req.stem
        assert re.fullmatch('[0-9]{19}-[0-9a-f]{32}',tag)
        path=folder/(tag+'.reply')
        if path.exists():
            req.rename(folder/'consumed'/req.name)
            continue
        raw=req.read_bytes()
        data=json.loads(raw)
        model=data.pop("model")
        assert model==CFG['judge']['model']
        assert sorted(data)==['candidate','question','standard']
        decision=worker.verdict(messages(**data))
        assert decision['raw'] in ('0','1')
        result=dict(model=model,raw=decision['raw'],input_sha256=decision['rendered_sha256'],request=tag,elapsed=decision['elapsed'])
        n+=1
        commit(folder/'traces'/(tag+'.json'),dict(request_sha256=hashlib.sha256(raw).hexdigest(),response=decision,model=model))
        commit(path,result)
        req.rename(folder/'consumed'/req.name)
        with (run/'receipt.jsonl').open('a') as f:f.write(json.dumps(dict(tag=tag,elapsed=decision['elapsed'],number=n,
               time=time.time(),tokens=len(decision['input_ids']),peak=decision['peak_bytes']))+'\n')
        if n<=2 or not n%20:print('PROGRESS',n,round(decision['elapsed'],4),flush=True)
print('DONE',n,flush=True)
