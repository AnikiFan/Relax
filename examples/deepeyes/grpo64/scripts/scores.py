"""Audit the complete paired policy and judge files without rejudging answers."""
import gzip, json, re, sys
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parents[1]/'baseline'
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
generation = digest(root/'configs/generation.sha256')
judge = digest(root/'configs/judging.sha256')
assert re.fullmatch('post-[a-z0-9-]+', sys.argv[1])
models = ['Thinking', sys.argv[1]]
pins = {m:digest(root/'evidence'/f'checkpoint-{m}.json') for m in models}
rows = {q['id']:q for q in map(json.loads, (root/'configs/questions.jsonl').read_text().splitlines())}
assert len(rows) == 1791
for dataset, n in [('vstar',191), ('hr4',800), ('hr8',800)]:
    for mode in ['direct','tools']:
        hits = [0,0]
        for i in range(n):
            q = rows[f'{dataset}-{i:04d}']
            key = q['id']+'-'+mode
            for j, model in enumerate(models):
                base = root/'results'/model
                policy = (base/'policy'/(key+'.json.gz')).read_bytes()
                trace = json.loads(gzip.decompress(policy))
                with gzip.open(base/'judge'/(key+'.json.gz')) as f:
                    rec = json.load(f)
                assert trace['key']==rec['key']==key and trace['uid']==rec['uid']==q['uid']
                assert trace['model']==model and rec['modelhash']==trace['modelhash']==pins[model]
                assert trace['generation']==generation and rec['judge_id']==judge
                assert rec['policy_sha256']==sha256(policy).hexdigest()
                raw = rec['response']['raw']
                assert raw in ('0','1')
                hits[j] += int(raw)
        print(dataset, mode, f'{hits[0]}/{n} -> {hits[1]}/{n}', f'{100*(hits[1]-hits[0])/n:+.3f} pp')
