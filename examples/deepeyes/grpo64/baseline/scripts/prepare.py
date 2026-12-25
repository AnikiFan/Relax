"""Freeze the official DeepEyes v1 prompts, benchmark ordering and image IDs. No policy or judge inference."""
from pathlib import Path
import json, ast, hashlib, os, re, collections
from PIL import Image

root = Path(__file__).resolve().parents[1]
os.chdir(root)

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def put(path, text):
    b = text.encode()
    p = Path(path)
    if p.exists():
        assert p.read_bytes() == b, p
        return
    p.write_bytes(b)

def dumps(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)

def dump(path, obj):
    put(path,json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)+'\n')

def prepare():
    spec=json.loads(Path('configs/prompts.json').read_bytes())
    rows, keys, seen = [], [], {}
    summary = {}
    for d,n in [('vstar',191),('hr4',800),('hr8',800)]:
        queue=list(map(json.loads,open(f'data/{d}-queue.jsonl')))
        answer=list(map(json.loads,open(f'data/{d}-key.jsonl')))
        assert len(queue)==len(answer)==n
        for i,(r,a) in enumerate(zip(queue,answer,strict=True)):
            assert a['uid']==r['uid'] and a['index']==i and a['dataset']==d
            assert a['gold'] in a['options']
            img = Path(r['image'])
            if str(img) not in seen:
                assert sha(img.read_bytes())==r['sha256']
                with Image.open(img) as im:
                    assert list(im.size)==r['size']
                seen[str(img)]=r['sha256']
            assert seen[str(img)]==r['sha256']
            if d=='vstar':
                question = re.split(r'\n\(A\)\s',r['prompt'],1)[0]
                choices = dict(re.findall(r'^\(([A-D])\)\s*(.*)$',r['prompt'],re.M))
                assert question and choices==a['options']
            else:
                question=a['source']
                choices=a['options']
                assert r['prompt']==question.strip()+'\n'+''.join(f'{l}. {v}\n' for l,v in choices.items())+'Answer the option letter directly.'
            option_text = '\n'+''.join(f'{i}. {choices[i]}\n' for i in sorted(choices))
            content=spec['qa'].format(question=question,options=option_text)
            uid=f'{d}-{i:04d}'
            rows.append(dict(id=uid,uid=r['uid'],dataset=d,index=i,image=str(img),size=r['size'],
                             sha256=r['sha256'],question=content,group=a['base'],task=a['task']))
            keys.append(dict(id=uid,uid=r['uid'],standard=a['gold']+'. '+choices[a['gold']]))
        summary[d]=dict(rows=n,groups=len({a['base'] for a in answer}),images=len({r['sha256'] for r in queue}),
                        category=dict(collections.Counter(a['task'] for a in answer)))
    assert len(set(x['uid'] for x in rows))==1791
    put('configs/questions.jsonl',''.join(dumps(r)+'\n' for r in rows))
    put('configs/keys.jsonl',''.join(dumps(r)+'\n' for r in keys))
    put('configs/images.sha256',''.join(v+'  '+k+'\n' for k,v in sorted(seen.items())))
    dump('evidence/corpus.json',summary)
    print(summary)
if __name__=='__main__':prepare()
