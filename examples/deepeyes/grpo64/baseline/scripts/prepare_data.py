"""Create label-free generation queues, with a separate answer key and exact image checksums."""
import json,sys,re,base64,hashlib,io,collections,os,math,random
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS=300_000_000
os.chdir(Path(__file__).resolve().parents[1])
def sha(b):return hashlib.sha256(b).hexdigest()
def put(p,b):
    if p.is_file():assert p.read_bytes()==b,p
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as fp:fp.write(b)
def dump(p,rows):
    put(Path(p),''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in rows).encode())
def assemble(name):
    j=[]
    lookup=[]
    def add(idx,path,ref,pic,prompt,label,sub,group,rotation,options,src):
        assert isinstance(label,str) and label in options,(name,idx,label)
        uid=sha((name+'\n'+str(idx)+'\n'+ref+'\n'+prompt).encode())[:20]
        j.append(dict(uid=uid,image=str(path),sha256=ref,size=list(pic.size),prompt=prompt))
        lookup.append(dict(uid=uid,dataset=name,index=idx,task=sub,base=group,rotation=rotation,options=options,gold=label,source=src))
    if name=='vstar':
        for s in open('data/test_questions.jsonl'):
            r=json.loads(s)
            p=Path('data/vstar')/r['image']
            opts=dict(re.findall(r'^\(([A-D])\)\s*(.*)$',r['text'],re.M))
            i=int(r['question_id']);raw=p.read_bytes()
            add(i,p,sha(raw),Image.open(io.BytesIO(raw)),r['text'],r['label'],r['category'],i,None,opts,r['image'])
        assert len(j)==191 and [a['index'] for a in lookup]==list(range(191))
    else:
        import pyarrow.parquet as pq
        fn='data/hr_bench_'+name[2:]+'k.parquet'
        f=pq.ParquetFile(fn)
        assert f.metadata.num_rows==800
        for base,batch in enumerate(f.iter_batches(batch_size=4,use_threads=False)):
            rows=batch.to_pylist()
            assert len(rows)==4
            assert len(set(s['question'] for s in rows))==1
            assert len(set(s['category'] for s in rows))==1
            assert all(s['image']==rows[0]['image'] for s in rows)
            img=rows[0]['image']
            b=base64.b64decode(img)
            pic=Image.open(io.BytesIO(b));ref=sha(b)
            p=Path('data')/name/(ref+'.'+(pic.format.lower().replace('jpeg','jpg')))
            put(p,b)
            assert set(s['answer'] for s in rows)==set('ABCD')
            assert len({s[s['answer']] for s in rows})==1
            for k,s in enumerate(rows):
                idx=4*base+k
                assert s['index']==idx and int(s['cycle_category'])==k
                opt={l:s[l] for l in 'ABCD'}
                assert all(isinstance(x,str) and x.strip() for x in opt.values())
                prompt=s['question'].strip()+'\n'+''.join(f'{l}. {v}\n' for l,v in opt.items())+'Answer the option letter directly.'
                add(idx,p,ref,pic,prompt,s['answer'],s['category'],base,k,opt,s['question'])
    assert len({x['uid'] for x in j})==len(j)
    dump('data/'+name+'-key.jsonl',lookup)
    dump('data/'+name+'-queue.jsonl',j)
    sizes=sorted(math.prod(x['size']) for x in j)
    print(name,len(j),'files',len(set(x['image'] for x in j)),'pixel minimum, median, maximum',sizes[0],sizes[len(j)//2],sizes[-1],
          'over default max',sum(x>16777216 for x in sizes),'task',collections.Counter(x['task'] for x in lookup))
if __name__=='__main__':
    for name in sys.argv[1:]:
        assert name in ('vstar','hr4','hr8')
        assemble(name)
