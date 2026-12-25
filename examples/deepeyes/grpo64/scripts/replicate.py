"""Copy a completed, local Relax DCP to EFS and verify its bytes on a separate host before publication."""
import argparse, concurrent.futures, hashlib, json, os, re, socket, sys, time, uuid
from pathlib import Path
import rl_events
os.umask(0o077)
ROOT=Path(__file__).resolve().parents[1]
def get(path):return json.loads(path.read_bytes())
def text(path):return path.read_text().strip()
class CheckpointCopyMismatch(Exception):
    pass
def read_digest(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(4*1024*1024):digest.update(chunk)
    return digest.hexdigest()
def copy(src,dst):
    for attempt in range(6):
        try:
            return transfer(src,dst)
        except CheckpointCopyMismatch as exc:
            assert re.fullmatch(r'\.\d+\.[a-f0-9]{32}',dst.parent.name)
            assert dst.parent.parent.name=='checkpoints' and not dst.is_symlink() and dst.is_file()
            quarantine=dst.parent.parent.parent/'quarantine'
            quarantine.mkdir(exist_ok=True)
            path=quarantine/(dst.parent.name[1:]+'.'+uuid.uuid4().hex+'-'+dst.name)
            assert not path.exists() and not quarantine.is_symlink()
            dst.rename(path)
            print('Isolated uncommitted replica',path.name,exc,flush=True)
            if attempt==5:raise
        except BlockingIOError as exc:
            print('Retrying EFS partial write',dst.name,attempt+1,'errno',exc.errno,flush=True)
            if attempt==5:raise
            time.sleep(3+attempt*6)
def transfer(src,dst):
    assert src.is_file() and not src.is_symlink()
    ref=src.stat()
    digest=hashlib.sha256()
    count=0
    mode='xb'
    with src.open('rb',buffering=0) as rf:
        if dst.exists():
            assert dst.is_file() and not dst.is_symlink()
            used=dst.stat().st_size
            assert 0<=used<=ref.st_size
            mode='ab'
            # Only resume inside an unpublished staging directory. A second host reads all bytes before promotion.
            while count<used:
                chunk=rf.read(min(4*1024*1024,used-count))
                if not chunk:raise IOError('Truncated local checkpoint')
                digest.update(chunk);count+=len(chunk)
            actual=read_digest(dst)
            assert ref.st_mtime_ns==src.stat().st_mtime_ns and used==dst.stat().st_size
            if actual!=digest.hexdigest():
                raise CheckpointCopyMismatch(used,'expected',digest.hexdigest(),'actual',actual)
            if used==ref.st_size:
                return dict(bytes=count,sha256=digest.hexdigest())
            print('Verified incomplete prefix',dst.name,used,flush=True)
        with dst.open(mode,buffering=0) as wf:
            synced=count
            while chunk:=rf.read(4*1024*1024):
                digest.update(chunk);count+=len(chunk)
                view=memoryview(chunk)
                while view:
                    n=wf.write(view)
                    if not n:raise BlockingIOError(11,'No checkpoint write progress')
                    view=view[n:]
                if count-synced>=256*1024*1024:
                    os.fsync(wf.fileno())
                    synced=count
            os.fsync(wf.fileno())
    assert ref.st_mtime_ns==src.stat().st_mtime_ns and ref.st_size==count==dst.stat().st_size
    return dict(bytes=count,sha256=digest.hexdigest())
def verify(path,receipt):
    assert path.is_file() and not path.is_symlink() and path.stat().st_size==receipt['bytes']
    assert read_digest(path)==receipt['sha256'],path.name
def parallel(fn,items):
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(items,pool.map(fn,items),strict=True))
def immutable(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    pre=dict(bytes=src.stat().st_size,sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    if not dst.exists():
        tmp=dst.parent/('.transfer-'+uuid.uuid4().hex)
        assert copy(src,tmp)==pre
        tmp.rename(dst)
    verify(dst,pre)
    return pre
class Replica:
    def __init__(self,name,step):
        assert re.fullmatch('r[0-9]+',name)
        self.name=name
        self.d=ROOT/'sessions'/name
        self.cfg=get(self.d/'params.json')
        assert self.cfg['checkpoint_staging']=='local disk then verified EFS'
        self.step=step
        self.rid=step-1
        assert self.cfg['resume_step']<step<=self.cfg['steps']
        assert step==self.cfg['steps'] or step%self.cfg['save_interval']==0
        self.dst=self.d/'checkpoints'
        self.src=Path(text(self.d/'staging-path.txt'))
        assert self.src.parent.parent==Path('/tmp') and re.fullmatch('grpo64-[A-Za-z0-9]{8}',self.src.parent.name) and self.src.name=='checkpoints'
        self.receipts=self.d/'replicas';self.receipts.mkdir(exist_ok=True)
        self.ready=self.receipts/f'{step:05d}-copied.json'
        self.confirm=self.receipts/f'{step:05d}-published.json'
        self.marker='latest_checkpointed_iteration.txt'
        self.ds=Path('dataset')/f'global_dataset_state_dict_{self.rid}.pt'
        self.target=self.dst/str(self.rid)
        self.writer=text(self.d/'host')
        os.environ['RL_RUN']=str(self.d)
    def prepare(self):
        assert socket.gethostname()==self.writer
        assert self.src.is_dir() and self.src.resolve()==self.src
        assert not self.target.exists() and not self.ready.exists()
        q=self.src/str(self.rid)
        assert int(text(self.src/self.marker))>=self.rid and int(text(q/self.marker))==self.rid
        assert (self.src/self.ds).is_file() and (q/'.metadata').is_file() and (q/'lr_scheduler.pt').is_file()
        filelist=sorted(p.name for p in q.iterdir())
        assert all(re.fullmatch(r'[.A-Za-z0-9_-]+',f) and (q/f).is_file() and not (q/f).is_symlink() for f in filelist)
        assert sum(f.endswith('.distcp') for f in filelist)==self.cfg['train_dies']
        assert len(list((self.d/'optim').glob(f'{self.step:05d}-rank*.json')))==self.cfg['train_dies']
        active=[p for p in self.dst.glob(f'.{self.rid}.*') if re.fullmatch(r'\.'+str(self.rid)+r'\.[0-9a-f]{32}',p.name)]
        assert len(active)<=1
        if active:
            staging=active[0]
            assert staging.is_dir() and not staging.is_symlink() and {p.name for p in staging.iterdir()}<=set(filelist)
        else:
            staging=self.dst/f'.{self.rid}.{uuid.uuid4().hex}'
            staging.mkdir()
        started=staging.stat().st_ctime if active else time.time()
        if active:started=min([started]+[p.stat().st_mtime for p in staging.iterdir()])
        print('COPY local DCP',self.name,self.step,'files',len(filelist),'to',staging.name,flush=True)
        files=parallel(lambda f:copy(q/f,staging/f),filelist)
        extras=[self.ds,Path('.checkpoint-generation')]
        extras.extend(sorted(x.relative_to(self.src) for x in (self.src/'rollout_result/train').glob('*.jsonl')
                             if x.stem.isdecimal() and self.cfg['resume_step']<=int(x.stem)<=self.rid))
        more={str(x):immutable(self.src/x,self.dst/x) for x in extras}
        assert int(text(staging/self.marker))==self.rid
        elapsed=time.time()-started
        total=sum(f['bytes'] for f in files.values())
        rl_events.put(self.ready,dict(name=self.name,step=self.step,writer=self.writer,staging=staging.name,started=started,
                                     bytes=total,files=files,auxiliary=more,seconds=elapsed))
        rl_events.emit(self.step,{'persistence/efs_copy_seconds':elapsed,'persistence/copied_gib':total/2**30,
                                   'persistence/copy_rate_mib_s':total/2**20/elapsed})
        print('COPIED',self.name,self.step,total,'bytes in',round(elapsed,2),'seconds, waiting for independent verification')
    def publish(self):
        start=time.time()
        rec=get(self.ready)
        assert rec['writer']==self.writer!=socket.gethostname() and rec['step']==self.step and rec['name']==self.name
        assert re.fullmatch(r'\.'+str(self.rid)+r'\.[0-9a-f]{32}',rec['staging'])
        assert self.confirm.is_file() or not self.target.is_symlink()
        staging=self.dst/rec['staging']
        if self.target.exists():
            assert not staging.exists()
            staging=self.target
        assert staging.is_dir() and not staging.is_symlink()
        assert sorted(p.name for p in staging.iterdir())==sorted(rec['files'])
        print('VERIFY copies from',self.name,self.step,len(rec['files']),'files on separate host',flush=True)
        parallel(lambda key:verify(staging/key,rec['files'][key]),sorted(rec['files']))
        assert str(self.ds) in rec['auxiliary']
        for k,v in rec['auxiliary'].items():
            path=self.dst/k
            assert path.resolve().is_relative_to(self.dst.resolve())
            verify(path,v)
        assert int(text(staging/self.marker))==self.rid
        if not self.target.exists():staging.rename(self.target)
        latest=self.dst/self.marker
        if latest.exists():assert int(text(latest))<=self.rid
        if not latest.exists() or int(text(latest))<self.rid:
            tmp=self.dst/('.cursor-'+uuid.uuid4().hex)
            with tmp.open('x') as f:f.write(str(self.rid));f.flush();os.fsync(f.fileno())
            tmp.replace(latest)
        assert int(text(latest))==self.rid and (self.target/'.metadata').is_file()
        if not self.confirm.exists():
            elapsed=time.time()-start
            sha=hashlib.sha256(self.ready.read_bytes()).hexdigest()
            rl_events.put(self.confirm,dict(step=self.step,session=self.name,reader=socket.gethostname(),
                                        sha256_manifest=sha,bytes=rec['bytes'],seconds=elapsed,finished=time.time()))
            rl_events.emit(self.step,{'persistence/readback_seconds':elapsed,'persistence/verified_step':self.step,
                                       'persistence/total_seconds':time.time()-rec['started']})
        print('PUBLISHED',self.name,self.step,rec['bytes'],'bytes confirmed independently with SHA-256',flush=True)
    def extras(self):
        assert socket.gethostname()==self.writer and (self.d/'rc').is_file()
        more={}
        for sub in ('tensorboard_log','rollout_result/train','dataset'):
            for p in sorted((self.src/sub).glob('*')):
                if not p.is_file():continue
                rel=p.relative_to(self.src)
                more[str(rel)]=immutable(p,self.dst/rel)
        report=self.receipts/'supplement.json'
        if report.is_file():assert get(report)==more
        else:rl_events.put(report,more)
        print('SUPPLEMENT',self.name,len(more),'files',sum(s['bytes'] for s in more.values()),'bytes')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('step',type=int)
    p.add_argument('action',choices=['prepare','publish','extras'])
    args=p.parse_args()
    op=Replica(args.name,args.step)
    getattr(op,args.action)()
