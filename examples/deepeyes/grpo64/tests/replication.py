"""Exercise staging, corruption refusal, promotion and recovery with temporary fixtures, never real DCP."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys, os, json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import replicate
def run():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        replicate.ROOT=root
        d=root/'sessions'/'r88'
        d.mkdir(parents=True)
        for k in ['checkpoints','events','optim']:(d/k).mkdir()
        (d/'staging-path.txt').write_text('/tmp/grpo64-12345678/checkpoints')
        (d/'host').write_text('host-A')
        (d/'params.json').write_text(json.dumps(dict(checkpoint_staging='local disk then verified EFS',
                                      resume_step=32,steps=48,train_dies=8,save_interval=8)))
        s=root/'local'
        (s/'dataset').mkdir(parents=True)
        (s/'rollout_result/train').mkdir(parents=True)
        (s/'tensorboard_log').mkdir()
        (s/'.checkpoint-generation').write_text('marker')
        for step in (40,48):
            op=replicate.Replica('r88',step)
            op.src=s
            q=s/str(step-1)
            q.mkdir()
            for path in [q/op.marker,s/op.marker]:path.write_text(str(step-1))
            (s/op.ds).write_bytes(os.urandom(30))
            (q/'.metadata').write_bytes(os.urandom(35))
            (q/'lr_scheduler.pt').write_bytes(os.urandom(31))
            (s/'rollout_result/train'/f'{step-1}.jsonl').write_text('{}')
            for j in range(8):
                (q/f'__{j}_0.distcp').write_bytes(os.urandom(2000+j*109))
                (d/'optim'/f'{step:05d}-rank{j}.json').write_text('{}')
            ready=op.dst/f'.{step-1}.{"a"*32}'
            ready.mkdir()
            for idx in range(4):
                name=f'__{idx}_0.distcp'
                src=(q/name).read_bytes()
                data=src[:300] if idx in (0,1) else src
                if idx in (0,3):data=bytes([data[0]^1])+data[1:]
                (ready/name).write_bytes(data)
            with patch('socket.gethostname',return_value='host-A'):op.prepare()
            isolated=list((d/'quarantine').glob(f'{step-1}.*'))
            assert len(isolated)==2 and {p.name.split('-')[-1] for p in isolated}=={'__0_0.distcp','__3_0.distcp'}
            with patch('socket.gethostname',return_value='host-B'):
                p=op.dst/replicate.get(op.ready)['staging']/'__1_0.distcp'
                before=p.read_bytes()
                p.write_bytes(bytes([before[0]^1])+before[1:])
                try:op.publish()
                except AssertionError as e:assert str(e)==p.name
                else:raise RuntimeError('corruption passed readback')
                assert not op.target.exists() and not op.confirm.exists()
                p.write_bytes(before)
                op.publish()
                op.publish()
                assert op.target.is_dir() and op.confirm.exists()
                assert int((op.dst/op.marker).read_text())==step-1
        (d/'rc').write_text('0')
        (s/'tensorboard_log/test').write_bytes(os.urandom(24))
        with patch('socket.gethostname',return_value='host-A'):
            op.extras()
            op.extras()
        assert len(list((d/'events').glob('*.json')))==4
        print('PASS temporary transfer test with corruption and retry, two generations')
if __name__=='__main__':run()
