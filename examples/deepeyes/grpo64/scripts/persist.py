"""Run prepare on the actor and publish on a separate host with the same EFS."""
import re, sys, time, subprocess
from replicate import ROOT, Replica, get, text

name, role = sys.argv[1:]
assert re.fullmatch('r[0-9]+', name) and role in ('prepare', 'publish')
d = ROOT/'sessions'/name
cfg = get(d/'params.json')

def wait_until(check):
    deadline = time.monotonic() + 12 * 3600
    while not check():
        if time.monotonic() > deadline:
            raise TimeoutError("Check actor and persistence logs before restarting this worker")
        if (d/'rc').exists() and int(text(d/'rc')):
            raise RuntimeError("Actor exited early. Check pending DCP manually.")
        time.sleep(10)

wait_until(lambda: (d/'staging-path.txt').is_file() and text(d/'staging-path.txt'))
interval = cfg['save_interval']
for step in range(cfg['resume_step'] + interval, cfg['steps'] + 1, interval):
    op = Replica(name, step)
    if role == 'prepare':
        if op.ready.exists():
            continue
        def complete():
            return ((op.src/op.ds).is_file() and (op.src/str(op.rid)/op.marker).is_file()
                    and (op.src/op.marker).is_file() and (text(op.src/op.marker) or '-1').isdigit()
                    and int(text(op.src/op.marker)) >= op.rid
                    and len(list((d/'optim').glob(f'{step:05d}-rank*.json'))) == cfg['train_dies'])
        wait_until(complete)
        op.prepare()
    else:
        wait_until(op.ready.exists)
        if not op.confirm.exists():
            op.publish()
        if not (d/'checkpoint-receipts'/f'{step:05d}.json').exists():
            subprocess.run([sys.executable, str(ROOT/'scripts/checkpoints.py'), name, str(step)], check=True)
if role == 'prepare':
    wait_until((d/'rc').exists)
    op.extras()
