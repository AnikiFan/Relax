"""Create a fresh attempt or resume only from verified sampler and DCP state."""
import json, os, sys
from pathlib import Path
from resume_args import parents

root = Path(os.environ['WORK'])
cfg = json.loads((root/'configs/r05.json').read_bytes())
if len(sys.argv) == 4:
    cfg.update(resume_from=sys.argv[2], resume_step=int(sys.argv[3]))
elif len(sys.argv) != 2:
    raise SystemExit("start.sh r01 [r00 40]")
parents(root, cfg)
with (Path(os.environ['RUN'])/'params.json').open('x') as f:
    json.dump(cfg, f, indent=2)
