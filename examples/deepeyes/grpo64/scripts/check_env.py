"""Report drift before allocating devices. This check never imports a training backend."""
from importlib import metadata, util
from pathlib import Path
import hashlib, platform, json

config = Path(__file__).resolve().parents[1]/'configs'
expected = json.loads((config/'backend.json').read_text())
errors = []
for name, version in [('python', expected['python']), *expected['packages'].items(),
                      *[s.split('==') for s in (config/'versions.txt').read_text().splitlines()]]:
    try:
        actual = platform.python_version() if name == 'python' else metadata.version(name)
    except metadata.PackageNotFoundError:
        actual = 'missing'
    if actual != version:
        errors.append(f'{name} expected {version}, found {actual}')
spec = util.find_spec('fsdp_turbo')
if spec is None:
    errors.append('missing fsdp_turbo')
else:
    base = Path(spec.origin).parent
    digest = hashlib.sha256()
    for p in sorted(base.rglob('*.py')):
        digest.update(str(p.relative_to(base)).encode()+b'\0'+hashlib.sha256(p.read_bytes()).hexdigest().encode()+b'\n')
    if digest.hexdigest() != expected['fsdp_turbo']['sha256']:
        errors.append('FSDPTurbo Python tree differs from reference')
if errors:
    raise SystemExit('\n'.join(sorted(set(errors))))
print('PASS reference Python versions and FSDPTurbo digest')
