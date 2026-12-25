"""Load the same startup hook as MindSpeed-Bridge's editable-install .pth in this private interpreter."""
import os,runpy
from pathlib import Path
root=os.environ.get('RELAX_BRIDGE_ROOT')
if root:
    path=Path(root)/'mindspeed_bridge/runtime/autoload.py'
    if not path.is_file():
        raise RuntimeError('Missing pinned MindSpeed Bridge startup hook')
    runpy.run_path(str(path),run_name='_mindspeed_bridge_runtime_autoload')
