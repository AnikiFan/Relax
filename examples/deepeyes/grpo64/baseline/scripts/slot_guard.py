"""Verify the masked CANN user device and available HBM before loading a model."""
import torch,torch_npu,ctypes as c,os,sys,json,time
from pathlib import Path
local,phys=map(int,sys.argv[1:])
assert torch.npu.device_count()==1
assert int(os.environ['ASCEND_RT_VISIBLE_DEVICES'])==local
torch.npu.set_device(0)
lib=c.CDLL('libascendcl.so')
def get(symbol):
    data=c.c_int32(-1)
    rc=getattr(lib,symbol)(0,c.byref(data))
    return [rc,data.value]
logic=get('aclrtGetLogicDevIdByUserDevId')
phy=get('aclrtGetPhyDevIdByLogicDevId')
free,total=torch.npu.mem_get_info(0)
obs=dict(time=time.strftime('%FT%TZ',time.gmtime()),host=os.uname().nodename,visible=os.environ['ASCEND_VISIBLE_DEVICES'],
 mask=local,logic=logic,physical=phy,expected_physical=phys,hbm_free=free,hbm_total=total,device=torch.npu.get_device_name(0))
print('SLOT',obs,flush=True)
(Path(os.environ['RUN'])/'device.json').write_text(json.dumps(obs,indent=2)+'\n')
assert logic==[0,local] and phy==[0,phys],obs
assert int(phys) in set(map(int,obs['visible'].split(','))) and free>total*.89,obs
