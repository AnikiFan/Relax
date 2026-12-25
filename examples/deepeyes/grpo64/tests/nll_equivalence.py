"""Compare an unmodified copy of the pinned Relax NLL against the memory-limited implementation."""
from pathlib import Path
import sys,os,json,time,ast,types,hashlib,gc
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
import torch
if '--npu' in sys.argv:
    import torch_npu
    device=torch.device('npu:0')
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(.82)
else:device=torch.device('cpu')
from rl_nll import single_sequence_nll,counts
path=root/'baseline/training/upstream/relax/backends/fsdp_turbo/model_utils.py'
tree=ast.parse(path.read_text())
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('_fp32_token_cross_entropy','_forward_token_nll')]
src=dict(torch=torch,_ulysses_cp_context=lambda:(None,0,1),_ensure_mm_token_type_ids=lambda *args:None,_NLL_CHUNK_ROWS=1024)
exec(compile(tree,str(path),'exec'),src)
official=src['_forward_token_nll']
class Model:
    def __init__(self,x):self.x=x
    def __call__(self,**kwargs):return types.SimpleNamespace(logits=self.x)
def test(length,vocab,dtype,temp=1.):
    if device.type=='npu':torch.npu.empty_cache()
    state=torch.empty((1,length,vocab),device=device,dtype=dtype).normal_()
    labels=torch.randint(0,vocab,(1,length),device=device)
    labels[:,7::108]=-100
    grad=torch.randn((1,length-1),device=device,dtype=torch.float32)
    grad[:,4::13]=0.
    outputs=[]
    for name in ('relax','candidate'):
        x=state.detach().requires_grad_()
        if device.type=='npu':torch.npu.synchronize();torch.npu.reset_peak_memory_stats()
        begin=time.time()
        if name=='relax':z=official(Model(x),labels,None,temp)
        else:z=single_sequence_nll(x,labels,temp,1024)
        dx,=torch.autograd.grad(z,x,grad_outputs=grad)
        score=z.detach().cpu()
        digest=hashlib.sha256()
        if vocab==547:
            if name=='relax':expected_small=dx.detach().cpu().clone()
            else:
                actual=dx.detach().cpu()
                print('numeric diff',torch.count_nonzero(expected_small!=actual).item(),'sign diff',torch.count_nonzero(expected_small.signbit()!=actual.signbit()).item(),'minus zero',int(torch.count_nonzero((expected_small==0)&expected_small.signbit())),int(torch.count_nonzero((actual==0)&actual.signbit())),flush=True)
        assert torch.isfinite(score).all() and torch.count_nonzero(dx[0,-1]).item()==0
        for chunk in dx[0].split(1024):
            cpu=chunk.detach().cpu()
            assert torch.isfinite(cpu).all()
            digest.update(memoryview(cpu.contiguous().view(torch.uint8).numpy()))
        peak=round(torch.npu.max_memory_allocated()/2**30,4) if device.type=='npu' else 0
        outputs.append((score,digest.hexdigest(),peak,round(time.time()-begin,2)))
        del dx,z,x,chunk,cpu
        gc.collect()
        if device.type=='npu':torch.npu.empty_cache()
    a,b=outputs
    assert torch.equal(a[0],b[0]) and a[1]==b[1],(length,vocab,(a[0]-b[0]).abs().max().item(),a[1],b[1])
    print('PASS NLL + gradient exact',device,length,vocab,str(dtype),temp,'sha256',a[1],'GiB',a[2],b[2],'s',a[3],b[3],flush=True)
if __name__=='__main__':
    torch.set_num_threads(4);torch.manual_seed(1225)
    for length,dtype,temp in [(607,torch.float32,.875),(1025,torch.bfloat16,1.),(3107,torch.bfloat16,1.)]:
        test(length,547,dtype,temp)
    if device.type=='npu':
        for length in [3083,22194,28672]:
            test(length,151936,torch.bfloat16)
    print('DONE',counts(),flush=True)
