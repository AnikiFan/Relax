"""First-order next-token cross entropy with one gradient allocation for a single unpadded sequence."""
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
_counts={}
def counts():
    metrics=dict(_counts)
    _counts.clear()
    return metrics
def _block(x,y,temp):
    # Match _fp32_token_cross_entropy of the pinned Relax implementation.
    with torch.autocast(device_type=x.device.type,enabled=False):
        return F.cross_entropy(x.float()/temp,y,reduction='none',ignore_index=-100)
class _SingleSequenceLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,logits,ids,temperature,chunk):
        assert logits.ndim==3 and logits.shape[0]==1 and logits.shape[:2]==ids.shape
        assert chunk>0 and logits.size(1)>1
        _,length,vocab=logits.shape
        y=ids[0,1:]
        out=torch.empty((1,length-1),device=logits.device,dtype=torch.float32)
        for s in range(0,length-1,chunk):
            e=min(length-1,s+chunk)
            out[0,s:e]=_block(logits[0,s:e],y[s:e],temperature)
        # The last logit row has no matching label. Storing the detached prefix on CPU
        # permits reuse of the original full allocation when its gradient is needed.
        stored=logits.detach()[0,:-1].to('cpu',copy=True)
        ctx.save_for_backward(stored,y)
        ctx.size=logits.shape
        ctx.temp=temperature
        ctx.chunk=chunk
        _counts['calls']=_counts.get('calls',0)+1
        _counts['longest']=max(_counts.get('longest',0),length)
        _counts['logits_to_cpu_bytes']=_counts.get('logits_to_cpu_bytes',0)+stored.numel()*stored.element_size()
        return out
    @staticmethod
    @once_differentiable
    def backward(ctx,grad_out):
        stored,y=ctx.saved_tensors
        total=y.numel()
        dest=torch.empty(ctx.size,dtype=stored.dtype,device=y.device)
        dest[0,-1].zero_()
        for s in reversed(range(0,total,ctx.chunk)):
            e=min(total,s+ctx.chunk)
            with torch.enable_grad():
                x=stored[s:e].to(y.device,copy=True).requires_grad_(True)
                z=_block(x,y[s:e],ctx.temp)
                dx,=torch.autograd.grad(z,x,grad_outputs=grad_out[0,s:e])
            if total>ctx.chunk:
                # Match accumulation of the native disjoint slice gradients, including signed zeros.
                dest[0,s:e].zero_().add_(dx)
            else:
                dest[0,s:e].copy_(dx)
            del x,z,dx
        _counts['backward']=_counts.get('backward',0)+1
        return dest,None,None,None
def single_sequence_nll(logits,ids,temperature,chunk):
    assert torch.is_grad_enabled() and logits.requires_grad
    return _SingleSequenceLoss.apply(logits,ids,temperature,chunk)
