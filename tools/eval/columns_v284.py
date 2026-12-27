"""Reduce uncorrected spatial predictions to actor-motion observations."""
import torch
import triton
import triton.language as tl


@triton.jit
def _measure(P,Output):
    i = tl.program_id(0)
    z = tl.arange(0,16)
    c = tl.arange(0,32)
    mobile = ((c>=2)&(c<=7))|(c==9)|(c==10)
    p = tl.load(P+i*288+z[:,None]*18+c[None,:],c[None,:]<18,0.).to(tl.float32)
    cls = tl.argmax(p,1)
    supported = tl.sum((cls[:,None]==c[None,:]).to(tl.int32),0)>0
    peak = tl.max(p,0)
    lead = tl.argmax(tl.where(mobile&supported,peak,0.),0)
    code = tl.where(lead==0,0,tl.where(lead<8,lead-1,lead-2))
    height = tl.sum(tl.where(mobile[None,:],p,0.),1)
    tl.store(Output+i*25,code)
    tl.store(Output+i*25+tl.where(c<8,c-1,c-2),peak,mobile)
    tl.store(Output+i*25+9+z,height)


def compact(prob):
    if (prob.shape!=(200,200,16,18) or not prob.is_cuda or not prob.is_contiguous()
            or prob.dtype!=torch.float16):
        raise ValueError('Expected a single unmodified XYZ probability volume')
    output = prob.new_empty((200,200,25))
    _measure[(40000,)](prob,output,num_warps=2)
    return output
