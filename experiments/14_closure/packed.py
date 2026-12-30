"""Shared compressed-tensors W4A16_ASYM execution. No persistent expanded weights."""
import torch,triton
import triton.language as tl
@triton.jit
def packed_w4(X,W,Z,S,Y,M,N:tl.constexpr,K:tl.constexpr):
 m=tl.program_id(0)*16+tl.arange(0,16)
 n=tl.program_id(1)*32+tl.arange(0,32)
 acc=tl.zeros((16,32),tl.float32)
 for g in range(K//128):
  k=g*128+tl.arange(0,128)
  x=tl.load(X+m[:,None]*K+k[None,:],mask=m[:,None]<M,other=0.)
  w=tl.load(W+n[:,None]*(K//8)+k[None,:]//8)
  q=(w>>((k[None,:]%8)*4))&15
  zp=(tl.load(Z+(n//8)*(K//128)+g)>>((n%8)*4))&15
  s=tl.load(S+n*(K//128)+g).to(tl.float32)
  weight=((q-zp[:,None]).to(tl.float32)*s[:,None]).to(tl.bfloat16)
  acc+=tl.dot(x,tl.trans(weight))
 tl.store(Y+m[:,None]*N+n[None,:],acc,mask=m[:,None]<M)
class Packed(torch.nn.Module):
 def __init__(self,w,z,s):
  super().__init__()
  n,k=w.shape;k*=8
  assert w.dtype==z.dtype==torch.int32 and n%32==k%128==0
  assert z.shape==(n//8,k//128) and s.shape==(n,k//128)
  for name,t in zip(['w','z','s'],[w,z,s]):self.register_buffer(name,t.contiguous().cuda())
 def forward(self,x):
  n=self.w.shape[0];m=x.numel()//x.shape[-1]
  assert x.shape[-1]==self.w.shape[1]*8 and x.dtype==torch.bfloat16
  y=x.new_empty((*x.shape[:-1],n))
  packed_w4[(triton.cdiv(m,16),n//32)](x.contiguous(),self.w,self.z,self.s,y,m,n,x.shape[-1])
  return y
def validate():
 from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
 w=torch.randint(-8,8,(128,512),dtype=torch.int8)
 z=torch.randint(-8,8,(128,4),dtype=torch.int8)
 s=torch.rand((128,4),dtype=torch.bfloat16)
 layer=Packed(pack_to_int32(w,4),pack_to_int32(z,4,packed_dim=0),s)
 ref=((w.view(128,4,128)-z[:,:,None]).float()*s[:,:,None]).flatten(1).bfloat16().cuda()
 for count in [1,23]:
  x=torch.randn(count,512,dtype=torch.bfloat16,device='cuda')
  torch.testing.assert_close(layer(x),x@ref.T,rtol=.01,atol=.02)
