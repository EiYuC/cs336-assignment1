import torch
import math
from torch import nn

from einops import einsum

class Linear(nn.Module):
    def __init__(self, in_features:int,out_features:int, w:nn.Parameter = None,device:torch.device = None, dtype:torch.dtype = None):
        super().__init__()
        self.d_in = in_features
        self.d_out = out_features
        self.device = device
        self.dtype = dtype
        
        self.std = math.sqrt(2/(self.d_in+self.d_out))
        
        if w == None:
            # 初始化 weight
            self.w = nn.Parameter(torch.empty(self.d_out,self.d_in,device=self.device,dtype=self.dtype))
            self.torch.nn.init.trunc_normal_(self.w,mean=0.0,std=self.std,a = -3*self.std,b=3*self.std)
        else:
            self.w = w
        
    # nn.Module 定义了一个特殊方法 __call__。
    # 所以写 layer(x) 时，Python 负责调用 __call__，
    # PyTorch 的 __call__ 再负责调用你写的 forward(x)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return einsum(x,self.w,"... d_in, d_out d_in -> ... d_out")
        
        
class Embedding(nn.Module):
    def __init__(self, num_embeddings:int,embedding_dim:int,device:torch.device = None,dtype:torch.dtype = None):
        super().__init__()
        self.vocab_size = num_embeddings
        self.d_model = embedding_dim
        self.device = device
        self.dtype = dtype

        # embedding 的 weight 是 Float[Tensor, " vocab_size d_model"], tensor共有 vocab_size 行，每一行有 d_model 个参数
        self.w = nn.Parameter(torch.empty(self.vocab_size,self.d_model,device=self.device,dtype=self.dtype))
        nn.init.trunc_normal_(self.w,mean=0,std=1,a=-3,b=3)

    def forward(self,x:torch.Tensor = None):
        # x: token_ids,类型为：Int[Tensor, " ..."]，查找weight中的第 id 行，可以得到 第id 个token的embedding 向量
        return self.w[x]
            
            
class RMSNorm(nn.Module):
    def __init__(self, d_model:int,eps:float=1e-5, device:torch.device=None, dtype:torch.dtype=None):
        super().__init__()
        self.d_model = d_model
        self.device = device
        self.dtype = dtype
        self.eps = eps
        
        self.w = nn.Parameter(torch.ones(self.d_model,device=self.device,dtype=self.dtype))
        
        
    def forward(self,x:torch.Tensor):
        in_dtype = x.dtype
        x = x.to(dtype=torch.float32)
        
        mean_suqare = x.square().mean(dim=-1,keepdim=True)
        rms = torch.sqrt(mean_suqare+self.eps)
        
        res =  (x/rms)*self.w
        return res.to(dtype=in_dtype)
        
        
        
        