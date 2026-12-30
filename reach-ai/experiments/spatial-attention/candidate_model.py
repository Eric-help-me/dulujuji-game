"""Reach b4c32 continuation with rule-derived channels, residual attention and forecasts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'reach-live/python'))
import torch
from torch import nn
from model_pytorch import Model
from load_model import load_model_state_dict, load_swa_model_state_dict
from torch.optim.swa_utils import AveragedModel

class Candidate(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base=base
        assert not base.has_intermediate_head and base.c_trunk==32
        self.extra_conv=nn.Conv2d(8,32,3,padding=1,bias=False)
        nn.init.zeros_(self.extra_conv.weight)
        self.norm=nn.LayerNorm(32)
        self.qkv=nn.Linear(32,96,bias=False)
        self.proj=nn.Linear(32,32,bias=False)
        nn.init.zeros_(self.proj.weight)
        self.future=nn.Conv2d(32,6,1)
    def forward(self,s,g,e):
        b=self.base
        mask=s[:,0:1].contiguous()
        mh=mask.sum((2,3),keepdim=True)
        ms=mask.sum()
        x=b.conv_spatial(s)+b.linear_global(g).unsqueeze(-1).unsqueeze(-1)+self.extra_conv(e)
        for block in b.blocks:
            x=block(x,mask=mask,mask_sum_hw=mh,mask_sum=ms)
        tokens=x.flatten(2).transpose(1,2)
        n,l,c=tokens.shape
        qkv=self.qkv(self.norm(tokens)).reshape(n,l,3,4,8).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        a=(q@k.transpose(-2,-1))*(8**-.5)
        a=a.masked_fill(mask.flatten(2)[:,None,:,:]==0,-1e4)
        context=(a.softmax(-1)@v).transpose(1,2).reshape(n,l,c)
        x=x+self.proj(context).transpose(1,2).reshape_as(x)*mask
        x=b.act_trunkfinal(b.norm_trunkfinal(x,mask=mask,mask_sum=ms))
        p=b.policy_head(x,mask=mask,mask_sum_hw=mh,mask_sum=ms)
        v=b.value_head(x,mask=mask,mask_sum_hw=mh,mask_sum=ms,input_global=g)
        return ((p,*v),self.future(x))

def load_baseline(path):
    d=torch.load(path,map_location='cpu',weights_only=False)
    m=Model(d['config'],10)
    m.load_state_dict(load_model_state_dict(d))
    sw=load_swa_model_state_dict(d)
    if sw:
        swa=AveragedModel(m)
        swa.load_state_dict(sw)
        m=swa.module
    return m

def load_candidate(path):
    d=torch.load(path,map_location='cpu',weights_only=False)
    m=Candidate(Model(d['config'],10))
    m.load_state_dict(d['model'])
    return m
class Inference(nn.Module):
    def __init__(self,m,candidate=True):
        super().__init__();self.m=m;self.candidate=candidate
    def forward(self,s,g,e):
        if self.candidate:
            h,f=self.m(s,g,e);f=f.sigmoid()
        else:
            h=self.m(s,g)[0];f=torch.zeros_like(e[:,:6])
        return h[0][:,0],h[1],f
