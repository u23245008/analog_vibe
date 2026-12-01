"""Small phase-preserving, bounded spectral postfilter; no reference inputs."""
import sys
import torch
from torch import nn
from torch.nn import functional as F
class BandNet(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Conv1d(64,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,24,5,padding=4,dilation=2,groups=24),nn.SiLU(),nn.Conv1d(24,64,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias);self.register_buffer('window',torch.hann_window(512),persistent=False)
 def forward(self,x):
  z=torch.stft(x,512,128,window=self.window,return_complex=True);power=z.abs().square();features=torch.log1p(power/(power.mean(dim=(1,2),keepdim=True)+1e-8));features=F.adaptive_avg_pool2d(features[:,None],(64,z.shape[-1]))[:,0];loggain=torch.tanh(self.net(features))*(torch.log(torch.tensor(10.,device=x.device))/20);loggain=F.interpolate(loggain[:,None],size=z.shape[-2:],mode='bilinear',align_corners=False);loggain=F.avg_pool2d(loggain,(3,5),stride=1,padding=(1,2),count_include_pad=False)[:,0];y=torch.istft(z*loggain.exp(),512,128,window=self.window,length=x.shape[-1]);d=y-x;relative=((d.square().mean(dim=-1,keepdim=True)+1e-12)/(x.square().mean(dim=-1,keepdim=True)+1e-12)).sqrt();d=d*(.05/relative).clamp(max=1.);y=x+d;y=y*((x.square().mean(dim=-1,keepdim=True)+1e-12)/(y.square().mean(dim=-1,keepdim=True)+1e-12)).sqrt();return y,loggain
