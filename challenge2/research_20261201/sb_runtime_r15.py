"""Noisy-only standalone inference of the pinned public SGMSE SB checkpoint.
No course implementation, data module instance, scorer or reference audio is loaded.
"""
import sys
from pathlib import Path
import sys,types,importlib,json,time,math
import torch,numpy as np,soundfile as sf
R=Path(__file__).resolve().parent
P=R/'external/checkpoints/SGMSE_SB/SB_VB-DMD_EARS-WHAM_900k.pt'

def load_model(device='xpu'):
 root=R/'external/sgmse_public/sgmse'
 for name,folder in [('sgmse',root),('sgmse.backbones',root/'backbones'),('sgmse.util',root/'util')]:
  m=types.ModuleType(name);m.__path__=[str(folder)];sys.modules[name]=m
 # XPU uses the public pure-Torch CPU kernel, without CUDA extension compilation.
 op=importlib.import_module('sgmse.backbones.ncsnpp_utils.op.upfirdn2d')
 def native(input,kernel,up=1,down=1,pad=(0,0)):
  return op.upfirdn2d_native(input,kernel,up,up,down,down,pad[0],pad[1],pad[0],pad[1])
 op.upfirdn2d=native;sys.modules['sgmse.backbones.ncsnpp_utils.op'].upfirdn2d=native
 from sgmse.backbones.ncsnpp_v2 import NCSNpp_v2
 class SpecsDataModule:pass
 SpecsDataModule.__module__='sgmse.data_module';SpecsDataModule.__qualname__='SpecsDataModule'
 with torch.serialization.safe_globals([SpecsDataModule]):ck=torch.load(P,map_location='cpu',weights_only=True,mmap=True)
 h=ck['hyper_parameters'];assert h['loss_type']=='data_prediction' and h['network_scaling'] is None and (h['c_in'],h['c_out'],h['c_skip'])==('1','1','0')
 assert h['sde']=='sbve' and h['transform_type']=='exponent' and h['window']=='hann'
 model=NCSNpp_v2(**h)
 sd={k[4:]:v for k,v in ck['state_dict'].items() if k.startswith('dnn.')}
 model.load_state_dict(sd,strict=True)
 # This checkpoint's EMA includes all DNN parameters, including frozen Fourier projection.
 params=list(model.parameters());shadow=ck['ema']['shadow_params']
 assert len(params)==len(shadow),(len(params),len(shadow))
 with torch.no_grad():
  for p,s in zip(params,shadow):assert p.shape==s.shape;p.copy_(s)
 h={k:v for k,v in h.items() if isinstance(v,(str,int,float,list,tuple,bool,type(None)))}
 del ck,sd,shadow
 model.eval().requires_grad_(False).to(device)
 return model,h

class Runtime:
 def __init__(self,device='xpu'):
  torch.set_num_threads(4);self.device=device;self.model,self.h=load_model(device);self.window=torch.hann_window(self.h['n_fft'],device=device)
 def encode(self,x):
  z=torch.stft(x,n_fft=self.h['n_fft'],hop_length=self.h['hop_length'],window=self.window,center=True,return_complex=True)
  z=z.abs().pow(self.h['spec_abs_exponent'])*torch.exp(1j*z.angle())*self.h['spec_factor'];n=z.shape[-1]
  z=torch.nn.functional.pad(z,(0,(-n)%64),mode='reflect');return z[:,None],n
 def decode(self,z,n,length):
  z=z[:,0,:,:n]/self.h['spec_factor'];z=z.abs().pow(1/self.h['spec_abs_exponent'])*torch.exp(1j*z.angle())
  return torch.istft(z,n_fft=self.h['n_fft'],hop_length=self.h['hop_length'],window=self.window,center=True,length=length)
 def sigmas(self,t):
  h=self.h;k=h['k'];c=h['c'];eps=h['eps'];s=(c*(k**(2*t)-1)/(2*math.log(k))).sqrt();st=math.sqrt(c*(k*k-1)/(2*math.log(k)));bar=(st*st-s*s+eps).sqrt();return s,st,bar
 @torch.inference_mode()
 def run(self,wave,steps=8,initial=False):
  x=torch.as_tensor(wave,dtype=torch.float32,device=self.device)[None];scale=x.abs().amax().clamp_min(1e-8);y,n=self.encode(x/scale);xt=y
  if initial:xt=self.model(y,y,torch.full((1,),.98,device=self.device))
  else:
   times=torch.linspace(1,1e-4,steps+1,device=self.device);sp,st,bp=self.sigmas(times[:1]);eps=self.h['eps']
   for t in times[1:]:
    tt=t[None];s,st,b=self.sigmas(tt);est=self.model(xt,y,tt)
    wp=s*b/(sp*bp+eps);we=(b*b-bp*s*b/(sp+eps))/(st*st+eps);wy=(s*s-sp*s*b/(bp+eps))/(st*st+eps)
    xt=wp[:,None,None,None]*xt+we[:,None,None,None]*est+wy[:,None,None,None]*y;sp,bp=s,b
  out=self.decode(xt,n,x.shape[-1])*scale
  return out[0].float().cpu().numpy()

def smoke():
 root=R/'research_r15';root.mkdir(exist_ok=True);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';p=sorted(data.glob('*.wav'))[0];x,sr=sf.read(p,dtype='float32');assert sr==16000 and x.shape==(48000,)
 start=time.time();rt=Runtime();print('model loaded',time.time()-start,flush=True)
 with torch.inference_mode():
  xx=torch.tensor(x[None],device='xpu');z,n=rt.encode(xx);back=rt.decode(z,n,48000);err=float((xx-back).abs().max().cpu());assert err<1e-5,err
 results=[]
 for initial,steps in [(True,1),(False,2)]:
  t=time.time();y=rt.run(x,steps,initial);assert y.shape==x.shape and np.isfinite(y).all();elapsed=time.time()-t;sf.write(root/('train_noisy_initial.wav' if initial else 'train_noisy_ode2.wav'),y,sr,subtype='FLOAT');results.append({'initial_estimate_only':initial,'steps':steps,'seconds':elapsed,'rms':float(np.sqrt(np.mean(y*y))),'peak':float(abs(y).max())});print(results[-1],flush=True)
 (root/'smoke.json').write_text(json.dumps({'complete':True,'input':str(p),'provided_clean_used':False,'stft_roundtrip_max_error':err,'strict_state_and_ema_load':True,'precision':'FP32','results':results},indent=2))
if __name__=='__main__':smoke()
