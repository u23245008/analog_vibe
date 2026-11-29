"""Experimental Noisy-conditioned bridge initialized from the existing estimate.
Uses no course references. The public model is frozen; warm initialization is ours.
"""
import sys
from sb_runtime_r15 import Runtime,R,P
from pathlib import Path
import torch,numpy as np,soundfile as sf,json,time,hashlib

class WarmRuntime(Runtime):
 @torch.inference_mode()
 def warm(self,wave,baseline,steps=4,start=.5):
  x=torch.tensor(wave[None],device=self.device);b=torch.tensor(baseline[None],device=self.device);scale=x.abs().amax().clamp_min(1e-8);y,n=self.encode(x/scale);b,_=self.encode(b/scale);times=torch.linspace(start,1e-4,steps+1,device=self.device);sp,st,bp=self.sigmas(times[:1]);eps=self.h['eps'];ratio=sp**2/(st**2+eps);xt=(1-ratio[:,None,None,None])*b+ratio[:,None,None,None]*y
  for t in times[1:]:
   tt=t[None];s,st,bar=self.sigmas(tt);est=self.model(xt,y,tt);wp=s*bar/(sp*bp+eps);we=(bar**2-bp*s*bar/(sp+eps))/(st**2+eps);wy=(s**2-sp*s*bar/(bp+eps))/(st**2+eps);xt=wp[:,None,None,None]*xt+we[:,None,None,None]*est+wy[:,None,None,None]*y;sp,bp=s,bar
  return (self.decode(xt,n,x.shape[-1])*scale)[0].float().cpu().numpy()

def main():
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';names=sorted(p.name for p in data.glob('*.wav'));base=R/'runs/r11_joint_r11';meta=json.loads((base/'inference_complete.json').read_text());assert len(names)==164 and set(names)==set(meta['input_files']) and not meta['provided_clean_used_in_inference'];tag='r16_sb_warm50_ode4';outs=[R/'runs'/tag,R/'runs'/(tag+'_native')]
 for out in outs:out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 rt=WarmRuntime();start=time.time()
 for i,name in enumerate(names):
  x,sr=sf.read(data/name,dtype='float32');b,bsr=sf.read(base/name,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);y=rt.warm(x,b);assert y.shape==b.shape and np.isfinite(y).all();native=y.copy();native*=min(1.,.999/max(float(abs(native).max()),1e-12));y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(outs[0]/name,y,sr,subtype='PCM_16');sf.write(outs[1]/name,native,sr,subtype='PCM_16')
  if (i+1)%16==0 or i+1==len(names):print(json.dumps({'candidate':tag,'done':i+1,'seconds':time.time()-start}),flush=True)
 source=json.loads((P.parent/'source.json').read_text())
 for out in outs:
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'input_files':names,'parents':['r11_joint_r11'],'method':'Own deterministic conditional-bridge warm start from Noisy-derived baseline; midpoint bridge conditional mean, then four public SB-ODE steps','start_time':.5,'N':4,'native_model_level':out==outs[1],'Noisy_derived_baseline_rms_preserved':out==outs[0],'public_checkpoint_sha256':source['sha256'],'precision':'FP32','reference_gain_or_time_fitted':False,'runtime_sha256':hashlib.sha256((R/'sb_runtime_r15.py').read_bytes()).hexdigest(),'warm_runtime_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
