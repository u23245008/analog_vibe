import sys
from sb_runtime_r15 import R,Runtime,P
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np,soundfile as sf

def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=8);p.add_argument('--with-initial',action='store_true');a=p.parse_args();assert 2<=a.steps<=50
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';names=sorted(p.name for p in data.glob('*.wav'));assert len(names)==164
 base=R/'runs/r11_joint_r11';m=json.loads((base/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'] and set(names)==set(m['input_files'])
 modes=[(f'r15_sb_ode{a.steps}',False)]+([('r15_sb_initial98',True)] if a.with_initial else [])
 for tag,_ in modes:
  for suffix in ['', '_native']:
   out=R/'runs'/(tag+suffix);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 rt=Runtime();started=time.time()
 for i,name in enumerate(names):
  x,sr=sf.read(data/name,dtype='float32');anchor,bsr=sf.read(base/name,dtype='float32');assert sr==bsr==16000 and x.shape==anchor.shape==(48000,)
  for tag,initial in modes:
   y=rt.run(x,a.steps,initial);assert y.shape==x.shape and np.isfinite(y).all();native=y.copy();native*=min(1.,.999/max(float(abs(native).max()),1e-12));y*=np.sqrt((np.mean(anchor.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(R/'runs'/tag/name,y,sr,subtype='PCM_16');sf.write(R/'runs'/(tag+'_native')/name,native,sr,subtype='PCM_16')
  if (i+1)%8==0 or i+1==len(names):print(json.dumps({'done':i+1,'total':len(names),'seconds':time.time()-started,'steps':a.steps}),flush=True)
 source=json.loads((P.parent/'source.json').read_text())
 for tag,initial in modes:
  for suffix in ['', '_native']:
   meta={'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'input_files':names,'public_model':'SGMSE SB EARS-WHAM+VB-DMD 900k','public_checkpoint_sha256':source['sha256'],'strict_state_and_ema_load':True,'source':source,'sampler':'Experimental single initial data estimate at t=.98' if initial else 'Official deterministic SB-ODE formula with reduced uniform steps','N':1 if initial else a.steps,'precision':'FP32','Noisy_derived_baseline_rms_preserved':not suffix,'reference_gain_or_time_fitted':False,'parents':['r11_joint_r11'] if not suffix else [],'parents_use':'Noisy-derived RMS level only' if not suffix else 'None','runtime_source_sha256':hashlib.sha256((R/'sb_runtime_r15.py').read_bytes()).hexdigest(),'seconds':time.time()-started}
   (R/'runs'/(tag+suffix)/'inference_complete.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
