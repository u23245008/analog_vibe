"""Full-set or arbitrary-folder Noisy-only DFN3 inference; no scorer imports."""
import sys
from dfn_runtime_r17 import R,enhance_audio
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np,soundfile as sf

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--pf',action='store_true');p.add_argument('--warmup',type=float,default=.5);p.add_argument('--anchor',type=Path);a=p.parse_args();assert 0<=a.warmup<=1;files=sorted(a.input.glob('*.wav'));assert files;a.output.mkdir(parents=True,exist_ok=True);assert not list(a.output.glob('*.wav'));start=time.time();cache=R/'noisy_only_cache/dfn3_r17'/a.output.name;cache.mkdir(parents=True,exist_ok=True)
 if a.anchor:
  am=json.loads((a.anchor/'inference_complete.json').read_text());assert am['complete'] and not am['provided_clean_used_in_inference'] and {p.name for p in files}==set(am['input_files'])
 for i,f in enumerate(files):
  x,sr=sf.read(f,dtype='float32');token=hashlib.sha256(f.read_bytes()).hexdigest()[:20];y=enhance_audio(x,sr,cache/token,pf=a.pf,warmup=a.warmup)
  if a.anchor:
   b,bsr=sf.read(a.anchor/f.name,dtype='float32');assert bsr==sr and b.shape==y.shape;y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20))
  y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==x.shape and np.isfinite(y).all();sf.write(a.output/f.name,y,sr,subtype='PCM_16')
  if (i+1)%16==0 or i+1==len(files):print(json.dumps({'candidate':a.output.name,'done':i+1,'seconds':time.time()-start}),flush=True)
 source=json.loads((R/'external/checkpoints/DeepFilterNet3/source.json').read_text());(a.output/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_own_additional_learning':False,'input_files':[f.name for f in files],'model':'Official DeepFilterNet3','source':source,'native_process_reset_every_file':True,'new_speech_generated':False,'warmup_reflection_seconds':a.warmup,'native_post_filter':a.pf,'native_post_filter_beta':.02 if a.pf else None,'delay_compensation':'Fixed 1440 samples at 48k, official -D; reflected tail and full-hop padding','reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':bool(a.anchor),'parents':[a.anchor.name] if a.anchor else [],'input_folder':str(a.input),'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
