"""Expand noise templates from Train/Noisy only, never provided Clean.
Keep the earlier 192 frozen-model residuals, fill remaining entries with
the existing public DPDFNet8 denoiser. No training or reference metrics.
"""
import sys
from pathlib import Path
import sys,argparse,json,time,hashlib
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from dpdfnet.api import _enhance_with_runtime
from dpdfnet.onnx_backend import build_runtime_model

def main():
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();assert 1<=a.workers<=4;data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';files=sorted(data.glob('*.wav'));assert len(files)==1296
 root=R/'noisy_only_cache/train_noise_bank_r9';cache=root/'residuals';cache.mkdir(parents=True,exist_ok=True);assert not (root/'complete.json').exists()
 old=R/'noisy_adaptation_r7';m=json.loads((old/'teacher_manifest.json').read_text());assert m['complete'] and not m['provided_clean_used'] and not m['validation_audio_used'];oldnames=set(m['input_files'])
 weight=R/'external/checkpoints/DPDFNet/onnx/dpdfnet8.onnx';runtime=build_runtime_model(weight);started=time.time();made=0
 def process(f):
  out=cache/f.name
  if out.exists():return False
  x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.shape==(48000,)
  if f.name in oldnames:
   with np.load(old/m['pseudo_sources_dir']/(f.stem+'.npz')) as z:noise=z['pseudo_noise'].copy()
  else:
   speech=_enhance_with_runtime(x,sr,runtime=runtime,model_sample_rate=16000,attn_limit_db=None);assert speech.shape==x.shape and np.isfinite(speech).all();noise=x-speech
  assert noise.shape==x.shape and np.isfinite(noise).all();sf.write(out,noise,sr,subtype='FLOAT');return True
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  for i,changed in enumerate(pool.map(process,files[:a.limit] if a.limit else files)):
   made+=int(changed)
   if changed and (made==1 or made%64==0):print(json.dumps({'completed_entries':i+1,'new_entries':made,'seconds':time.time()-started}),flush=True)
 present={f.name for f in cache.glob('*.wav')};complete=present=={f.name for f in files};j={'complete':complete,'provided_clean_used':False,'validation_audio_used_for_bank_construction':False,'input_files':[f.name for f in files],'completed_entries':len(present),'source':'Train Noisy only; 192 previous GAP/LoCo residuals plus DPDFNet8 residuals','dpdf_checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'inherited_teacher_manifest_sha256':hashlib.sha256((old/'teacher_manifest.json').read_bytes()).hexdigest(),'seconds_this_run':time.time()-started};(root/('complete.json' if complete else 'progress.json')).write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k!='input_files'}),flush=True)
if __name__=='__main__':main()
