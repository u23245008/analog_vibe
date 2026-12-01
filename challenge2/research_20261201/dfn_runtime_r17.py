"""Offline DeepFilterNet3 wrapper using the pinned official native runtime.
Accepts Noisy waveforms only; explicit resampling and known algorithmic delay.
Each file gets a fresh native process/model state, avoiding cross-file leakage.
"""
import sys
from pathlib import Path
import sys,subprocess,math
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import resample_poly

def enhance_mono(x,sr,workdir,pf=False,warmup=.5):
 x=np.asarray(x,dtype='float32');assert x.ndim==1 and sr>0 and np.isfinite(x).all()
 if len(x)==0 or np.max(abs(x))<1e-6:return x.copy()
 workdir=Path(workdir);workdir.mkdir(parents=True,exist_ok=True);factor=math.gcd(sr,48000);wave=resample_poly(x,48000//factor,sr//factor).astype('float32');prefix=int(warmup*48000);tail=1440;extra=(-len(wave)-prefix-tail)%480;padded=np.pad(wave,(prefix,tail+extra),mode='reflect' if len(wave)>1 else 'edge');inp=workdir/'noisy48.wav';sf.write(inp,padded,48000,subtype='FLOAT');out=workdir/'out';out.mkdir(exist_ok=True);cmd=[str(R/'external/deepfilternet_native/deep-filter.exe'),'-m',str(R/'external/checkpoints/DeepFilterNet3/DeepFilterNet3_onnx.tar.gz'),'-D','-o',str(out)];cmd+=(['--pf','--pf-beta','.02'] if pf else []);cmd.append(str(inp));p=subprocess.run(cmd,capture_output=True,text=True)
 if p.returncode:raise RuntimeError(p.stderr)
 v,vsr=sf.read(out/'noisy48.wav',dtype='float32');assert vsr==48000 and v.ndim==1 and len(v)>=prefix+len(wave) and np.isfinite(v).all();v=v[prefix:prefix+len(wave)];v=resample_poly(v,sr//factor,48000//factor).astype('float32');v=np.pad(v,(0,max(0,len(x)-len(v))))[:len(x)];assert v.shape==x.shape;return v

def enhance_audio(x,sr,workdir,**kwargs):
 x=np.asarray(x,dtype='float32');mono=x.ndim==1;work=x[:,None] if mono else x;assert work.ndim==2
 out=np.column_stack([enhance_mono(work[:,c],sr,Path(workdir)/f'ch{c}',**kwargs) for c in range(work.shape[1])]);return out[:,0] if mono else out
