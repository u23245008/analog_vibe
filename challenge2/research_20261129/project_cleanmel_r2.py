"""Noisy-derived predicted mel powers projected onto an existing output spectrum.
No reference WAV, score, filename-derived decisions, or reference alignment is read.
"""
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,time
import numpy as np,soundfile as sf,librosa
from scipy.signal import stft,istft,windows
from scipy.ndimage import gaussian_filter
BASES={'final':'pcs_25_new_cleanmel_L_map_basephase25','pre':'new_cleanmel_L_map_basephase25'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=['map','mask','mask_power','mask_floorless'],required=True);p.add_argument('--modes',nargs='+',choices=['suppress','protected','selective']);p.add_argument('--strengths',nargs='+',type=float,default=[.1,.25,.5]);p.add_argument('--bases',nargs='+',choices=['final','pre'],default=['final','pre']);p.add_argument('--base-name');p.add_argument('--tag',default='r2_mel');p.add_argument('--preserve-rms',action='store_true');a=p.parse_args();cache=R/f'noisy_only_cache/cleanmel_mel_{a.kind}';m=json.loads((cache/'complete.json').read_text());assert m['complete'] and m['provided_clean_used'] is False;names=sorted(m['input_files']);assert len(names)==164
 assert Path(a.tag).name==a.tag and (not a.base_name or Path(a.base_name).name==a.base_name)
 bases={'custom':a.base_name} if a.base_name else BASES
 F=librosa.filters.mel(sr=16000,n_fft=512,n_mels=80,norm='slaney').astype(np.float32);col=F.sum(axis=0)[:,None];valid=col[:,0]>1e-9;window=windows.hann(512,sym=False);scale=window.sum()
 for label,base in bases.items():
  if not a.base_name and label not in a.bases:continue
  parent=R/'runs'/base;pm=json.loads((parent/'inference_complete.json').read_text());assert pm['complete'] and pm['provided_clean_used_in_inference'] is False and set(names)==set(pm['input_files'])
  specs=[(mode,alpha) for mode in (a.modes or (['suppress','protected','selective'] if a.kind=='mask_power' else ['suppress','protected'])) for alpha in a.strengths];outdirs=[]
  for mode,alpha in specs:
   folder=R/'runs'/f'{a.tag}_{a.kind}_{label}_{mode}{int(alpha*100)}';folder.mkdir(exist_ok=True);assert not (folder/'inference_complete.json').exists();outdirs.append(folder)
  for name in names:
   x,sr=sf.read(parent/name,dtype='float32');assert sr==16000;data=np.load(cache/(Path(name).stem+'.npz'));assert int(data['frames'])==len(x) and int(data['sr'])==sr;target=data['power']
   _,_,S=stft(np.pad(x,(256,256),mode='reflect'),window=window,nperseg=512,noverlap=384,boundary=None,padded=False);S=S*scale;power=np.abs(S)**2;assert target.shape==(80,S.shape[1]);q=power.copy()
   # Positive multiplicative mel-power matching, initialized from the current speech.
   for _ in range(6):
    update=(F.T@(target/(F@q+1e-9)))/(col+1e-9);q[valid]*=update[valid];q=np.maximum(q,1e-15)
   loggain=gaussian_filter(.5*np.log((q+1e-12)/(power+1e-12)),(.7,.5));structure=np.clip(np.abs(S)/(np.quantile(np.abs(S),.8,axis=0,keepdims=True)+1e-6),0,1)
   for (mode,alpha),out in zip(specs,outdirs):
    if mode=='selective':
     gain=np.maximum(np.exp(alpha*np.minimum(loggain,0)),.35+.5*structure)
    else:
     gain=np.exp(alpha*np.clip(loggain,np.log(.6),np.log(1.5)));gain=np.minimum(gain,1 if mode=='suppress' else 1+.15*structure)
    gain[~valid]=1.;_,y=istft(S*gain/scale,window=window,nperseg=512,noverlap=384);y=y[:len(x)]
    if mode=='selective' or a.preserve_rms:y*=np.sqrt((np.dot(x,x)+1e-15)/(np.dot(y,y)+1e-15))
    assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
  for (mode,alpha),out in zip(specs,outdirs):
   (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':base,'method':'Exact Noisy-only CleanMel mel power matching with baseline phase','kind':a.kind,'mode':mode,'strength':alpha,'iterations':6,'noisy_only_cache':str(cache.relative_to(R)),'reference_based_parameters':False,'global_fixed_recipe':True,'Noisy_derived_baseline_rms_preserved':bool(a.preserve_rms or mode=='selective')},indent=2));print(out.name,flush=True)
if __name__=='__main__':main()
