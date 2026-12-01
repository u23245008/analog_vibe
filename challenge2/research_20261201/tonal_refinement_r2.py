"""Conservative harmonic-protected persistent-tone suppression. No supplied Clean."""
import sys
from pathlib import Path
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import median_filter,gaussian_filter,maximum_filter1d
R=Path(__file__).resolve().parent
BASE='pcs_25_new_cleanmel_L_map_basephase25'

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 source=R/'runs'/BASE;meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False;names=meta['input_files'];assert len(names)==164
 strengths=[.25,.5,.75];outs=[R/'runs'/f'r2_tone{int(s*100)}' for s in strengths]
 for out in outs:out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 records=[];nfft=1024;hop=256;freq=np.arange(nfft//2+1)*16000/nfft;f0s=np.arange(75.,401.,2.);hs=np.arange(1,11);indices=np.rint(f0s[:,None]*hs[None,:]/(16000/nfft)).astype(int);indices=np.minimum(indices,nfft//2)
 for filename in names:
  x,sr=sf.read(source/filename,dtype='float32');noisy,nsr=sf.read(a.noisy/filename,dtype='float32');assert sr==nsr==16000 and x.shape==noisy.shape
  _,_,X=stft(x,nperseg=nfft,noverlap=nfft-hop);_,_,N=stft(noisy-x,nperseg=nfft,noverlap=nfft-hop);power=np.abs(X)**2
  persistent=np.quantile(power,.3,axis=1);local=median_filter(persistent,size=17,mode='nearest');prominence=persistent/(local+1e-12)
  tonal=np.clip((10*np.log10(prominence+1e-9)-6)/12,0,1);tonal[(freq<500)|(freq>7000)]=0;tonal=maximum_filter1d(tonal,3)
  # A pitched speech frame needs several supporting harmonics, not a single alarm line.
  whiten=np.abs(X)/(median_filter(np.abs(X),size=(15,1),mode='nearest')+1e-7);harmonics=whiten[indices,:]
  supporting=(harmonics>2.0).sum(axis=1);score=(np.minimum(np.log1p(harmonics),3)/np.sqrt(hs)[None,:,None]).sum(axis=1);score=np.where(supporting>=4,score,0)
  best=np.argmax(score,axis=0);f0=f0s[best];voiced=np.max(score,axis=0)>5.
  distance=np.abs(freq[:,None]/f0[None,:]-np.rint(freq[:,None]/f0[None,:]))*f0[None,:]
  width=np.maximum(22.,.008*freq)[:,None];protect=np.exp(-.5*(distance/width)**4)*voiced[None,:]
  residual=np.quantile(np.abs(N)**2,.3,axis=1);residenc=np.clip(residual/(persistent+1e-12),0,1)
  stationary=np.minimum(persistent[:,None]/(power+1e-12),1.)
  cue=tonal[:,None]*residenc[:,None]*stationary*(1-protect);cue=gaussian_filter(cue,(.5,1.))
  for s,out in zip(strengths,outs):
   gain=np.clip(np.sqrt(np.maximum(1-s*cue,0)),.75,1);_,z=istft(X*gain,nperseg=nfft,noverlap=nfft-hop);z=z[:len(x)];assert z.shape==x.shape and np.isfinite(z).all();sf.write(out/filename,np.clip(z,-1,1-1/32768),sr,subtype='PCM_16')
  records.append({'file':filename,'tonal_bins':int((tonal>.2).sum()),'voiced_frames':int(voiced.sum()),'estimated_attenuation_cue_mean':float(cue.mean())})
 for s,out in zip(strengths,outs):
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':BASE,'method':'Persistent tone suppression with multi-harmonic speech protection','strength':s,'minimum_gain':.75,'reference_based_parameters':False,'per_file_oracle':False},indent=2));(out/'noisy_only_diagnostics.json').write_text(json.dumps(records,indent=2));print(out.name,flush=True)
if __name__=='__main__':main()
