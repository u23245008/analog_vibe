"""Blind multi-recording noise cancellation. Supplied Clean is never accessed.
Neighbor discovery and alignment use only Noisy-derived residuals; no file-name rules.
Independent other utterances supply noisy references, not ground-truth speech.
"""
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import json,argparse
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.fft import rfft,irfft,next_fast_len
from scipy.ndimage import gaussian_filter1d
R=Path(__file__).resolve().parent;BASE='pcs_25_new_cleanmel_L_map_basephase25'

def align(x,lag):
 y=np.zeros_like(x);v=np.zeros_like(x)
 if lag>=0:y[lag:]=x[:len(x)-lag];v[lag:]=1
 else:y[:len(x)+lag]=x[-lag:];v[:len(x)+lag]=1
 return y,v

def sfour(x):return stft(x,nperseg=1024,noverlap=768)[2]
def smooth(x):return gaussian_filter1d(x,1.2,mode='nearest')

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--threshold',type=float,default=.55);parser.add_argument('--tag',default='shared');a=parser.parse_args();assert a.tag.replace('_','').isalnum() and 0<a.threshold<1
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);meta=json.loads((R/'runs'/BASE/'inference_complete.json').read_text());teacher=json.loads((R/'runs/dpdf_mix10/inference_complete.json').read_text());assert meta['complete'] and teacher['complete'] and meta['provided_clean_used_in_inference'] is False and teacher['provided_clean_used_in_inference'] is False
 names=sorted(meta['input_files']);cache=np.load(R/'noisy_only_cache/r2_noise_recurrence_matrix.npz');assert list(cache['names'])==names and len(names)==164;C=cache['scores'];L=cache['lags'];raw=[];base=[];resid=[]
 for name in names:
  x,sr=sf.read(data/'validation/noisy'/name,dtype='float32');b,br=sf.read(R/'runs'/BASE/name,dtype='float32');t,tr=sf.read(R/'runs/dpdf_mix10'/name,dtype='float32');assert sr==br==tr==16000 and x.shape==b.shape==t.shape;raw.append(x);base.append(b);resid.append(x-t)
 raw=np.stack(raw);base=np.stack(base);resid=np.stack(resid);nfft=next_fast_len(2*resid.shape[1]);F=rfft(resid,n=nfft,axis=1);psd=np.mean(np.abs(F)**2,axis=0);white=(psd+psd.max()*1e-5)**(-.5);length=raw.shape[1]
 designs=[(f'r2_{a.tag}_cancel25',.25),(f'r2_{a.tag}_cancel50',.5),(f'r2_{a.tag}_cancel100',1.)];outs=[R/'runs'/n for n,s in designs];rawout=R/f'runs/r2_{a.tag}_noise_input';diagnostics=[]
 for folder in outs+[rawout]:folder.mkdir(exist_ok=True);assert not (folder/'inference_complete.json').exists()
 for i,name in enumerate(names):
  candidates=np.flatnonzero(np.abs(C[i])>=a.threshold);candidates=candidates[candidates!=i];candidates=sorted(candidates,key=lambda j:abs(C[i,j]),reverse=True)[:6];refs=[];weights=[];details=[]
  if len(candidates)>=2:
   for j in candidates:
    lag0=int(L[i,j])*4;search=np.arange(lag0-16,lag0+17);corr=irfft(F[i]*F[j].conj()*white,n=nfft)[search%nfft];lag=int(search[np.argmax(np.abs(corr))]);ref,coverage=align(resid[j],lag);coef=float(np.dot(resid[i]*coverage,ref)/(np.dot(ref,ref)+1e-15));ref=ref*coef;refs.append((ref,coverage));weights.append(float(C[i,j]**2));details.append({'neighbor':names[j],'correlation':float(C[i,j]),'lag_samples_16k':lag,'noisy_residual_scale':coef})
  if len(refs)<2:
   results=[base[i]]*len(designs);cleaned=raw[i];detail={'file':name,'neighbors':len(refs),'applied':False}
  else:
   w=np.asarray(weights);w=w/w.sum();reference=np.stack([x for x,v in refs]);cover=np.stack([v for x,v in refs]);den=(w[:,None]*cover).sum(axis=0);T=(w[:,None]*reference).sum(axis=0)/np.maximum(den,.1);T[den<.1]=0;TS=sfour(T);X=sfour(raw[i]);B=sfour(base[i]);RS=np.stack([sfour(x) for x,v in refs]);pT=smooth(np.mean(np.abs(TS)**2,axis=1));pEach=smooth(np.mean((w[:,None,None]*np.abs(RS)**2).sum(axis=0),axis=1));refcoh=np.clip(pT/(pEach+1e-13),0,1)
   cover_frame=np.interp(np.arange(TS.shape[1])*256,np.arange(length),den,left=0,right=0);cover_frame=np.clip((cover_frame-.2)/.5,0,1);refgate=np.clip((refcoh-.7)/.25,0,1)
   def estimate(S):
    cross=smooth(np.mean(S*TS.conj(),axis=1));pS=smooth(np.mean(np.abs(S)**2,axis=1));coh=np.clip(np.abs(cross)**2/(pS*pT+1e-20),0,1);H=cross/(pT+1e-12);H*=np.minimum(1,4/(np.abs(H)+1e-10));gate=refgate*np.clip((coh-.1)/.5,0,1);delta=H[:,None]*TS*gate[:,None]*cover_frame[None,:];delta*=np.minimum(1,.9*np.abs(S)/(np.abs(delta)+1e-12));return delta,coh,gate
   noiseB,cohB,gateB=estimate(B);noiseX,cohX,gateX=estimate(X);results=[]
   for _,strength in designs:
    _,z=istft(B-strength*noiseB,nperseg=1024,noverlap=768);results.append(z[:length])
   _,cleaned=istft(X-noiseX,nperseg=1024,noverlap=768);cleaned=cleaned[:length];detail={'file':name,'neighbors':len(refs),'applied':True,'references':details,'mean_processed_gate':float(gateB.mean()),'mean_raw_gate':float(gateX.mean()),'mean_reference_coherence':float(refcoh.mean()),'effective_neighbors':float(1/(w*w).sum())}
  for z,out in zip(results,outs):assert z.shape==base[i].shape and np.isfinite(z).all();sf.write(out/name,np.clip(z,-1,1-1/32768),16000,subtype='PCM_16')
  assert cleaned.shape==raw[i].shape and np.isfinite(cleaned).all();sf.write(rawout/name,np.clip(cleaned,-1,1-1/32768),16000,subtype='PCM_16');diagnostics.append(detail)
 for (tag,strength),out in zip(designs,outs):
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':BASE,'method':'Blind multi-recording coherent noise cancellation','strength':strength,'minimum_residual_correlation':a.threshold,'minimum_other_recordings':2,'maximum_other_recordings':6,'other_noisy_alignment_used':True,'provided_clean_alignment_used':False,'filename_based_oracle_rules':False,'all_neighbors_from_noisy_only':True},indent=2));(out/'noisy_only_diagnostics.json').write_text(json.dumps(diagnostics,indent=2));print(tag,flush=True)
 (rawout/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'method':'Noisy preprocessing by blind common-noise cancellation','all_neighbors_from_noisy_only':True,'provided_clean_alignment_used':False},indent=2));(rawout/'noisy_only_diagnostics.json').write_text(json.dumps(diagnostics,indent=2));print('Matched files',sum(d['applied'] for d in diagnostics),flush=True)
if __name__=='__main__':main()
