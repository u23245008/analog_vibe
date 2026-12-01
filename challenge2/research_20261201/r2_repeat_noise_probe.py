"""Check for repeated coherent noise using only Noisy and eligible model residuals."""
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,time
import numpy as np,soundfile as sf
from scipy.signal import resample_poly
from scipy.fft import rfft,irfft,next_fast_len
R=Path(__file__).resolve().parent

def main():
 d=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);parent=R/'runs/dpdf_mix10';meta=json.loads((parent/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False;names=sorted(meta['input_files']);assert len(names)==164;signals=[]
 for n in names:
  x,sr=sf.read(d/'validation/noisy'/n,dtype='float32');y,ysr=sf.read(parent/n,dtype='float32');assert sr==ysr==16000 and x.shape==y.shape;z=resample_poly(x-y,1,4).astype(np.float32);z-=z.mean();signals.append(z)
 signals=np.stack(signals);length=signals.shape[1];nfft=next_fast_len(2*length);spec=rfft(signals,n=nfft,axis=1);psd=np.mean(np.abs(spec)**2,axis=0);weight=(psd+np.max(psd)*1e-5)**(-.25);spec*=weight[None,:];filtered=irfft(spec,n=nfft,axis=1)[:,:length];norm=np.sqrt((filtered**2).sum(axis=1));spec=rfft(filtered/(norm[:,None]+1e-20),n=nfft,axis=1)
 lagmax=4000;idx=np.r_[np.arange(lagmax+1),np.arange(nfft-lagmax,nfft)];lags=np.r_[np.arange(lagmax+1),np.arange(-lagmax,0)];pairs=[];best=[]
 for i in range(len(names)):
  cross=irfft(spec[i,None,:]*spec.conj(),n=nfft,axis=1)[:,idx];jidx=np.argmax(np.abs(cross),axis=1);scores=cross[np.arange(len(names)),jidx];scores[i]=0;best.append(float(np.abs(scores).max()))
  for j in range(i+1,len(names)):pairs.append({'a':names[i],'b':names[j],'normalized_residual_correlation':float(scores[j]),'lag_samples_4k':int(lags[jidx[j]])})
 scores=np.zeros((len(names),len(names)),dtype=np.float32);shifts=np.zeros_like(scores,dtype=np.int32)
 for item in pairs:
  i=names.index(item['a']);j=names.index(item['b']);scores[i,j]=scores[j,i]=item['normalized_residual_correlation'];shifts[i,j]=item['lag_samples_4k'];shifts[j,i]=-item['lag_samples_4k']
 np.savez_compressed(R/'noisy_only_cache/r2_noise_recurrence_matrix.npz',scores=scores,lags=shifts,names=np.asarray(names))
 pairs.sort(key=lambda p:abs(p['normalized_residual_correlation']),reverse=True);out={'provided_clean_used':False,'source':'Noisy minus eligible dpdf_mix10 output; no reference data','files':len(names),'downsample_rate':4000,'minimum_overlap_seconds':2.,'fractional_global_PSD_whitening':.5,'best_match_median':float(np.median(best)),'best_match_q90':float(np.quantile(best,.9)),'max_correlation':float(max(best)),'pairs_abs_correlation_above_05':sum(abs(x['normalized_residual_correlation'])>.5 for x in pairs),'top_pairs':pairs[:30]};(R/'noisy_only_cache/r2_noise_recurrence.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='top_pairs'}));print(json.dumps(pairs[:4]))
if __name__=='__main__':main()
