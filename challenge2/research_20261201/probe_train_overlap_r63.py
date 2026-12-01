"""Explore redundant speech observations in Train Noisy only; no labels/code."""
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import json,re,time
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
from scipy.fft import rfft,irfft
R=Path(__file__).resolve().parent
def main():
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used'];names=bm['input_files'];index={};cache={};sos=butter(3,[200,6000],fs=16000,btype='bandpass',output='sos');N=48000;F=96000;lags=np.arange(-32000,32001);indices=np.where(lags>=0,lags,F+lags);started=time.time();rows=[]
 for n in names:
  m=re.fullmatch(r'(.+_seg)(\d+)_noisy.wav',n);assert m;index[(m[1],int(m[2]))]=n
 def load(n):
  if n not in cache:
   x,sr=sf.read(data/n,dtype='float32');res,rsr=sf.read(bank/'residuals'/n,dtype='float32');assert sr==rsr==16000 and x.shape==res.shape==(N,);p=R/'noisy_only_cache/train_gap_native_r34/voices'/n
   if p.exists():g,gsr=sf.read(p,dtype='float32');assert gsr==sr and g.shape==x.shape
   else:g=x-res
   g=sosfiltfilt(sos,g).astype('float32');noise=sosfiltfilt(sos,x).astype('float32')-g;cache[n]=(g,noise)
  return cache[n]
 for (prefix,k),n in sorted(index.items()):
  other=index.get((prefix,k+1))
  if other is None:continue
  g1,n1=load(n);g2,n2=load(other);e1=np.r_[0.,np.cumsum(g1.astype('float64')**2)];e2=np.r_[0.,np.cumsum(g2.astype('float64')**2)];a=np.where(lags>=0,e1[-1]-e1[lags.clip(min=0)],e1[(N+lags).clip(max=N)]);b=np.where(lags>=0,e2[N-lags.clip(min=0)],e2[-1]-e2[(-lags).clip(min=0)]);cross=irfft(rfft(g1,n=F)*rfft(g2,n=F).conj(),n=F)[indices];corr=cross/np.sqrt(a*b+1e-20);j=int(np.argmax(abs(corr)));lag=int(lags[j]);lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);v=n1[lo:hi];w=n2[sb:sb+hi-lo];nc=float(np.dot(v,w)/np.sqrt(np.dot(v,v)*np.dot(w,w)+1e-20));value=float(corr[j]);ratio=float(abs(value)/(np.median(abs(corr))+1e-12));rows.append({'query':n,'other':other,'speech_estimate_correlation':value,'noise_estimate_correlation':nc,'lag_samples':lag,'overlap_samples':N-abs(lag),'peak_to_median_correlation_ratio':ratio,'candidate_only_not_ground_truth_proof':True})
 viable=[v for v in rows if abs(v['speech_estimate_correlation'])>=.95 and abs(v['noise_estimate_correlation'])<.2 and v['peak_to_median_correlation_ratio']>=10];root=R/'research_r63';root.mkdir(exist_ok=True);(root/'Noisy_only_overlap_probe.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'validation_audio_used':False,'source':'Train Noisy and frozen-model Noisy estimates only','training_started':False,'pairs_examined':len(rows),'viable_candidate_pairs':len(viable),'criteria':{'min_estimated_speech_correlation':.95,'max_estimated_noise_correlation':.2,'min_peak_to_median_ratio':10,'min_overlap_samples':16000},'viable':viable,'top_estimated_speech_pairs':sorted(rows,key=lambda v:abs(v['speech_estimate_correlation']),reverse=True)[:20],'seconds':time.time()-started},indent=2));print(json.dumps({'pairs':len(rows),'viable_candidates':len(viable),'seconds':time.time()-started}),flush=True)
if __name__=='__main__':main()
