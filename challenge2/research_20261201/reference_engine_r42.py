"""Filename-independent Noisy reference engine for new 16kHz/3s inputs.
No evaluation, supplied Clean, cached query matches or query metadata are used.
"""
import sys
from pathlib import Path
import sys,json,types
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt,stft,istft
from scipy.fft import rfft,irfft
import common_blue_r17 as common

class NoisyReferenceEngine:
 def __init__(self,train_noisy,residuals,names,voice_root=None,fft_size=1024):
  self.train_noisy=Path(train_noisy);self.residuals=Path(residuals);self.voice_root=Path(voice_root) if voice_root else None;self.names=sorted(set(names));assert self.names and all(Path(n).name==n for n in self.names);self.fft_size=fft_size;self.N=48000;self.F=96000;self.lags=np.arange(-32000,32001);self.indices=np.where(self.lags>=0,self.lags,self.F+self.lags);self.match_filter=butter(3,[120,5500],btype='bandpass',fs=16000,output='sos');self.analysis_filter=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');self.ref_cache={};spectra=[];energies=[]
  for name in self.names:
   n,sr=sf.read(self.residuals/name,dtype='float32');assert sr==16000 and n.shape==(self.N,)
   if self.voice_root and (self.voice_root/name).exists():
    raw,rsr=sf.read(self.train_noisy/name,dtype='float32');v,vsr=sf.read(self.voice_root/name,dtype='float32');assert rsr==vsr==sr and raw.shape==v.shape==n.shape;n=raw-v
   n=sosfiltfilt(self.match_filter,n).astype('float32');n-=n.mean();spectra.append(rfft(n,n=self.F));energies.append(np.r_[np.float32(0),np.cumsum(n*n,dtype='float32')])
  self.bank_fft=np.stack(spectra);self.bank_energy=np.stack(energies);del spectra,energies
  self.enc=lambda x:stft(x,nperseg=self.fft_size,noverlap=self.fft_size-128)[2];self.dec=lambda z:istft(z,nperseg=self.fft_size,noverlap=self.fft_size-128)[1][:self.N];namespace=dict(common.estimate.__globals__);namespace['enc']=self.enc;namespace['dec']=self.dec;self.estimate=types.FunctionType(common.estimate.__code__,namespace,'estimate_new_input',common.estimate.__defaults__)

 def retrieve(self,x,g):
  assert x.shape==g.shape==(self.N,);u=sosfiltfilt(self.match_filter,x-g).astype('float32');u-=u.mean();U=rfft(u,n=self.F);energy=np.r_[0.,np.cumsum(u.astype('float64')**2)];qe=np.where(self.lags>=0,energy[-1]-energy[self.lags.clip(min=0)],energy[(self.N+self.lags).clip(max=self.N)]);candidates=[]
  for start in range(0,len(self.names),16):
   c=self.bank_energy[start:start+16];be=np.where(self.lags[None,:]>=0,np.take(c,self.N-self.lags.clip(min=0),axis=1),c[:,-1:]-np.take(c,(-self.lags).clip(min=0),axis=1));be=np.maximum(be,0);cross=irfft(U[None,:]*self.bank_fft[start:start+16].conj(),n=self.F,axis=1,workers=2)[:,self.indices];coh=cross/np.sqrt(be*qe[None,:]+1e-20);best=np.argmax(abs(coh),axis=1)
   for j,k in enumerate(best):candidates.append({'reference':self.names[start+j],'lag_samples':int(self.lags[k]),'correlation':float(coh[j,k])})
  candidates.sort(key=lambda r:abs(r['correlation']),reverse=True);return candidates

 def precondition(self,x,g,strength=1.15,exclude_references=(),return_details=False):
  x=np.asarray(x,dtype='float64');g=np.asarray(g,dtype='float64');assert x.shape==g.shape==(self.N,) and np.isfinite(x).all() and np.isfinite(g).all();matches=self.retrieve(x,g);refs=[];speakers=set();chosen=[];query_voice=sosfiltfilt(self.analysis_filter,g)
  if not matches or abs(matches[0]['correlation'])<.6:return x.copy(),{'eligible':False,'reason':'No confident Noisy-only match'}
  for m in matches:
   name=m['reference'];speaker=name.split('_')[0]
   if name in exclude_references or abs(m['correlation'])<.35 or speaker in speakers:continue
   if name not in self.ref_cache:
    raw,sr=sf.read(self.train_noisy/name,dtype='float64');n,nsr=sf.read(self.residuals/name,dtype='float64');assert sr==nsr==16000;v=raw-n
    if self.voice_root and (self.voice_root/name).exists():v,vsr=sf.read(self.voice_root/name,dtype='float64');assert vsr==sr
    self.ref_cache[name]=(raw,sosfiltfilt(self.analysis_filter,raw),sosfiltfilt(self.analysis_filter,v))
   raw,a,v=self.ref_cache[name]
   if np.array_equal(raw,x):continue
   lag=m['lag_samples'];lo=max(0,lag);hi=min(self.N,self.N+lag);sb=max(0,-lag);vv=v[sb:sb+hi-lo];target=query_voice[lo:hi];voice_corr=float(np.dot(vv,target)/np.sqrt(np.dot(vv,vv)*np.dot(target,target)+1e-20))
   if abs(voice_corr)>.6:continue
   refs.append((a,v,lag,abs(m['correlation'])));speakers.add(speaker);chosen.append(m)
   if len(refs)>=32:break
  info=self.estimate(sosfiltfilt(self.analysis_filter,x),query_voice,refs) if len(refs)>=6 and max(abs(m['correlation']) for m in chosen)>=.6 else None
  if info is None:return x.copy(),{'eligible':False,'reason':'Insufficient independent-reference confidence','matches':chosen}
  y=self.dec(self.enc(x)-strength*info['noise']);assert y.shape==x.shape and np.isfinite(y).all();metadata={'eligible':True,'matches':chosen,'reference_count':info['references'],'confidence':info['trusted'],'query_filename_or_noise_label_used':False}
  if return_details:metadata['_components']=info
  return y,metadata
