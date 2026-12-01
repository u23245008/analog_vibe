"""Weak symmetric pitch-comb refinement, input estimates only.
Concept: Valin, MMSP 2018, doi:10.1109/MMSP.2018.8547084, Section II-B.
Independent implementation; no RNNoise code, weights or provided reference audio.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt,find_peaks
from scipy.fft import rfft,irfft
from scipy.ndimage import median_filter,gaussian_filter1d

def period(z):
 z=z*np.hanning(len(z));z=z-z.mean();energy=np.r_[0.,np.cumsum(z*z)];lags=np.arange(40,268);corr=irfft(abs(rfft(z,n=2048))**2,n=2048)[lags]/np.sqrt((energy[-1]-energy[lags])*energy[len(z)-lags]+1e-20);peaks=find_peaks(corr)[0]
 if not len(peaks):return 80,0.
 top=float(corr[peaks].max())
 if top<=.01:return 80,0.
 acceptable=peaks[corr[peaks]>=max(.9*top,top-.025)];k=acceptable[0];return int(lags[k]),float(corr[k])

def prepare(b,g,sr):
 assert sr==16000 and b.shape==g.shape and b.ndim==1 and len(b)>1024;sos=butter(3,[70,900],btype='bandpass',fs=sr,output='sos');bf=sosfiltfilt(sos,b);gf=sosfiltfilt(sos,g);pad=1024;bp=np.pad(b,(pad,pad),mode='reflect');filtered=[np.pad(z,(pad,pad),mode='reflect') for z in [bf,gf]];centers=np.arange(0,len(b)+128,128);pitches=[];confidence=[];powers=[]
 for c in centers:
  p,q=[period(z[pad+c-512:pad+c+512]) for z in filtered];ratio=max(p[0],q[0])/min(p[0],q[0]);agree=abs(ratio-1)<.05 or abs(ratio-2)<.05;pitches.append(p[0]);confidence.append(min(p[1],q[1]) if agree else 0.);powers.append(float(np.mean(filtered[1][pad+c-256:pad+c+256]**2)))
 pitch=np.array(pitches);conf=np.array(confidence);stable=median_filter(pitch,size=5,mode='nearest');conf*=abs(pitch-stable)<np.maximum(4,.08*pitch);conf*=np.array(powers)>max(max(powers)*10**(-35/10),1e-12);return bp,centers,pitch,conf

def render(b,bp,centers,pitch,conf,strength,threshold):
 size=512;hop=128;pad=1024;window=np.hanning(size);freq=np.fft.rfftfreq(size,1/16000);knots=np.array([0,80,160,250,350,450,570,700,850,1000,1170,1370,1600,1850,2150,2500,2900,3400,4000,4800,6000,8000]);W=np.array([np.interp(freq,knots,np.eye(len(knots))[i]) for i in range(len(knots))]);out=np.zeros(len(b)+2*pad);norm=np.zeros_like(out);gate=gaussian_filter1d(np.clip((conf-threshold)/(1-threshold),0,1),1.)
 for c,T,v in zip(centers,pitch,gate):
  idx=np.arange(pad+c-256,pad+c+256);original=bp[idx];B=rfft(original*window);P=rfft(.5*(bp[idx-T]+bp[idx+T])*window);Y=B+strength*v*P;eb=(W*abs(B)[None,:]**2).sum(axis=1);ey=(W*abs(Y)[None,:]**2).sum(axis=1);bg=np.clip(np.sqrt((eb+1e-20)/(ey+1e-20)),.8,1.2);Y*=(W.T*bg[None,:]).sum(axis=1);frame=irfft(Y,n=size);out[idx]+=frame*window;norm[idx]+=window**2
 y=(out/np.maximum(norm,1e-12))[pad:pad+len(b)];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();return y

def main():
 base='r38_resolution_fusion_a10_p50';guide='r9_gap_exact';ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [base,guide]];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert set(names)==set(ms[1]['input_files']);recipes=[(s,t) for s in [.05,.1,.2] for t in [.6,.75]]
 def tag(s,t):return f'r43_pitch_s{round(s*100)}_t{round(t*100)}'
 for s,t in recipes:
  out=R/'runs'/tag(s,t);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 diag=[]
 for name in names:
  b,sr=sf.read(R/'runs'/base/name,dtype='float64');g,gsr=sf.read(R/'runs'/guide/name,dtype='float64');assert sr==gsr==16000;bp,centers,pitch,conf=prepare(b,g,sr);diag.append({'file':name,'confident_frames_fraction':float((conf>.6).mean())})
  for s,t in recipes:sf.write(R/'runs'/tag(s,t)/name,render(b,bp,centers,pitch,conf,s,t),sr,subtype='PCM_16')
 for s,t in recipes:
  (R/'runs'/tag(s,t)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,guide],'method':'Weak symmetric FIR pitch filter with two-estimate pitch agreement, temporal stability and per-band energy normalization','strength':s,'voicing_threshold':t,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'per_file_oracle_selection':False,'fixed_global_recipe':True,'source_reference':'https://jmvalin.ca/papers/rnnoise_mmsp2018.pdf','full_RNNoise_replication':False},indent=2));print(tag(s,t),flush=True)
 (R/'research_r43').mkdir(exist_ok=True);(R/'research_r43/diagnostics.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'rows':diag},indent=2))
if __name__=='__main__':main()
