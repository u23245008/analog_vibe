"""Look for coherent noise templates in Train-Noisy model residuals.
No Clean, dataset CSV, true metrics or answer code. This only probes matches;
it does not claim these correlations are actual SNR or PESQ improvements.
"""
import sys
from pathlib import Path
import sys,json,time
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.fft import rfft,irfft
from scipy.signal import butter,sosfiltfilt
root=R/'noisy_adaptation_r7';m=json.loads((root/'teacher_manifest.json').read_text());assert m['complete'] and not m['provided_clean_used'] and not m['validation_audio_used']
d=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);names=m['input_files'];sos=butter(3,[120,5500],btype='bandpass',fs=16000,output='sos');bank=[]
for n in names:
 with np.load(root/m['pseudo_sources_dir']/(Path(n).stem+'.npz')) as f:z=f['pseudo_noise'].astype('float64')
 z=sosfiltfilt(sos,z);z-=z.mean();bank.append(z)
bank=np.stack(bank);N=48000;F=96000;lags=np.arange(-32000,32001);idx=np.where(lags>=0,lags,F+lags)
bf=rfft(bank,n=F,axis=-1,workers=4);cums=np.concatenate([np.zeros((len(bank),1)),np.cumsum(bank*bank,axis=1)],axis=1)
refenergy=np.where(lags[None]>=0,np.take(cums,N-lags.clip(min=0),axis=1),cums[:,-1:]-np.take(cums,(-lags).clip(min=0),axis=1))
targets=sorted((d/'validation/noisy').glob('*.wav'));assert len(targets)==164;rows=[];started=time.time()
for i,p in enumerate(targets):
 x,sr=sf.read(p,dtype='float64');s,ssr=sf.read(R/'runs/r6_gap_predictor'/p.name,dtype='float64');assert sr==ssr==16000 and x.shape==s.shape==(N,)
 z=sosfiltfilt(sos,x-s);z-=z.mean();cum=np.r_[0.,np.cumsum(z*z)];te=np.where(lags>=0,cum[-1]-cum[lags.clip(min=0)],cum[(N+lags).clip(max=N)])
 tf=rfft(z,n=F);best=[]
 for begin in range(0,len(bank),32):
  corr=irfft(tf[None]*bf[begin:begin+32].conj(),n=F,axis=-1,workers=4)[:,idx];normal=corr/np.sqrt(refenergy[begin:begin+32]*te[None]+1e-20);maxima=np.argmax(abs(normal),axis=1)
  for j,k in enumerate(maxima):best.append({'reference':names[begin+j],'lag_samples':int(lags[k]),'correlation':float(normal[j,k]),'overlap_samples':N-abs(int(lags[k]))})
 best.sort(key=lambda r:abs(r['correlation']),reverse=True);rows.append({'file':p.name,'matches':best[:4]})
 if i==0 or (i+1)%32==0:print(json.dumps({'done':i+1,'seconds':time.time()-started}),flush=True)
out=R/'noisy_only_cache/train_noise_bank_r8';out.mkdir(exist_ok=True);j={'complete':True,'provided_clean_used':False,'bank_origin':'Train Noisy minus frozen predictive-ensemble estimates','target_origin':'Validation Noisy minus public GAP estimate','bandpass_hz':[120,5500],'minimum_overlap_samples':16000,'files':164,'references':192,'matched_abs_correlation_at_least_055':sum(abs(r['matches'][0]['correlation'])>=.55 for r in rows),'rows':rows,'seconds':time.time()-started};(out/'probe.json').write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k!='rows'}),flush=True)
