"""Recover observed speech only where Noisy-only noise uncertainty is low."""
import sys
import common_blue_r17 as q
from common_blue_r17 import R
from pathlib import Path
import json,shutil,time
import numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter

def main():
 q.enc=lambda x:stft(x,nperseg=1024,noverlap=896)[2];q.dec=lambda z:istft(z,nperseg=1024,noverlap=896)[1][:48000];base='r38_resolution_fusion_a10_p50';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);bank=R/'noisy_only_cache/train_noise_bank_r9';probe=json.loads((R/'research_r18/expanded_probe.json').read_text());assert probe['complete'] and not probe['provided_clean_used'];rows={r['file']:r for r in probe['rows']};recipes=[(m,s) for m in ['complex','magnitude'] for s in [.1,.25,.5]];stored={};sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');diagnostics=[];start=time.time()
 def tag(m,s):return f'r46_physical_{m}{round(s*100)}'
 for m,s in recipes:
  out=R/'runs'/tag(m,s);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:
  x,sr=sf.read(data/'validation/noisy'/name,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');assert sr==gsr==bsr==16000 and x.shape==g.shape==b.shape==(48000,);refs=[];speakers=set()
  for m in rows[name]['matches']:
   ref=m['reference'];speaker=ref.split('_')[0]
   if abs(m['correlation'])<.35 or speaker in speakers:continue
   if ref not in stored:
    raw,rsr=sf.read(data/'train/noisy'/ref,dtype='float64');n,nsr=sf.read(bank/'residuals'/ref,dtype='float64');assert rsr==nsr==16000;stored[ref]=(sosfiltfilt(sos,raw),sosfiltfilt(sos,raw-n))
   refs.append((*stored[ref],m['lag_samples'],abs(m['correlation'])));speakers.add(speaker)
   if len(refs)>=32:break
  info=q.estimate(sosfiltfilt(sos,x),sosfiltfilt(sos,g),refs) if refs and abs(rows[name]['matches'][0]['correlation'])>=.6 else None
  if info is None:
   for m,s in recipes:shutil.copyfile(R/'runs'/base/name,R/'runs'/tag(m,s)/name)
   continue
  X,B,G=[q.enc(v) for v in [x,b,g]];T=X-info['raw_template'];smooth=lambda a:gaussian_filter(a,(1.,3.));ps=smooth(abs(B)**2);pn=info['common_power'];c=info['confidence'];hp=np.clip(abs(info['raw_template'])**2/(abs(info['common_mean'])**2+1e-20),.5,2);uncertainty=smooth(hp*info['uncertainty'])+np.maximum(smooth(abs(X-G)**2)-pn,0);snr=10*np.log10((ps+1e-20)/(uncertainty+1e-20));cross=B*T.conj();coh=np.clip(abs(smooth(cross.real)+1j*smooth(cross.imag))**2/(smooth(abs(B)**2)*smooth(abs(T)**2)+1e-20),0,1);gate=gaussian_filter(c*c*np.clip((snr-20)/15,0,1)*np.clip((coh-.8)/.2,0,1),(1.,2.));diagnostics.append({'file':name,'mean_gate':float(gate.mean()),'active_gate_fraction':float((gate>.05).mean())})
  for mode,strength in recipes:
   target=T if mode=='complex' else abs(T)*np.exp(1j*np.angle(B));delta=target-B;delta*=np.minimum(1.,.5*np.sqrt(ps)/(abs(delta)+1e-15));y=q.dec(B+strength*gate*delta);y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(mode,strength)/name,y,16000,subtype='PCM_16')
  if len(diagnostics)%16==0:print(json.dumps({'physical_queries':len(diagnostics),'seconds':time.time()-start}),flush=True)
 for mode,s in recipes:
  (R/'runs'/tag(mode,s)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,'r9_gap_exact'],'method':'Noisy minus full common-noise template restoration, gated by reference uncertainty, estimated target SNR and baseline/physical coherence','mode':mode,'strength':s,'estimated_target_snr_start_db':20,'estimated_target_snr_full_db':35,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'per_file_oracle_selection':False,'fixed_global_recipe':True},indent=2));print(tag(mode,s),flush=True)
 (R/'research_r46').mkdir(exist_ok=True);(R/'research_r46/diagnostics.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'rows':diagnostics},indent=2))
if __name__=='__main__':main()
