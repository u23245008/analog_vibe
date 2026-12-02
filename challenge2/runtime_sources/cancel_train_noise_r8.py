"""Matched Train-Noisy residual cancellation, no supplied reference audio.
Eligibility and lags come exclusively from waveform correlations of model-
estimated noise. Unmatched files are exact copies of the selected baseline.
"""
import sys
from pathlib import Path
import sys,json,shutil,time
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt,stft,istft
from scipy.ndimage import gaussian_filter
root=R/'noisy_adaptation_r7';m=json.loads((root/'teacher_manifest.json').read_text());assert m['complete'] and not m['provided_clean_used'] and not m['validation_audio_used']
probe=json.loads((R/'noisy_only_cache/train_noise_bank_r8/probe.json').read_text());assert probe['complete'] and probe['provided_clean_used'] is False
data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);base='r6_band_50_25_10';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);assert len(names)==164
sos=butter(3,[120,5500],btype='bandpass',fs=16000,output='sos');bank={}
for name in m['input_files']:
 with np.load(root/m['pseudo_sources_dir']/(Path(name).stem+'.npz')) as f:bank[name]=sosfiltfilt(sos,f['pseudo_noise'].astype('float64'))
recipes=[('wave',.5,.15),('wave',1.,.15),('wave',1.,.3),('tf',.5,.25),('tf',1.,.25),('tf',1.,.5)]
def tag(r):return f'r8_bank_{r[0]}{int(r[1]*100)}_bound{int(r[2]*100)}'
for r in recipes:
 out=R/'runs'/tag(r);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
pre=R/'runs/r8_trainbank_input75';pre.mkdir(exist_ok=True);assert not (pre/'inference_complete.json').exists();template=R/'noisy_only_cache/train_noise_bank_r8/aligned';template.mkdir(exist_ok=True)
rows={v['file']:v for v in probe['rows']};eligible=[];diagnostics=[];started=time.time();N=48000
rms=lambda z:float(np.sqrt(np.mean(z*z)+1e-20))
encode=lambda z:stft(z,nperseg=512,noverlap=384)[2]
power=lambda z:gaussian_filter(abs(z)**2,(1.,6.))
cross=lambda a,b:gaussian_filter((a*b.conj()).real,(1.,6.))+1j*gaussian_filter((a*b.conj()).imag,(1.,6.))
for i,name in enumerate(names):
 matches=rows[name]['matches'];x,sr=sf.read(data/'validation/noisy'/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');e,esr=sf.read(R/'runs/r6_gap_predictor'/name,dtype='float64');assert sr==bsr==esr==16000 and x.shape==b.shape==e.shape==(N,)
 if abs(matches[0]['correlation'])<.55:
  for recipe in recipes:shutil.copyfile(R/'runs'/base/name,R/'runs'/tag(recipe)/name)
  sf.write(pre/name,x,sr,subtype='FLOAT');continue
 eligible.append(name);residual=sosfiltfilt(sos,x-e);qsum=np.zeros(N);weights=np.zeros(N);used=[]
 for match in matches[:3]:
  if abs(match['correlation'])<.45:continue
  q=bank[match['reference']];lag=match['lag_samples'];begin=max(0,lag);end=min(N,N+lag);source_begin=max(0,-lag);length=end-begin;part=q[source_begin:source_begin+length].copy();valid=residual[begin:end]
  coefficient=float(np.dot(valid,part)/(np.dot(part,part)+1e-15));part*=coefficient
  fade=min(160,length//4);ramp=np.sin(np.linspace(0,np.pi/2,fade))**2;part[:fade]*=ramp;part[-fade:]*=ramp[::-1];w=abs(match['correlation'])**2
  qsum[begin:end]+=w*part;weights[begin:end]+=w;used.append({**match,'Noisy_residual_gain':coefficient})
 q=np.divide(qsum,weights,out=np.zeros_like(qsum),where=weights>0)
 assert np.isfinite(q).all();sf.write(template/name,q,sr,subtype='FLOAT')
 conditioned=x-.75*q;conditioned*=min(1.,.999/max(float(abs(conditioned).max()),1e-12));sf.write(pre/name,conditioned,sr,subtype='FLOAT')
 B,Q,U,E=[encode(z) for z in [b,q,residual,e]];qp=power(Q);bp=power(B);up=power(U);ep=power(E);bq=cross(B,Q);uq=cross(U,Q)
 cb=np.clip(abs(bq)**2/(bp*qp+1e-18),0,1);cu=np.clip(abs(uq)**2/(up*qp+1e-18),0,1)
 confidence=np.clip((cb-.1)/.6,0,1)*np.clip((cu-.35)/.5,0,1);speech=ep/(ep+up+1e-15);confidence*=1-.5*speech
 transfer=bq/(qp+1e-15);noise_transfer=uq/(qp+1e-15);transfer*=np.minimum(1.,1.5*abs(noise_transfer)/(abs(transfer)+1e-15))
 coefficient=float(np.dot(b,q)/(np.dot(q,q)+1e-15));diagnostics.append({'file':name,'references':used,'template_coverage_fraction':float(np.mean(weights>0)),'baseline_wave_coefficient':coefficient,'mean_tf_confidence':float(confidence.mean())})
 for recipe in recipes:
  mode,strength,bound=recipe
  if mode=='wave':
   delta=coefficient*q;delta*=min(1.,bound*rms(b)/rms(delta));y=b-strength*delta
  else:
   delta=strength*confidence*transfer*Q;delta*=np.minimum(1.,bound*abs(B)/(abs(delta)+1e-15));y=istft(B-delta,nperseg=512,noverlap=384)[1][:N]
  y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(recipe)/name,y,sr,subtype='PCM_16')
 if i==0 or (i+1)%32==0:print(json.dumps({'processed':i+1,'eligible_so_far':len(eligible),'seconds':time.time()-started}),flush=True)
common={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,'r6_gap_predictor'],'train_noise_source':'192 Train-Noisy minus predictive-ensemble estimates; no supplied Clean','eligibility':'Noisy residual/template normalized correlation >= .55 over at least 1 second; no metric-based routing','eligible_files':eligible,'unmatched_fallback':'Exact preferred-baseline PCM copy','template_bandpass_hz':[120,5500],'maximum_references':3,'minimum_secondary_correlation':.45,'reference_gain_or_time_fitted':False,'noise_template_alignment_uses':'Noisy-derived noise residuals only, never reference speech','fixed_global_recipe':True}
for recipe in recipes:
 (R/'runs'/tag(recipe)/'inference_complete.json').write_text(json.dumps({**common,'method':'Matched Train-Noisy residual adaptive cancellation','recipe':recipe,'Noisy_derived_baseline_rms_preserved':True},indent=2));print(tag(recipe),flush=True)
(pre/'inference_complete.json').write_text(json.dumps({**common,'method':'Input Noisy preconditioning with .75 estimated coherent noise subtraction','kind':'Intermediate Noisy-derived input and direct-cancellation ablation','unmatched_fallback':'Original Noisy samples','Noisy_derived_baseline_rms_preserved':False},indent=2))
(R/'noisy_only_cache/train_noise_bank_r8/cancellation_diagnostics.json').write_text(json.dumps(diagnostics,indent=2));print(pre.name,flush=True)
