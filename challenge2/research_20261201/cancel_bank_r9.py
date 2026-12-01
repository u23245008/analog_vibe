"""Coherence-gated noise-template subtraction; all features are Noisy-derived."""
import sys
from pathlib import Path
import sys,json,shutil,time,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--cache-only',action='store_true');parser.add_argument('--coverage',action='store_true');args=parser.parse_args();prefix='r9coverage' if args.coverage else 'r9'
 root=R/'noisy_only_cache/train_noise_bank_r9';m=json.loads((root/'complete.json').read_text());p=json.loads((root/('probe_coverage.json' if args.coverage else 'probe.json')).read_text());assert m['complete'] and p['complete'] and not m['provided_clean_used'] and not p['provided_clean_used']
 base='r8_gap_trainbank_wave25';expert='r9_gap_exact';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);assert len(names)==164
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';pre=R/'runs'/f'{prefix}_trainbank_input85';recipes=[(f'{prefix}_bank_direct25',.5,.1),(f'{prefix}_bank_direct50',1.,.25)];outputs=[pre]+[R/'runs'/tag for tag,_,_ in recipes]
 for d in outputs:
  d.mkdir(exist_ok=True)
  if args.cache_only:assert json.loads((d/'inference_complete.json').read_text())['complete']
  else:assert not (d/'inference_complete.json').exists()
 template_band=[70,7500] if args.coverage else [120,5500];sos=butter(3,template_band,btype='bandpass',fs=16000,output='sos');bank={};rows={r['file']:r for r in p['rows']};eligible=[];diagnostics=[];N=48000;started=time.time();cache_name='estimated_noise_coverage' if args.coverage else 'estimated_noise';noise_cache=root/cache_name;noise_cache.mkdir(exist_ok=True)
 enc=lambda z:stft(z,nperseg=512,noverlap=384)[2]
 dec=lambda z:istft(z,nperseg=512,noverlap=384)[1][:N]
 smooth=lambda z:gaussian_filter(z.real,(1.,6.))+1j*gaussian_filter(z.imag,(1.,6.))
 power=lambda z:gaussian_filter(abs(z)**2,(1.,6.))
 rms=lambda z:np.sqrt(np.mean(z*z)+1e-20)
 for i,n in enumerate(names):
  x,sr=sf.read(data/n,dtype='float64');b,bsr=sf.read(R/'runs'/base/n,dtype='float64');e,esr=sf.read(R/'runs'/expert/n,dtype='float64');assert sr==bsr==esr==16000 and x.shape==b.shape==e.shape==(N,)
  matches=rows[n]['matches']
  if abs(matches[0]['correlation'])<.55:
   if args.cache_only:continue
   sf.write(pre/n,x,sr,subtype='FLOAT')
   for tag,_,_ in recipes:shutil.copyfile(R/'runs'/base/n,R/'runs'/tag/n)
   continue
  eligible.append(n);X,B,E=[enc(z) for z in [x,b,e]];U=X-E;up=power(U);ep=power(E);speech=ep/(ep+up+1e-15);est=np.zeros_like(U);den=np.zeros_like(up);used=[]
  chosen=matches[:4]
  if args.coverage:
   available=[v for v in matches if abs(v['correlation'])>=.45];chosen=[];covered=np.zeros(N,dtype=bool)
   while available and len(chosen)<4:
    def utility(v):
     lo=max(0,v['lag_samples']);hi=min(N,N+v['lag_samples']);return abs(v['correlation'])**2*(np.sum(~covered[lo:hi])+.001*(hi-lo))
    selected=available[0] if not chosen else max(available,key=utility);available.remove(selected);chosen.append(selected);covered[max(0,selected['lag_samples']):min(N,N+selected['lag_samples'])]=True
  for match in chosen:
   if abs(match['correlation'])<.45:continue
   name=match['reference'];assert name.split('_')[0]!=n.split('_')[0]
   if name not in bank:bank[name]=sosfiltfilt(sos,sf.read(root/'residuals'/name,dtype='float64')[0])
   raw=bank[name];lag=match['lag_samples'];begin=max(0,lag);end=min(N,N+lag);sb=max(0,-lag);q=np.zeros(N);part=raw[sb:sb+end-begin].copy();fade=min(160,len(part)//4);ramp=np.sin(np.linspace(0,np.pi/2,fade))**2;part[:fade]*=ramp;part[-fade:]*=ramp[::-1];q[begin:end]=part;Q=enc(q);qp=power(Q);cross=smooth(U*Q.conj());coh=np.clip(abs(cross)**2/(up*qp+1e-18),0,1);confidence=np.clip((coh-.35)/.55,0,1);transfer=cross/(qp+1e-15);w=abs(match['correlation'])**4;valid=qp>np.maximum(qp.max()*1e-8,1e-18);est+=w*valid*confidence*transfer*Q;den+=w*valid;used.append(match)
  estimate=np.divide(est,den,out=np.zeros_like(est),where=den>0);estimate*=1-.25*speech;estimate*=np.minimum(1.,.95*abs(U)/(abs(estimate)+1e-15));sf.write(noise_cache/n,dec(estimate),sr,subtype='FLOAT')
  if args.cache_only:continue
  conditioned=dec(X-.85*estimate);conditioned*=min(1.,.999/max(float(abs(conditioned).max()),1e-12));sf.write(pre/n,conditioned,sr,subtype='FLOAT')
  qp=power(estimate);bp=power(B);cross=smooth(B*estimate.conj());coh=np.clip(abs(cross)**2/(bp*qp+1e-18),0,1);delta=np.clip((coh-.2)/.6,0,1)*cross/(qp+1e-15)*estimate
  for tag,strength,bound in recipes:
   change=strength*delta;change*=np.minimum(1.,bound*abs(B)/(abs(change)+1e-15));y=dec(B-change);y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(R/'runs'/tag/n,y,sr,subtype='PCM_16')
  cover=np.zeros(N,dtype=bool)
  for v in used:cover[max(0,v['lag_samples']):min(N,N+v['lag_samples'])]=True
  diagnostics.append({'file':n,'references':used,'template_coverage_fraction':float(cover.mean()),'mean_estimate_to_residual_power':float(np.mean(abs(estimate)**2)/(np.mean(abs(U)**2)+1e-20))})
  if i==0 or (i+1)%32==0:print(json.dumps({'processed':i+1,'eligible':len(eligible),'seconds':time.time()-started}),flush=True)
 if args.cache_only:
  (root/(cache_name+'_complete.json')).write_text(json.dumps({'complete':True,'provided_clean_used':False,'eligible_files':eligible,'method':'Recomputed identical Noisy-only estimate; completed candidate WAVs left untouched'},indent=2));print(json.dumps({'cached_noise_estimates':len(eligible)}),flush=True);return
 common={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,expert],'eligible_files':eligible,'train_noise_source':'1296 Train Noisy residuals only; provided Clean excluded','same_speaker_references_excluded':True,'eligibility':'Noisy-derived waveform correlation >= .55 over >=1 second','reference_gain_or_time_fitted':False,'noise_alignment_uses':'Only Train-Noisy residuals and input Noisy residuals','fixed_global_recipe':True,'coherence_threshold':.35,'maximum_references':4,'speech_guard':'1-.25*Noisy-derived speech power fraction'}
 common.update({'coverage_greedy_selection':args.coverage,'template_bandpass_hz':template_band})
 (pre/'inference_complete.json').write_text(json.dumps({**common,'method':'Coherence-filtered Train-Noisy templates; 85% pre-subtraction','kind':'Intermediate Noisy preconditioner, not final voice output','unmatched_fallback':'Original Noisy samples','Noisy_derived_baseline_rms_preserved':False},indent=2))
 for tag,strength,bound in recipes:(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({**common,'method':'Bounded residual-noise cancellation on preferred output','strength':strength,'complex_change_bound_fraction':bound,'unmatched_fallback':'Exact previous numeric-best output','Noisy_derived_baseline_rms_preserved':True},indent=2))
 (root/('cancellation_coverage_diagnostics.json' if args.coverage else 'cancellation_diagnostics.json')).write_text(json.dumps(diagnostics,indent=2));(root/(cache_name+'_complete.json')).write_text(json.dumps({'complete':True,'provided_clean_used':False,'eligible_files':eligible,'method':'Noisy-only coherent noise estimates'},indent=2));print(json.dumps({'eligible':len(eligible),'seconds':time.time()-started}),flush=True)
if __name__=='__main__':main()
