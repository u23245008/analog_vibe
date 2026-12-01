"""Restore only observed speech supported by two independent neural estimates.
Physical target is original Noisy minus the new Train-Noisy noise estimate.
Supplied Clean, true scores, and category labels are never read.
"""
import sys
from pathlib import Path
import json,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 base='r73_view_delta_envelope50';front='r82_diverse_front100';parents=[base,front,'r9_gap_exact','r4_loco_dns'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);eligible=set(ms[1]['eligible_files']);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';recipes=[(mode,s) for mode in ['complex','magnitude'] for s in [.1,.25,.5]];rows=[]
 def tag(mode,s):return f'r87_voice_{mode}{round(s*100)}'
 for mode,s in recipes:
  out=R/'runs'/tag(mode,s);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];x,sr=sf.read(data/n,dtype='float64');assert sr==16000 and x.shape==(48000,) and all(vsr==sr and v.shape==x.shape for v,vsr in waves);b,t,g,l=[v for v,vsr in waves];B,T,G,L,X=[stft(v,nperseg=1024,noverlap=896)[2] for v in [b,t,g,l,x]];D=T-B;Noise=X-G;sm=lambda v:gaussian_filter(v,(1.,3.));power=lambda z:sm(abs(z)**2)
  def corr(a,c):return np.clip(sm((a*c.conj()).real)/np.sqrt(power(a)*power(c)+1e-20),-1,1)
  agreement=np.maximum(corr(G,L),0)**2;support=np.minimum.reduce([np.maximum(corr(D,z),0) for z in [B,G,L]])**2;noise_gate=1-np.clip((corr(D,Noise)-.7)/.3,0,1);gate=gaussian_filter(agreement*support*noise_gate,(1.,2.)) if n in eligible else np.zeros_like(abs(B));rms=lambda y:np.sqrt(np.mean(y*y)+1e-20);delta=D*np.minimum(1.,.2*np.sqrt(power(B))/(abs(D)+1e-20));lr=np.clip(np.log(abs(T)+1e-8)-np.log(abs(B)+1e-8),0,np.log(10)/20);rows.append({'file':n,'mean_voice_recovery_gate':float(gate.mean()),'eligible':n in eligible})
  for mode,s in recipes:
   Z=B+s*gate*delta if mode=='complex' else B*np.exp(s*gate*lr);y=istft(Z,nperseg=1024,noverlap=896)[1][:48000];d=y-b;d*=min(1.,.05*rms(b)/rms(d));y=b+d;y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(mode,s)/n,y,16000,subtype='PCM_16')
 for mode,s in recipes:
  name=tag(mode,s);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Recover observed physical speech only when the difference is positively coherent with baseline, public GAP and independent LoCoformer; suppress noise-coherent differences','mode':mode,'strength':s,'maximum_extra_change_RMS_fraction':.05,'Noisy_derived_baseline_rms_preserved':True,'maximum_complex_delta_fraction':.2,'maximum_magnitude_boost_db':1.,'reference_gain_or_time_fitted':False,'per_file_reference_metric_selection':False,'fixed_global_recipe':True,'new_speech_generated':False},indent=2))
 root=R/'research_r87';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes],'diagnostics':rows}))
if __name__=='__main__':main()
