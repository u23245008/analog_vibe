"""Bounded speech-supported observation adding only on unmatched Noisy inputs.
All confidence and corrections come from Noisy and frozen-model outputs.
"""
import sys
from pathlib import Path
import sys,json,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
parents=['r9_consensus_decoupled_a25_p100','r9_gap_exact','r5_loco_diverse5'];metas=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in metas);names=sorted(metas[0]['input_files']);assert len(names)==164 and all(set(m['input_files'])==set(names) for m in metas);known=set(json.loads((R/'runs/r9consensus_trainbank_input/inference_complete.json').read_text())['eligible_files']);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';strengths=[.03,.1,.25];tag=lambda a:'r11_unmatched_detail_a'+str(int(a*100))
for a in strengths:
 out=R/'runs'/tag(a);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
enc=lambda x:stft(x,nperseg=400,noverlap=300)[2];power=lambda x:gaussian_filter(abs(x)**2,(1.,4.));rms=lambda x:np.sqrt(np.mean(x*x)+1e-20)
for name in names:
 if name in known:
  for a in strengths:shutil.copyfile(R/'runs'/parents[0]/name,R/'runs'/tag(a)/name)
  continue
 waves=[sf.read(R/'runs'/p/name,dtype='float64') for p in parents];x,sr=sf.read(data/name,dtype='float64');assert sr==16000 and x.shape==(48000,) and all(rate==sr and z.shape==x.shape for z,rate in waves);b=waves[0][0];B,G,L=[enc(z) for z,rate in waves];X=enc(x);cross=G*L.conj();cross=gaussian_filter(cross.real,(1.,4.))+1j*gaussian_filter(cross.imag,(1.,4.));coherence=np.clip(abs(cross)**2/(power(G)*power(L)+1e-20),0,1);ps=np.sqrt(power(G)*power(L))*coherence;pn=power(X-(G+L)/2);trust=gaussian_filter((ps/(ps+pn+1e-15))**2,(.5,1.))
 for a in strengths:
  delta=a*trust*(X-B);delta*=np.minimum(1.,.1*abs(B)/(abs(delta)+1e-15));y=istft(B+delta,nperseg=400,noverlap=300)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(a)/name,y,sr,subtype='PCM_16')
for a in strengths:
 (R/'runs'/tag(a)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Squared Wiener speech support and cross-model coherence gate for bounded original-Noisy detail restoration','strength':a,'complex_delta_bound_fraction':.1,'eligible_files':sorted(set(names)-known),'eligibility_rule':'No reliable Noisy-only common-noise match; never reference labels or scores','matched_fallback':'Exact original baseline waveform','Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2));print(tag(a),flush=True)
