"""Bounded Noisy-phase correction with neural speech-power confidence.
Keeps the learned magnitude and limits per-bin phase changes to ten degrees.
No reference waveform, label or metric is imported during rendering.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
base='r11_joint_r11';m=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'];names=sorted(m['input_files']);assert len(names)==164;data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';strengths=[.25,.5,1.]
for a in strengths:
 out=R/'runs'/('r12_noisyphase_a'+str(int(a*100)));out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
for name in names:
 x,sr=sf.read(data/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');assert sr==bsr==16000 and x.shape==b.shape==(48000,);X,B=[stft(z,nperseg=400,noverlap=300)[2] for z in [x,b]];ps=gaussian_filter(abs(B)**2,(1.,3.));pn=gaussian_filter(abs(X-B)**2,(1.,3.));confidence=(ps/(ps+pn+1e-15))**2;delta=np.clip(np.angle(X*B.conj()),-np.pi/18,np.pi/18)
 for a in strengths:
  Z=abs(B)*np.exp(1j*(np.angle(B)+a*confidence*delta));y=istft(Z,nperseg=400,noverlap=300)[1][:len(b)];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(R/'runs'/('r12_noisyphase_a'+str(int(a*100)))/name,y,sr,subtype='PCM_16')
for a in strengths:(R/'runs'/('r12_noisyphase_a'+str(int(a*100)))/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'method':'Bounded original-Noisy phase correction weighted by squared neural speech/noise power confidence','strength':a,'phase_delta_limit_degrees':10,'learned_magnitude_preserved_before_consistency_projection':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2))
