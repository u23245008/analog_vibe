"""Fixed bounded combination of complementary Noisy-only inference changes."""
import sys
from pathlib import Path
import json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 base='r59_conservative_75';parents=[base,'r64_neural_delta_wave25','r61_context_delta_envelope25','r62_model_rate_delta_envelope50','r65_bandnet_delta_wave25','r11_student_native'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);recipes=[(mode,q,cap) for mode in ['wave','envelope'] for q in [0.,.5] for cap in [.5,1.]]
 def tag(mode,q,cap):return f'r72_joint_{mode}_q{int(q*100)}_level{int(cap*100)}'
 for mode,q,cap in recipes:
  out=R/'runs'/tag(mode,q,cap);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);b,p,c,r,qwave,native=[x for x,sr in waves];rms=lambda v:np.sqrt(np.mean(v*v)+1e-20);spectra=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,p,c,r,qwave]];B=spectra[0];lrs=[gaussian_filter(np.log(abs(z)+1e-8)-np.log(abs(B)+1e-8),(.5,.5)) for z in spectra[1:]];ratio=float(rms(native)/rms(b))
  for mode,q,cap in recipes:
   if mode=='wave':
    d=(p-b)+.5*(c-b)+.5*(r-b)+q*(qwave-b);d*=min(1.,.05*rms(b)/rms(d));y=b+d
   else:
    lr=lrs[0]+.5*lrs[1]+.5*lrs[2]+q*lrs[3];bound=.75*np.log(10)/20;y=istft(B*np.exp(np.clip(lr,-bound,bound)),nperseg=400,noverlap=300)[1][:48000]
   y*=rms(b)/rms(y);gain=min(max(ratio,1.),10**(cap/20));y*=gain;y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(R/'runs'/tag(mode,q,cap)/n,y,16000,subtype='PCM_16')
 for mode,q,cap in recipes:
  name=tag(mode,q,cap);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Fixed global weak neural-fusion/context/model-rate corrections plus optional bounded quality correction; native Noisy-model level restoration','mode':mode,'neural_fusion_delta_weight':1.,'context_delta_weight':.5,'model_rate_delta_weight':.5,'quality_delta_weight':q,'maximum_extra_wave_change_rms_fraction_before_level_restore':.05,'maximum_envelope_change_db':.75,'maximum_native_level_increase_db':cap,'true_reference_level_or_scores_used_for_gain':False,'reference_gain_or_time_fitted':False,'per_file_reference_metric_selection':False,'fixed_global_recipe':True,'hard_output_band_cut':False},indent=2));print(name,flush=True)
 root=R/'research_r72';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
