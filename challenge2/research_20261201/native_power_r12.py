"""Restore estimated speech power from a Noisy-only learned native-level predictor.
No supplied reference level, score file, gain or delay fitting is used.
This changes output level, and is not itself a noise-reduction claim.
"""
import sys
from pathlib import Path
import sys,json,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
p=argparse.ArgumentParser();p.add_argument('--candidate',default='r11_joint_r11');p.add_argument('--tag',default='r12_native_power');a=p.parse_args();assert all(Path(n).name==n for n in [a.candidate,a.tag]);parents=[a.candidate,'r11_student_native'];ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms) and ms[1]['native_model_level'];names=sorted(ms[0]['input_files']);assert len(names)==164 and set(ms[1]['input_files'])==set(names)
for strength in [.5,1.]:
 out=R/'runs'/(a.tag+'_s'+str(int(strength*100)));out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();diags=[]
 for name in names:
  b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float64');n,nsr=sf.read(R/'runs'/parents[1]/name,dtype='float64');assert sr==nsr==16000 and b.shape==n.shape==(48000,);rms=lambda z:np.sqrt(np.mean(z*z)+1e-20);db=float(np.clip(20*np.log10(rms(n)/rms(b)),-1.,1.));gain=10**(strength*db/20);y=b*gain;y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/name,y,sr,subtype='PCM_16');diags.append({'file':name,'Noisy_only_predicted_level_correction_db_before_strength':db})
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Noisy-only learned native speech-power restoration','power_source':'Native output level of Train-Noisy-only adapted GAP; no provided Clean gain','strength':strength,'gain_bound_db':1.,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'spectral_shape_unchanged':True,'not_a_claim_of_additional_noise_reduction':True},indent=2));(out/'level_diagnostics.json').write_text(json.dumps(diags,indent=2));print(out.name,flush=True)
