"""Decouple magnitude and phase mixture weights, globally fixed per candidate.
Only previously completed, eligible Noisy-derived model outputs are accessed.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--expert',required=True);p.add_argument('--tag',required=True);p.add_argument('--magnitudes',type=float,nargs='+',default=[.15,.25,.35]);p.add_argument('--phases',type=float,nargs='+',default=[.5,.75,1.]);p.add_argument('--preserve-rms',action='store_true');a=p.parse_args()
    assert all(Path(n).name==n for n in [a.base,a.expert,a.tag])
    parents=[a.base,a.expert];meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents]
    names=sorted(meta[0]['input_files']);assert len(names)==164
    assert all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
    assert all(0<=v<=1 for v in a.magnitudes+a.phases)
    recipes=[(alpha,beta) for alpha in a.magnitudes for beta in a.phases]
    recipes=[(alpha,beta) for alpha,beta in recipes if not (R/'runs'/f'{a.tag}_a{int(alpha*100)}_p{int(beta*100)}'/'inference_complete.json').exists()]
    for alpha,beta in recipes:(R/'runs'/f'{a.tag}_a{int(alpha*100)}_p{int(beta*100)}').mkdir(exist_ok=True)
    for name in names:
        b,sr=sf.read(R/'runs'/a.base/name,dtype='float32');e,esr=sf.read(R/'runs'/a.expert/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
        B=stft(b,nperseg=400,noverlap=300)[2];E=stft(e,nperseg=400,noverlap=300)[2]
        for alpha,beta in recipes:
            magnitude=np.sqrt((1-alpha)*np.abs(B)**2+alpha*np.abs(E)**2)
            phase=np.angle((1-beta)*B+beta*E)
            y=istft(magnitude*np.exp(1j*phase),nperseg=400,noverlap=300)[1][:len(b)]
            if a.preserve_rms:
                y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12))
            assert y.shape==b.shape and np.isfinite(y).all()
            sf.write(R/'runs'/f'{a.tag}_a{int(alpha*100)}_p{int(beta*100)}'/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
    for alpha,beta in recipes:
        tag=f'{a.tag}_a{int(alpha*100)}_p{int(beta*100)}'
        (R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'magnitude_expert_alpha':alpha,'complex_phase_expert_beta':beta,'magnitude_power':2,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':a.preserve_rms},indent=2));print(tag,flush=True)

if __name__=='__main__':main()
