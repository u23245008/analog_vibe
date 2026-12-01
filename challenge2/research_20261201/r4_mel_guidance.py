"""Magnitude guidance from a completed Noisy-only public mel model.
The model named CleanMel is not a supplied Clean recording. Only its already
generated Noisy-derived output is read; no reference paths or metrics accessed.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--tag',required=True);a=p.parse_args()
    assert Path(a.base).name==a.base and Path(a.tag).name==a.tag
    parents=[a.base,'cleanmel_L_map'];meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents]
    names=sorted(meta[0]['input_files']);assert len(names)==164
    assert all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in meta)
    recipes=[(p,w) for p in [1,2] for w in [.1,.25,.4]]
    recipes=[(p,w) for p,w in recipes if not (R/'runs'/f'{a.tag}_p{p}_a{int(w*100)}'/'inference_complete.json').exists()]
    for power,alpha in recipes:(R/'runs'/f'{a.tag}_p{power}_a{int(alpha*100)}').mkdir(exist_ok=True)
    for name in names:
        b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float32');e,esr=sf.read(R/'runs'/parents[1]/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
        B=stft(b,nperseg=400,noverlap=300)[2];E=stft(e,nperseg=400,noverlap=300)[2]
        for power,alpha in recipes:
            mag=((1-alpha)*np.abs(B)**power+alpha*np.abs(E)**power)**(1/power)
            y=istft(mag*np.exp(1j*np.angle(B)),nperseg=400,noverlap=300)[1][:len(b)]
            assert y.shape==b.shape and np.isfinite(y).all()
            sf.write(R/'runs'/f'{a.tag}_p{power}_a{int(alpha*100)}'/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
    for power,alpha in recipes:
        tag=f'{a.tag}_p{power}_a{int(alpha*100)}'
        (R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'phase_parent':parents[0],'magnitude_power':power,'mel_model_alpha':alpha,'model_named_CleanMel_is_not_supplied_Clean':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2))
        print(tag,flush=True)

if __name__=='__main__':main()
