"""Reference-free fusion across different STFT time/frequency resolutions."""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default='r3_context3000_delta_wave25');p.add_argument('--expert',default='r4_loco_dns');p.add_argument('--tag',default='r4_multires');a=p.parse_args()
    assert all(Path(n).name==n for n in [a.base,a.expert,a.tag])
    parents=[a.base,a.expert];meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(meta[0]['input_files'])
    assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
    recipes=[(n,beta) for n in [256,512,768,1024] for beta in [.5,.75]]
    recipes=[(n,beta) for n,beta in recipes if not (R/'runs'/f'{a.tag}_n{n}_p{int(beta*100)}'/'inference_complete.json').exists()]
    for n,beta in recipes:(R/'runs'/f'{a.tag}_n{n}_p{int(beta*100)}').mkdir(exist_ok=True)
    for name in names:
        b,sr=sf.read(R/'runs'/a.base/name,dtype='float32');e,esr=sf.read(R/'runs'/a.expert/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
        for n,beta in recipes:
            noverlap=n-n//4;B=stft(b,nperseg=n,noverlap=noverlap)[2];E=stft(e,nperseg=n,noverlap=noverlap)[2]
            mag=np.sqrt(.75*np.abs(B)**2+.25*np.abs(E)**2);phase=np.angle((1-beta)*B+beta*E)
            y=istft(mag*np.exp(1j*phase),nperseg=n,noverlap=noverlap)[1][:len(b)]
            assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/f'{a.tag}_n{n}_p{int(beta*100)}'/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
    for n,beta in recipes:
        tag=f'{a.tag}_n{n}_p{int(beta*100)}'
        (R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'n_fft':n,'hop':n//4,'magnitude_expert_alpha':.25,'complex_phase_expert_beta':beta,'magnitude_power':2,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(tag,flush=True)

if __name__=='__main__':main()
