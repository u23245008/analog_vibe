"""Transfer only the context-induced change to the fixed baseline.
All levels and bounds come from Noisy-derived outputs; no metrics imported.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import json,argparse
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
    p=argparse.ArgumentParser();p.add_argument('--context-parent',default='r3_mp_neighbor');p.add_argument('--tag',default='r3_context_delta');p.add_argument('--base',default='r2_safe_balanced50');p.add_argument('--original-expert',default='mp');args=p.parse_args()
    assert all(Path(n).name==n for n in [args.context_parent,args.tag,args.base,args.original_expert])
    parents=[args.base,args.original_expert,args.context_parent]
    meta=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents]
    names=sorted(meta[0]['input_files']);assert len(names)==164
    assert all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in meta)
    recipes=[(mode,a) for mode in ['wave','envelope'] for a in [.25,.5,1.]]
    for mode,a in recipes:
        out=R/'runs'/f'{args.tag}_{mode}{int(a*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
    for n in names:
        waves=[sf.read(R/'runs'/p/n,dtype='float32') for p in parents]
        b,sr=waves[0];o,osr=waves[1];c,csr=waves[2]
        assert sr==osr==csr==16000 and b.shape==o.shape==c.shape
        delta=c-o
        rms=lambda x: float(np.sqrt(np.mean(x.astype(np.float64)**2)+1e-20))
        delta*=min(1.,.15*rms(b)/max(rms(delta),1e-12))
        B=stft(b,nperseg=400,noverlap=300)[2]
        O=stft(o,nperseg=400,noverlap=300)[2];C=stft(c,nperseg=400,noverlap=300)[2]
        lr=gaussian_filter(np.log(np.abs(C)+1e-8)-np.log(np.abs(O)+1e-8),sigma=(.5,.5))
        lr=np.clip(lr,-np.log(10)/20,np.log(10)/20)
        for mode,a in recipes:
            if mode=='wave':y=b+a*delta
            else:y=istft(B*np.exp(a*lr),nperseg=400,noverlap=300)[1][:len(b)]
            y*=rms(b)/rms(y)
            y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12))
            assert y.shape==b.shape and np.isfinite(y).all()
            sf.write(R/'runs'/f'{args.tag}_{mode}{int(a*100)}'/n,y,sr,subtype='PCM_16')
    for mode,a in recipes:
        tag=f'{args.tag}_{mode}{int(a*100)}'
        (R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'mode':mode,'alpha':a,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'level_reference':'Noisy-derived baseline RMS, never supplied Clean','wave_delta_rms_limit':.15,'envelope_delta_db_bound':1.},indent=2))
        print(tag,flush=True)

if __name__=='__main__':main()
