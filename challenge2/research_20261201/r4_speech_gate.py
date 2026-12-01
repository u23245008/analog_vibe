"""Noisy-supported magnitude restoration, preserving the strong baseline floor.
The enhanced/input power ratio controls only the extra expert contribution.
No supplied references, evaluation scores, or per-file label choices are read.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
    parents=['r3_context3000_delta_wave25','r4_loco_dns'];meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents]
    names=sorted(meta[0]['input_files']);assert len(names)==164
    assert all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in meta)
    recipes=[('loose',.02,.2),('medium',.05,.35),('strict',.1,.5)]
    recipes=[r for r in recipes if not (R/'runs'/('r4_speechgate_'+r[0])/'inference_complete.json').exists()]
    for tag,_,_ in recipes:(R/'runs'/('r4_speechgate_'+tag)).mkdir(exist_ok=True)
    for name in names:
        b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float32');e,esr=sf.read(R/'runs'/parents[1]/name,dtype='float32');n,nsr=sf.read(a.noisy/name,dtype='float32')
        assert sr==esr==nsr==16000 and b.shape==e.shape==n.shape
        B,E,N=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,e,n]]
        bm=np.abs(B);em=np.abs(E)
        ratio=gaussian_filter(em**2,(1.5,2.))/(gaussian_filter(np.abs(N)**2,(1.5,2.))+1e-10)
        for tag,lo,hi in recipes:
            gate=np.clip((ratio-lo)/(hi-lo),0.,1.)
            alpha=np.where(em>bm,.25*gate,.25)
            beta=.5*gate
            mag=np.sqrt((1-alpha)*bm**2+alpha*em**2)
            phase=np.angle((1-beta)*B+beta*E)
            y=istft(mag*np.exp(1j*phase),nperseg=400,noverlap=300)[1][:len(b)]
            y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20))
            y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12))
            assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/('r4_speechgate_'+tag)/name,y,sr,subtype='PCM_16')
    for tag,lo,hi in recipes:
        (R/'runs'/('r4_speechgate_'+tag)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'Noisy_used_for_gate':True,'gate_power_ratio_bounds':[lo,hi],'max_magnitude_alpha':.25,'max_phase_beta':.5,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print('r4_speechgate_'+tag,flush=True)

if __name__=='__main__':main()
