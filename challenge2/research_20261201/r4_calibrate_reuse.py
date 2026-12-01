"""Noisy-only output calibration: no supplied Clean or metric reads.
Level comes from the user-preferred eligible Noisy-derived baseline.
Optional alignment/polarity comes exclusively from the actual Noisy input.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
from scipy.fft import rfft,irfft,next_fast_len

def shifted(x,lag):
    y=np.zeros_like(x)
    if lag>=0:y[lag:]=x[:len(x)-lag]
    else:y[:len(x)+lag]=x[-lag:]
    return y

def main():
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
    parents=['r4_reuse','pcs_10_r4_loco_decoupled_a25_p50'];meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(meta[0]['input_files'])
    assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in meta)
    tags=['r4_reuse_level','r4_reuse_aligned_level'];records={n:[] for n in tags}
    for tag in tags:
        out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
    sos=butter(3,[250,4000],btype='bandpass',fs=16000,output='sos')
    for name in names:
        y,sr=sf.read(R/'runs'/parents[0]/name,dtype='float32');b,bsr=sf.read(R/'runs'/parents[1]/name,dtype='float32');n,nsr=sf.read(a.noisy/name,dtype='float32');assert sr==bsr==nsr==16000 and y.shape==b.shape==n.shape
        yn=sosfiltfilt(sos,y);nn=sosfiltfilt(sos,n);size=next_fast_len(2*len(y));lags=np.arange(-160,161)
        corr=irfft(rfft(nn,size)*rfft(yn,size).conj(),n=size)[lags%size]/(np.sqrt(np.dot(nn,nn)*np.dot(yn,yn))+1e-20)
        best=int(np.argmax(np.abs(corr)));lag=int(lags[best]);sign=1.
        if abs(corr[best])<.2 or abs(corr[best])<abs(corr[160])+.005:lag=0;best=160
        if corr[best]<0 and abs(corr[best])>.3:sign=-1.
        for tag,value,delay,pol in [(tags[0],y.copy(),0,1.),(tags[1],shifted(y,lag)*sign,lag,sign)]:
            gain=float(np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(value.astype(np.float64)**2)+1e-20)));gain=float(np.clip(gain,.5,2.));value*=gain;peak_gain=min(1.,.999/max(float(np.max(np.abs(value))),1e-12));value*=peak_gain
            assert value.shape==b.shape and np.isfinite(value).all();sf.write(R/'runs'/tag/name,value,sr,subtype='PCM_16');records[tag].append({'file':name,'Noisy_alignment_samples':delay,'Noisy_polarity':pol,'Noisy_derived_level_gain':gain,'peak_limit_gain':peak_gain})
    for tag in tags:
        out=R/'runs'/tag;(out/'Noisy_only_calibration.json').write_text(json.dumps(records[tag],indent=2));(out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'provided_clean_gain_or_delay_fitted':False,'reference_gain_or_time_fitted':False,'level_reference':'User-preferred Noisy-derived output, RMS ratio clipped to [.5,2]','alignment_reference':'Original Noisy, bandpass 250-4000Hz, max10ms shift and .005 correlation improvement guard' if tag.endswith('aligned_level') else None},indent=2));print(tag,flush=True)

if __name__=='__main__':main()
