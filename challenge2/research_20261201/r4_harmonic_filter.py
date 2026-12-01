"""Conservative pitch-supported filtering from eligible Noisy-derived outputs.
Pitch foundation: Rabiner (1977), DOI 10.1109/TASSP.1977.1162905.
This independent prototype uses normalized short-time autocorrelation;
no supplied Clean, metric data, or answer implementation is accessed.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt,find_peaks
from scipy.ndimage import median_filter,gaussian_filter1d

def estimate_pitch(x,hop=128):
    y=sosfiltfilt(butter(3,[70,1200],btype='bandpass',fs=16000,output='sos'),x)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(320,320),mode='reflect'),640)[::hop]
    frames=(frames-frames.mean(1,keepdims=True))*np.hanning(640)
    ac=np.fft.irfft(np.abs(np.fft.rfft(frames,n=2048,axis=1))**2,n=2048,axis=1)
    cumulative=np.concatenate([np.zeros((len(frames),1)),np.cumsum(frames**2,axis=1)],axis=1)
    lags=np.arange(35,230)
    denom=np.sqrt(np.maximum(cumulative[:,640-lags]*(cumulative[:,-1,None]-cumulative[:,lags]),1e-20))
    corr=ac[:,lags]/denom
    f0=np.full(len(frames),120.);confidence=np.zeros(len(frames))
    for i,values in enumerate(corr):
        peaks=find_peaks(values)[0]
        if not len(peaks):continue
        best=float(values[peaks].max())
        if best<=.55:continue
        eligible=peaks[values[peaks]>=.9*best];k=int(eligible[0]);lag=float(lags[k])
        if 0<k<len(lags)-1:
            d=values[k-1]-2*values[k]+values[k+1]
            if abs(d)>1e-10:lag+=float(np.clip(.5*(values[k-1]-values[k+1])/d,-.5,.5))
        f0[i]=16000/lag;confidence[i]=np.clip((best-.55)/.35,0.,1.)
    energy=np.sqrt(np.mean(frames**2,axis=1)+1e-20)
    confidence*=np.clip(energy/(max(float(energy.max()),1e-10)*.03),0.,1.)
    f0=np.exp(median_filter(np.log(f0),size=3));confidence=gaussian_filter1d(confidence,1.)
    confidence[:4]=0;confidence[-4:]=0
    return f0,confidence

def main():
    parents=['pcs_10_r4_loco_decoupled_a25_p50','r4_loco_tta'];meta=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(meta[0]['input_files'])
    assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
    recipes=[(mode,strength) for mode in ['all','excess'] for strength in [.1,.25,.4]]
    recipes=[(m,s) for m,s in recipes if not (R/'runs'/f'r4_harmonic_{m}{int(s*100)}'/'inference_complete.json').exists()]
    for mode,s in recipes:(R/'runs'/f'r4_harmonic_{mode}{int(s*100)}').mkdir(exist_ok=True)
    diagnostics=[]
    for name in names:
        b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float32');e,esr=sf.read(R/'runs'/parents[1]/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
        f0,confidence=estimate_pitch(e)
        freqs,_,B=stft(b,fs=sr,nperseg=1024,noverlap=896);E=stft(e,fs=sr,nperseg=1024,noverlap=896)[2]
        assert len(f0)==B.shape[1]
        frequency=freqs[:,None];pitch=f0[None];width=np.maximum(20.,.12*pitch)
        distance=np.abs(frequency/pitch-np.rint(frequency/pitch))*pitch
        halfpitch=pitch/2;half_distance=np.abs(frequency/halfpitch-np.rint(frequency/halfpitch))*halfpitch
        keep=np.maximum(np.exp(-.5*(distance/width)**2),.6*np.exp(-.5*(half_distance/width)**2))
        between=(1.-keep)*confidence[None]*np.exp(-(frequency/4500.)**4)
        excess=np.clip((np.abs(B)-np.abs(E))/(np.abs(B)+1e-8),0.,1.)
        for mode,s in recipes:
            gain=1.-s*between*(excess if mode=='excess' else 1.)
            y=istft(B*gain,fs=sr,nperseg=1024,noverlap=896)[1][:len(b)]
            y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12))
            assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/f'r4_harmonic_{mode}{int(s*100)}'/name,y,sr,subtype='PCM_16')
        diagnostics.append({'file':name,'voiced_fraction':float(np.mean(confidence>.5)),'median_pitch_hz':float(np.median(f0))})
    for mode,s in recipes:
        out=R/'runs'/f'r4_harmonic_{mode}{int(s*100)}'
        (out/'Noisy_only_pitch_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
        (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'mode':mode,'strength':s,'Noisy_derived_rms_preserved':True,'n_fft':1024,'hop':128,'pitch_source':'Noisy-derived TF-Locoformer TTA waveform','pitch_method':'normalized short-time autocorrelation with conservative half-pitch protection','fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(out.name,flush=True)

if __name__=='__main__':main()
