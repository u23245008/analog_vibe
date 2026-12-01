"""Cross-fitted, regularized multi-reference cancellation of shared noise.
Other Noisy recordings provide references via their eligible neural residuals.
Never accesses Clean, labels, scores, or task answer code. Candidate discovery
cache is an earlier Noisy-only residual correlation, with current realignment.
"""
import sys
from pathlib import Path
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.fft import rfft,irfft,next_fast_len
from scipy.ndimage import gaussian_filter1d

def align(x,lag):
    z=np.zeros_like(x);v=np.zeros_like(x)
    if lag>=0:z[lag:]=x[:len(x)-lag];v[lag:]=1
    else:z[:len(x)+lag]=x[-lag:];v[:len(x)+lag]=1
    return z,v

def main():
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
    base='pcs_10_r4_loco_decoupled_a25_p50';teacher='r4_loco_tta'
    meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [base,teacher]];names=sorted(meta[0]['input_files'])
    assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in meta)
    cache=np.load(R/'noisy_only_cache/r2_noise_recurrence_matrix.npz');assert list(cache['names'])==names;C=cache['scores'];L=cache['lags']
    raw=[];pred=[];bases=[]
    for name in names:
        x,sr=sf.read(a.noisy/name,dtype='float32');e,esr=sf.read(R/'runs'/teacher/name,dtype='float32');b,bsr=sf.read(R/'runs'/base/name,dtype='float32')
        assert sr==esr==bsr==16000 and x.shape==e.shape==b.shape;raw.append(x);pred.append(e);bases.append(b)
    residual=np.stack(raw)-np.stack(pred);nfft=next_fast_len(2*residual.shape[1]);F=rfft(residual,n=nfft,axis=1);psd=np.mean(np.abs(F)**2,axis=0);white=(psd+psd.max()*1e-5)**(-.5)
    recipes=[(ridge,strength) for ridge in [.1,.5] for strength in [.25,.5,.75]]
    for ridge,strength in recipes:
        out=R/'runs'/f'r4_multiref_r{int(ridge*100)}_s{int(strength*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
    diagnostics=[]
    for i,name in enumerate(names):
        js=[j for j in range(len(names)) if j!=i and abs(C[i,j])>=.35 and names[j].split('_utt')[0]!=name.split('_utt')[0]]
        js=sorted(js,key=lambda j:abs(C[i,j]),reverse=True)[:4];refs=[];details=[];coverage=[]
        for j in js:
            search=int(L[i,j])*4+np.arange(-16,17);cc=irfft(F[i]*F[j].conj()*white,n=nfft)[search%nfft];lag=int(search[np.argmax(np.abs(cc))]);ref,valid=align(residual[j],lag)
            corr=float(np.dot(residual[i]*valid,ref)/(np.sqrt(np.dot(residual[i]*valid,residual[i]*valid)*np.dot(ref,ref))+1e-15))
            if abs(corr)<.2:continue
            refs.append(ref);coverage.append(valid);details.append({'neighbor':names[j],'lag':lag,'residual_correlation':corr})
        b=bases[i];outputs={}
        if len(refs)<2:
            for recipe in recipes:outputs[recipe]=b
        else:
            S=stft(b,nperseg=1024,noverlap=768)[2];Z=np.stack([stft(v,nperseg=1024,noverlap=768)[2] for v in refs],axis=1) # F,K,T
            f,k,t=Z.shape;half=t//2
            covgate=np.interp(np.arange(t)*256,np.arange(len(b)),np.mean(coverage,axis=0));covgate=np.clip((covgate-.5)/.4,0,1)
            for ridge in [.1,.5]:
                delta=np.zeros_like(S)
                for train,test in [(slice(0,half),slice(half,t)),(slice(half,t),slice(0,half))]:
                    train_z=Z[:,:,train];target=S[:,train]
                    covariance=np.einsum('fkt,fjt->fkj',train_z,train_z.conj())/target.shape[-1]
                    cross=np.einsum('fkt,ft->fk',train_z,target.conj())/target.shape[-1]
                    covariance=gaussian_filter1d(covariance,1.2,axis=0);cross=gaussian_filter1d(cross,1.2,axis=0)
                    diagonal=np.trace(covariance,axis1=1,axis2=2).real/k
                    covariance+=np.eye(k)[None]*(ridge*diagonal[:,None,None]+1e-10)
                    h=np.linalg.solve(covariance,cross[...,None])[...,0]
                    predicted=np.einsum('fk,fkt->ft',h.conj(),Z[:,:,test])
                    explained=np.real(np.einsum('fk,fk->f',cross.conj(),h))
                    target_power=np.mean(np.abs(target)**2,axis=1)
                    coh=np.clip(explained/(target_power+1e-12),0,1)
                    gate=np.clip((coh-.015)/.15,0,1)
                    delta[:,test]=predicted*gate[:,None]*covgate[None,test]
                delta*=np.minimum(1.,.8*np.abs(S)/(np.abs(delta)+1e-12))
                for strength in [.25,.5,.75]:
                    y=istft(S-strength*delta,nperseg=1024,noverlap=768)[1][:len(b)]
                    y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12));outputs[(ridge,strength)]=y
        for (ridge,strength),y in outputs.items():
            assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/f'r4_multiref_r{int(ridge*100)}_s{int(strength*100)}'/name,y,16000,subtype='PCM_16')
        diagnostics.append({'file':name,'applied':len(refs)>=2,'references':details})
    for ridge,strength in recipes:
        out=R/'runs'/f'r4_multiref_r{int(ridge*100)}_s{int(strength*100)}'
        (out/'Noisy_only_reference_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
        (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,teacher],'method':'Regularized multi-reference linear prediction, two non-overlapping temporal training/test halves','ridge':ridge,'strength':strength,'same_speaker_references_excluded':True,'provided_clean_alignment_used':False,'reference_gain_or_time_fitted':False,'all_reference_and_alignment_estimation_Noise_only':True,'eligible_files':sum(d['applied'] for d in diagnostics)},indent=2));print(out.name,flush=True)

if __name__=='__main__':main()
