import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Noisy-only differential noise filtering / observation adding.
Reference: Cornell & Maciejewski, SNOAR, arXiv:2610.20863, equations 2-3.
No supplied Clean, real score labels, filename-based gating or oracle parameters.
"""
from pathlib import Path
import argparse,json
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter1d
R=Path(__file__).resolve().parents[1]/'runs'
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 source=R/a.base;meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False;names=meta['input_files'];assert len(names)==164
 designs=[{'kind':'global','strength':strength,'oa':oa} for strength in [.5,1.] for oa in [0.,.03,.1]]+[{'kind':'frequency','strength':strength,'oa':.03} for strength in [.5,1.]]
 for cfg in designs:
  name=f"dnf_{cfg['kind']}_s{int(cfg['strength']*100)}_oa{int(cfg['oa']*100)}_{a.base}";out=R/name;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();coefs=[]
  for file in names:
   x,sr=sf.read(a.noisy/file,dtype='float64');s,rs=sf.read(source/file,dtype='float64');assert sr==rs==16000 and x.shape==s.shape
   n=x-s
   if cfg['kind']=='global':
    coefficient=float(np.clip(np.dot(n,s)/(np.dot(n,n)+1e-15),-.2,.3));corrected=s-cfg['strength']*coefficient*n;coefs.append({'file':file,'noisy_derived_projection':coefficient})
   else:
    _,_,S=stft(s,fs=sr,nperseg=400,noverlap=300);_,_,N=stft(n,fs=sr,nperseg=400,noverlap=300)
    coefficient=np.real(np.sum(N.conj()*S,axis=1))/(np.sum(np.abs(N)**2,axis=1)+1e-15);coefficient=gaussian_filter1d(np.clip(coefficient,-.2,.3),3.)
    Z=S-cfg['strength']*coefficient[:,None]*N;_,corrected=istft(Z,fs=sr,nperseg=400,noverlap=300);corrected=corrected[:len(x)]
    coefs.append({'file':file,'mean_noisy_derived_projection':float(coefficient.mean())})
   y=(1-cfg['oa'])*corrected+cfg['oa']*x
   assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/file,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
  (out/'projection_coefficients.json').write_text(json.dumps(coefs,indent=2))
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':a.base,'method':'Noisy-derived DNF with observation adding','config':cfg,'coefficient_bounds':[-.2,.3],'reference_used_to_fit_coefficients':False,'reference_based_per_file_selection':False},indent=2));print(name,flush=True)
if __name__=='__main__':main()
