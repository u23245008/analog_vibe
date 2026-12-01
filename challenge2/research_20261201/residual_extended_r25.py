"""Conservative cancellation of background still coherent with independent refs.
All features use Noisy, Noisy-derived references and completed neural estimates.
"""
import sys
from common_blue_r17 import R,estimate,enc,dec
from pathlib import Path
import json,time,shutil,argparse
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import gaussian_filter1d

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',default='r18_expand_public115_fusion_a50_p50');p.add_argument('--tag',default='r25_residual');p.add_argument('--strengths',nargs='+',type=float,default=[2.,3.]);a=p.parse_args();assert all(Path(n).name==n for n in [a.base,a.tag]);assert all(0<v<=3 for v in a.strengths);root=R/'research_r25';root.mkdir(exist_ok=True);base=a.base;meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);bank=R/'noisy_only_cache/train_noise_bank_r9';probe=json.loads((R/'research_r18/expanded_probe.json').read_text());assert probe['complete'] and not probe['provided_clean_used'];rows={v['file']:v for v in probe['rows']};sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');stored={};diagnostics=[];recipes=[(blocks,strength) for blocks in [4] for strength in a.strengths];N=48000;start=time.time()
 for blocks,strength in recipes:
  out=R/'runs'/f'{a.tag}_b{blocks}_s{round(strength*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for i,name in enumerate(names):
  x,sr=sf.read(data/'validation/noisy'/name,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');assert sr==gsr==bsr==16000 and x.shape==g.shape==b.shape==(N,);refs=[];speakers=set()
  for match in rows[name]['matches']:
   ref=match['reference'];speaker=ref.split('_')[0]
   if abs(match['correlation'])<.35 or speaker in speakers:continue
   if ref not in stored:
    raw,rsr=sf.read(data/'train/noisy'/ref,dtype='float64');residual,nsr=sf.read(bank/'residuals'/ref,dtype='float64');assert rsr==nsr==sr;stored[ref]=(sosfiltfilt(sos,raw),sosfiltfilt(sos,raw-residual))
   refs.append((*stored[ref],match['lag_samples'],abs(match['correlation'])));speakers.add(speaker)
   if len(refs)>=32:break
  info=estimate(sosfiltfilt(sos,x),sosfiltfilt(sos,g),refs) if refs and abs(rows[name]['matches'][0]['correlation'])>=.6 else None
  if info is None:
   for blocks,strength in recipes:shutil.copyfile(R/'runs'/base/name,R/'runs'/f'{a.tag}_b{blocks}_s{round(strength*100)}'/name)
   continue
  B=enc(b);noise=info['noise'];C=info['confidence'];cross=B*noise.conj();row={'file':name,'settings':[]}
  for blocks in [4]:
   transfer=[]
   for ids in np.array_split(np.arange(B.shape[1]),blocks):
    w=C[:,ids]**2;den=np.sum(w*abs(noise[:,ids])**2,axis=1)+1e-14;transfer.append(np.sum(w*cross[:,ids],axis=1)/den)
   H=np.stack(transfer);median=np.median(H.real,axis=0)+1j*np.median(H.imag,axis=0);mad=np.median(abs(H-median),axis=0);agreement=abs(H.mean(axis=0))/(np.mean(abs(H),axis=0)+1e-15);shrink=np.clip(1-(1.25*mad/(abs(median)+1e-15))**2,0,1)*np.clip((agreement-.6)/.4,0,1)**2*np.clip(median.real/(abs(median)+1e-15),0,1)**2;h=np.minimum(abs(median),.5)*np.exp(1j*np.clip(np.angle(median),-np.pi/6,np.pi/6))*shrink;h=gaussian_filter1d(h.real,.7)+1j*gaussian_filter1d(h.imag,.7);delta=h[:,None]*noise*C;delta*=np.minimum(1.,.12*abs(B)/(abs(delta)+1e-15));row['settings'].append({'blocks':blocks,'mean_transfer_magnitude':float(abs(h).mean()),'mean_phase_agreement':float(agreement.mean())})
   for strength in a.strengths:
    y=dec(B-strength*delta);y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/f'{a.tag}_b{blocks}_s{round(strength*100)}'/name,y,16000,subtype='PCM_16')
  diagnostics.append(row)
  if len(diagnostics)%16==0:print(json.dumps({'residual_cancellation_queries':len(diagnostics),'seconds':time.time()-start}),flush=True)
 for blocks,strength in recipes:
  tag=f'{a.tag}_b{blocks}_s{round(strength*100)}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,'r9_gap_exact'],'method':'Independent-reference residual coherence cancellation with temporal cross-block phase/scale stability','blocks':blocks,'strength':strength,'maximum_spectral_correction_fraction':.12*strength,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'hard_band_cut':False},indent=2))
 (root/'diagnostics.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'rows':diagnostics,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
