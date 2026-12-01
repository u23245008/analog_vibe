"""Timing-aligned, bounded generative-envelope transfer, Noisy-derived only.
No new speech is synthesized: uses already completed public-model restorations.
The current waveform phase is preserved; no Clean timing, level or metric input.
"""
import sys
from pathlib import Path
import sys,json,shutil,time
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
 base='r11_joint_r11';cache=R/'noisy_only_cache/r6_gap_full_half/generative';m=json.loads((R/'runs'/base/'inference_complete.json').read_text());gm=json.loads((cache/'complete.json').read_text());assert m['complete'] and gm['complete'] and not m['provided_clean_used_in_inference'] and not gm['provided_clean_used_in_inference'];names=sorted(m['input_files']);assert len(names)==164 and set(gm['input_files'])==set(names);known=set(json.loads((R/'runs/r9consensus_trainbank_input/inference_complete.json').read_text())['eligible_files']);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';recipes=[(mode,a) for mode in ['both','restore'] for a in [.25,.5,1.]];tag=lambda r:'r12_genalign_'+r[0]+'_a'+str(int(r[1]*100))
 for recipe in recipes:
  out=R/'runs'/tag(recipe);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 freq=np.arange(201)*40.;edges=np.geomspace(70,7900,26);fb=np.stack([np.maximum(0,np.minimum((freq-edges[k])/(edges[k+1]-edges[k]),(edges[k+2]-freq)/(edges[k+2]-edges[k+1]))) for k in range(24)]);fb/=fb.sum(1,keepdims=True)+1e-12;diagnostics=[];started=time.time()
 def feat(Z):
  q=np.log(fb@(abs(Z)**2)+1e-10);q=(q-q.mean(1,keepdims=True))/(q.std(1,keepdims=True)+.5);return q/np.sqrt(np.sum(q*q,axis=0,keepdims=True)+1e-12)
 for count,name in enumerate(names):
  if name in known:
   for recipe in recipes:shutil.copyfile(R/'runs'/base/name,R/'runs'/tag(recipe)/name)
   continue
  b,sr=sf.read(R/'runs'/base/name,dtype='float64');g,gsr=sf.read(cache/name,dtype='float64');x,xsr=sf.read(data/name,dtype='float64');assert sr==gsr==xsr==16000 and b.shape==g.shape==x.shape==(48000,);rms=lambda z:np.sqrt(np.mean(z*z)+1e-20);g*=rms(b)/rms(g);B,G,X=[stft(z,nperseg=400,noverlap=240)[2] for z in [b,g,x]];F,H=feat(B),feat(G);cost=1-F.T@H;T=B.shape[1];D=np.full((T,T),np.inf);prev=np.zeros((T,T),dtype=np.int8)
  for i in range(T):
   for j in range(max(0,i-4),min(T,i+5)):
    if i==0 and j==0:D[i,j]=cost[i,j];continue
    choices=[D[i-1,j-1] if i and j else np.inf,D[i-1,j]+.15 if i else np.inf,D[i,j-1]+.15 if j else np.inf];p=int(np.argmin(choices));D[i,j]=cost[i,j]+choices[p];prev[i,j]=p
  i=j=T-1;path=[]
  while True:
   path.append((i,j))
   if i==j==0:break
   p=prev[i,j]
   if p==0:i-=1;j-=1
   elif p==1:i-=1
   else:j-=1
  aligned=[[] for _ in range(T)]
  for i,j in path:aligned[i].append(j)
  mapping=np.array([np.mean(v) for v in aligned]);assert np.isfinite(mapping).all() and abs(mapping-np.arange(T)).max()<=4;mag=np.stack([np.interp(mapping,np.arange(T),row) for row in abs(G)]);HG=np.stack([np.interp(mapping,np.arange(T),row) for row in H]);agreement=np.clip((np.sum(F*HG,axis=0)-.2)/.6,0,1);ps=gaussian_filter(abs(B)**2,(1.,3.));pn=gaussian_filter(abs(X-B)**2,(1.,3.));confidence=agreement[None]*(ps/(ps+pn+1e-15));lr=gaussian_filter(np.log(mag+1e-9)-np.log(abs(B)+1e-9),(1.,1.));lr=np.clip(lr,-2*np.log(10)/20,2*np.log(10)/20)
  for recipe in recipes:
   mode,a=recipe;change=lr if mode=='both' else np.maximum(lr,0);Y=B*np.exp(a*confidence*change);y=istft(Y,nperseg=400,noverlap=240)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(recipe)/name,y,sr,subtype='PCM_16')
  diagnostics.append({'file':name,'mean_abs_envelope_warp_frames':float(abs(mapping-np.arange(T)).mean()),'mean_agreement':float(agreement.mean())})
  if len(diagnostics)%24==0:print(json.dumps({'generative_envelopes_aligned':len(diagnostics),'seconds':time.time()-started}),flush=True)
 for recipe in recipes:(R/'runs'/tag(recipe)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,'r6_gap_full_half'],'generative_cache':str(cache.relative_to(R)),'method':'Bounded generative spectral-envelope correction after Noisy-derived feature timing alignment','mode':recipe[0],'strength':recipe[1],'max_envelope_warp_ms':40,'magnitude_delta_limit_db':2,'model_phase_preserved':True,'eligible_files':sorted(set(names)-known),'matched_fallback':'Exact current baseline waveform','Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'timing_reference':'Noisy-derived baseline features, never Clean','new_speech_synthesized':False,'fixed_global_recipe':True},indent=2))
 (R/'research_r12/generative_alignment_diagnostics.json').write_text(json.dumps({'provided_clean_used':False,'rows':diagnostics,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
