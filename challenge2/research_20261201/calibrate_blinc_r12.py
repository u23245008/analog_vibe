"""Bounded BLINC-inspired calibration of effective complex-estimator masks.
References: Raichle, Gavrilko, Yang (2026), arXiv:2609.21898.
Uses pinned public out-of-domain coefficients and the licensed blind SPP kernel.
Deviations: effective masks, preserved model phase, bounded gain, baseline RMS.
No provided Clean/reference scores or fitting is performed during generation.
"""
import sys
from pathlib import Path
import sys,ast,json,math,hashlib
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf,yaml
from scipy.signal import stft,istft
from scipy.special import expit
from scipy.stats import rankdata

def main():
 src=R/'external/SETTA_BLINC';path=src/'adaptation/blinc/util.py';tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_mmse_blind_feats');node.decorator_list=[];scope={'np':np,'math':math};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope);kernel=scope[node.name]
 try:
  from numba import njit
  kernel=njit(cache=False,fastmath=True)(kernel)
 except ImportError:pass
 base='r11_joint_r11';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());names=sorted(meta['input_files']);assert len(names)==164 and meta['complete'] and not meta['provided_clean_used_in_inference'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';families=['am_pesq','cmgan_pesq'];coefs={k:yaml.safe_load((src/'config/adaptation/regress'/str(k+'.yaml')).read_text()) for k in families};recipes=[(mask,coeff,strength) for mask in ['ratio','wiener'] for coeff in families for strength in [.25,.5,1.]];tag=lambda r:'r12_blinc_'+r[0]+'_'+r[1]+'_s'+str(int(r[2]*100))
 for recipe in recipes:
  out=R/'runs'/tag(recipe);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 diagnostics=[];alpha_psd=math.exp(-.00625/.072);alpha_ph1=math.exp(-.00625/.152);xi=10**1.5
 for i,name in enumerate(names):
  x,sr=sf.read(data/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');assert sr==bsr==16000 and x.shape==b.shape==(48000,);X,B=[stft(z,nperseg=400,noverlap=300)[2] for z in [x,b]];power=(abs(X)**2).astype('float32');snr,activity=kernel(power,alpha_psd,alpha_ph1,xi,1.);assert np.isfinite([snr,activity]).all();rms=lambda z:np.sqrt(np.mean(z*z)+1e-20);params={}
  for family in families:
   params[family]={}
   for key in ['a','s','d']:
    c=coefs[family][key];v=c['slope']*activity+c['icpt'];v=math.exp(v) if c.get('log',False) else v;params[family][key]=float(np.clip(v,c['min'],c['max']))
  for kind in ['ratio','wiener']:
   M=np.clip(abs(B)/(abs(X)+1e-12),1e-5,1.) if kind=='ratio' else np.sqrt(abs(B)**2/(abs(B)**2+abs(X-B)**2+1e-15));q=(rankdata(M.ravel(),method='average')-1)/max(1,M.size-1);q=q.reshape(M.shape)
   for family in families:
    a=params[family]['a'];mid=params[family]['s'];floor=params[family]['d'];target=np.clip((1-floor)*expit(a*(q-mid))+floor,1e-5,1.);lr=np.clip(np.log(target/(M+1e-12)),-3*np.log(10)/20,3*np.log(10)/20)
    for strength in [.25,.5,1.]:
     y=istft(B*np.exp(strength*lr),nperseg=400,noverlap=300)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag((kind,family,strength))/name,y,sr,subtype='PCM_16')
  diagnostics.append({'file':name,'blind_snr_db':float(snr),'blind_speech_presence_fraction':float(activity),'parameters':params})
  if i==0 or (i+1)%32==0:print(json.dumps({'BLINC_inputs_completed':i+1,'total':len(names)}),flush=True)
 for recipe in recipes:
  (R/'runs'/tag(recipe)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'method':'Bounded BLINC-inspired effective-mask calibration; not a full paper replication','effective_mask':recipe[0],'public_out_of_domain_coefficients':recipe[1],'coefficients_sha256':hashlib.sha256((src/'config/adaptation/regress'/str(recipe[1]+'.yaml')).read_bytes()).hexdigest(),'strength':recipe[2],'log_gain_bound_before_strength_db':3,'model_phase_preserved':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'source_revision':json.loads((src/'source.json').read_text())['revision'],'paper':'https://arxiv.org/abs/2609.21898','provided_reference_metric_labels_used_for_fitting':False},indent=2));print(tag(recipe),flush=True)
 (R/'research_r12/blinc_blind_diagnostics.json').write_text(json.dumps({'provided_clean_used':False,'rows':diagnostics},indent=2))
if __name__=='__main__':main()
