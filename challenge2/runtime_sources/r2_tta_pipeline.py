"""Rebuild the selected pipeline using additional Noisy-only inference symmetries."""
import sys
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,subprocess,time
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parent;PY=Path(sys.executable)

def render_phase(parent,tag,extra_name='cleanmel_L_map'):
 src=R/'runs'/parent;extra=R/'runs'/extra_name;meta=json.loads((src/'inference_complete.json').read_text());other=json.loads((extra/'inference_complete.json').read_text());assert meta['complete'] and other['complete'] and meta['provided_clean_used_in_inference'] is False and other['provided_clean_used_in_inference'] is False;names=meta['input_files'];assert len(names)==164 and set(names)==set(other['input_files']);out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:
  x,sr=sf.read(src/name,dtype='float32');e,esr=sf.read(extra/name,dtype='float32');assert sr==esr==16000 and x.shape==e.shape;_,_,X=stft(x,nperseg=400,noverlap=300);_,_,E=stft(e,nperseg=400,noverlap=300);mag=np.sqrt(.75*np.abs(X)**2+.25*np.abs(E)**2);_,z=istft(mag*np.exp(1j*np.angle(X)),nperseg=400,noverlap=300);z=z[:len(x)];assert np.isfinite(z).all() and z.shape==x.shape;sf.write(out/name,np.clip(z,-1,1-1/32768),sr,subtype='PCM_16')
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[parent,extra_name],'weights':[.75,.25],'magnitude_power':2,'phase_parent':parent,'global_fixed_recipe':True},indent=2));print(tag,flush=True)

def main():
 for name in ['r2_mp_reverse','r2_mp_shift50']:
  while not (R/'runs'/name/'inference_complete.json').exists():time.sleep(2)
 recipes=[]
 for tag,w in [('equal',[.25]*4),('conservative',[.375,.375,.125,.125])]:
  t='r2_tta_'+tag;recipes.extend([{'name':t+'_mp','parents':['mp','mp_polarity','r2_mp_reverse','r2_mp_shift50'],'weights':w},{'name':t+'_triple','parents':['tta_zip','tta_moss',t+'_mp'],'weights':[.25,.25,.5],'spectral_power':2},{'name':t+'_mix','parents':[t+'_triple','dpdf8'],'weights':[.9,.1]}])
 recipe=R/'recipes_r2_tta.json';recipe.write_text(json.dumps(recipes,indent=2));subprocess.run([str(PY),str(R/'ensemble_recipe.py'),str(recipe)],check=True);names=['r2_mp_reverse','r2_mp_shift50']
 for tag in ['equal','conservative']:
  t='r2_tta_'+tag;subprocess.run([str(PY),str(R/'contrast_candidates.py'),'--base',t+'_mix','--strengths','.25'],check=True);render_phase('pcs_25_'+t+'_mix',t+'_cm');subprocess.run([str(PY),str(R/'contrast_candidates.py'),'--base',t+'_cm','--strengths','.25'],check=True);names.extend([t+'_mp',t+'_triple',t+'_mix','pcs_25_'+t+'_mix',t+'_cm','pcs_25_'+t+'_cm'])
 subprocess.run(['C:/Users/solar/AppData/Local/Programs/Python/Python313/python.exe',str(R/'score_round.py'),*names],check=True)
if __name__=='__main__':main()
