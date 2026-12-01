"""Secondary public deep-filter pass on the preferred Noisy-only restoration.
No supplied reference files, score files, or course implementations are read.
"""
import sys
from pathlib import Path
import sys,json,time,hashlib
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from dpdfnet.api import _enhance_with_runtime
from dpdfnet.onnx_backend import build_runtime_model
from scipy.signal import stft,istft
def main():
 base='r92_diverse_phase_n768';m=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'];names=sorted(m['input_files']);assert len(names)==164;root=R/'external/checkpoints/DPDFNet';source=json.loads((root/'source.json').read_text());w=root/'onnx/dpdfnet8.onnx';assert hashlib.file_digest(w.open('rb'),'sha256').hexdigest()==source['sha256'];runtime=build_runtime_model(w);recipes=[('raw',1.),('wave',.125),('wave',.25),('wave',.5),('envelope',.25),('envelope',.5)]
 def tag(kind,s):return f'r95_dpdf_{kind}{round(s*100)}'
 for kind,s in recipes:
  out=R/'runs'/tag(kind,s);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 started=time.time();padding=1280
 for i,n in enumerate(names):
  b,sr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==16000 and b.shape==(48000,);x=np.pad(b,(padding,padding),mode='reflect');e=_enhance_with_runtime(x,sr,runtime=runtime,model_sample_rate=16000,attn_limit_db=None)[padding:padding+48000].astype('float64');b=b.astype('float64');rms=lambda v:np.sqrt(np.mean(v*v)+1e-20);assert e.shape==b.shape and np.isfinite(e).all();e*=rms(b)/rms(e);d=e-b;d*=min(1.,.1*rms(b)/rms(d));B,E=[stft(v,nperseg=512,noverlap=384)[2] for v in [b,e]];lr=np.clip(np.log(abs(E)+1e-8)-np.log(abs(B)+1e-8),-np.log(10)/20,np.log(10)/20)
  for kind,s in recipes:
   y=e.copy() if kind=='raw' else (b+s*d if kind=='wave' else istft(B*np.exp(s*lr),nperseg=512,noverlap=384)[1][:48000]);y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(kind,s)/n,y,16000,subtype='PCM_16')
  if (i+1)%16==0 or i+1==164:print(json.dumps({'DPDF_cascade':i+1,'seconds':time.time()-started}),flush=True)
 for kind,s in recipes:
  name=tag(kind,s);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'model':'Public DPDFNet8 secondary restoration with reflected same-input context','external_source':source,'kind':kind,'strength':s,'reflection_padding_samples':padding,'maximum_wave_delta_RMS_fraction':.1,'envelope_change_db_bound':1.,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'new_speech_generated':False,'seconds':time.time()-started},indent=2))
 out=R/'research_r95';out.mkdir(exist_ok=True);(out/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*recipe) for recipe in recipes]}))
if __name__=='__main__':main()
