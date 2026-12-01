"""Check official native DeepFilterNet3 and its delay compensation using Noisy only."""
import sys
from pathlib import Path
import sys,json,subprocess,time
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import resample_poly
data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);source=sorted((data/'train/noisy').glob('*.wav'))[0];x,sr=sf.read(source,dtype='float32');assert sr==16000 and x.shape==(48000,);root=R/'research_r17/dfn_smoke';root.mkdir(parents=True,exist_ok=True);wave=resample_poly(x,3,1).astype('float32');inp=root/'train_noisy48.wav';sf.write(inp,np.pad(wave,(0,1440)),48000,subtype='FLOAT');model=R/'external/checkpoints/DeepFilterNet3/DeepFilterNet3_onnx.tar.gz';exe=R/'external/deepfilternet_native/deep-filter.exe';rows=[]
for label,extra in [('identity',['-a','0']),('native',[])]:
 out=root/label;out.mkdir(exist_ok=True);sf.write(inp,wave if label=='identity' else np.pad(wave,(0,1440),mode='reflect'),48000,subtype='FLOAT');start=time.time();p=subprocess.run([str(exe),'-m',str(model),*(['-D'] if label!='identity' else []),'-o',str(out),*extra,str(inp)],capture_output=True,text=True);print(p.stdout[-2000:],p.stderr[-2000:],flush=True);assert p.returncode==0,p.returncode;files=list(out.glob('*.wav'));assert len(files)==1;v,vsr=sf.read(files[0],dtype='float32');assert vsr==48000 and v.ndim==1 and np.isfinite(v).all();row={'mode':label,'output_name':files[0].name,'samples':len(v),'seconds':time.time()-start,'rms':float(np.sqrt(np.mean(v*v)))}
 if label=='identity':
  assert v.shape==wave.shape,(v.shape,wave.shape);row['identity_max_abs_error']=float(abs(v-wave).max());row['identity_relative_l2_error']=float(np.linalg.norm(v-wave)/np.linalg.norm(wave));assert row['identity_relative_l2_error']<.005,row
 else:
  assert v.shape==wave.shape
  from scipy.signal import correlate,correlation_lags
  c=correlate(v,wave,method='fft');lags=correlation_lags(len(v),len(wave));row['noisy_only_diagnostic_lag_samples']=int(lags[np.argmax(abs(c))]);row['diagnostic_lag_used_to_shift_output']=False;assert abs(row['noisy_only_diagnostic_lag_samples'])<48,row
 rows.append(row);print(json.dumps(row),flush=True)
(R/'research_r17/dfn_smoke.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'input':'Existing Train Noisy resampled to 48k for the official native runtime','new_speech_generated':False,'delay_compensation':'Official -D and fixed 1440 reflected tail samples; derived from FFT960-hop480+lookahead2*hop480, not fitted to Clean','bypass_identity_note':'0dB attenuation bypasses DSP and has no latency, so -D is correctly disabled for that control','checks':rows},indent=2))
