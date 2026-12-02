"""Fixed Noisy-only neural input variations, applied to every validation clip."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import argparse,json,time,hashlib,shutil
import numpy as np,soundfile as sf,torch
from scipy.signal import resample_poly,fftconvolve

def gaussian_filter1d(x,sigma):
 # Same symmetric-boundary, four-sigma Gaussian; FFT avoids quadratic work.
 radius=int(4*sigma+.5);offset=np.arange(-radius,radius+1,dtype='float64');kernel=np.exp(-.5*(offset/sigma)**2);kernel/=kernel.sum();return fftconvolve(np.pad(x,(radius,radius),mode='symmetric'),kernel,mode='valid')

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['rate90','agc','cycle128','polarity']);a=p.parse_args();base='r38_resolution_fusion_a10_p50';front='r38_resolution_front115';fm=json.loads((R/'runs'/front/'inference_complete.json').read_text());bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());names=sorted(bm['input_files']);assert len(names)==164 and fm['complete'] and bm['complete'] and not fm['provided_clean_used_in_inference'] and not bm['provided_clean_used_in_inference'];eligible=set(fm['eligible_files']);tag='r49_'+a.mode;out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();original=R/'runs/r49_original';original.mkdir(exist_ok=True)
 if not (original/'inference_complete.json').exists():
  for n in names:shutil.copyfile(R/'runs'/('r38_resolution_public115' if n in eligible else 'r9_gap_exact')/n,original/n)
  (original/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':['r38_resolution_public115','r9_gap_exact'],'routing':'Only existing Noisy-feature common-reference eligibility; never score or target','fixed_global_recipe':True}))
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);started=time.time();diagnostics=[]
 with torch.inference_mode():
  for start in range(0,164,4):
   group=names[start:start+4];inputs=[];gains=[];anchors=[]
   for n in group:
    x,sr=sf.read(R/'runs'/front/n,dtype='float32');b,bsr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);anchors.append(b)
    if a.mode=='rate90':inputs.append(resample_poly(x,9,10));gains.append(None)
    elif a.mode=='cycle128':inputs.append(np.pad(x,(128,128),mode='reflect'));gains.append(None)
    elif a.mode=='polarity':inputs.append(-x);gains.append(None)
    else:
     voice,vsr=sf.read(original/n,dtype='float32');assert vsr==sr and voice.shape==x.shape;local=np.sqrt(np.maximum(gaussian_filter1d(voice.astype('float64')**2,640),1e-12));global_rms=np.sqrt(np.mean(voice.astype('float64')**2)+1e-12);loggain=np.clip(.5*np.log(global_rms/np.maximum(local,.1*global_rms)),-3*np.log(10)/20,3*np.log(10)/20);gain=np.exp(gaussian_filter1d(loggain,320)).astype('float32');inputs.append(x*gain);gains.append(gain)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack(inputs)).to('xpu'),sr=16000)
   for n,y,g,b in zip(group,pred.float().cpu().numpy(),gains,anchors):
    y=resample_poly(y,10,9) if a.mode=='rate90' else (y[128:48128] if a.mode=='cycle128' else (-y if a.mode=='polarity' else y/g))
    assert y.shape==b.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,16000,subtype='PCM_16')
   if (start+len(group))%16==0 or start+len(group)==164:print(json.dumps({'candidate':tag,'done':start+len(group),'seconds':time.time()-started}),flush=True)
 methods={'rate90':'Existing Noisy preconditioning then 9/10 time resampling, neural restoration and inverse resampling','agc':'Smooth Noisy-derived speech RMS compression bounded +-3dB before neural restoration; inverse gain after restoration','cycle128':'Reflect-pad Noisy by 128 samples each side, half-STFT-hop cycle shift; restore waveform then remove only artificial padding; no reference-derived alignment','polarity':'Invert the sign of every Noisy input, run the same frozen neural model, and invert output sign; unchanged input frequencies, duration and RMS'}
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[front,base,'r49_original'],'all_inputs_same_fixed_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'query_filename_used_for_parameters':False,'new_speech_generated':False,'checkpoint_sha256':hashlib.file_digest((W/'Predictor.pt').open('rb'),'sha256').hexdigest(),'method':methods[a.mode],'seconds':time.time()-started},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
