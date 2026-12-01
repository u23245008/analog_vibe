"""Noisy-only bounded spectral prewhitening and matched post-dewhitening.
Changes the neural model's input noise color, then restores output speech color.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import torch,numpy as np,soundfile as sf,json,time,hashlib
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter1d
def main():
 base='r73_view_delta_envelope50';front='r38_resolution_front115';parents=[base,front,'r9_gap_exact'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);data=__import__('pathlib').Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';out=R/'runs/r80_whitened';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);enc=lambda x:stft(x,nperseg=512,noverlap=384)[2];dec=lambda z:istft(z,nperseg=512,noverlap=384)[1][:48000];started=time.time();rows=[]
 with torch.inference_mode():
  for start in range(0,164,4):
   group=names[start:start+4];inputs=[];gains=[];anchors=[]
   for n in group:
    f,sr=sf.read(R/'runs'/front/n,dtype='float64');x,xsr=sf.read(data/n,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/n,dtype='float64');b,bsr=sf.read(R/'runs'/base/n,dtype='float64');assert sr==xsr==gsr==bsr==16000 and f.shape==x.shape==g.shape==b.shape==(48000,);N=enc(x-g);power=gaussian_filter1d((abs(N)**2).mean(axis=1),12.);floor=max(float(power.mean())*.01,1e-15);lr=-.25*np.log((power+floor)/(np.exp(np.mean(np.log(power+floor)))));lr=np.clip(lr,-3*np.log(10)/20,3*np.log(10)/20);gain=np.exp(gaussian_filter1d(lr,6.));inputs.append(dec(enc(f)*gain[:,None]).astype('float32'));gains.append(gain);anchors.append(b)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack(inputs)).to('xpu'),sr=16000)
   for n,p,gain,b in zip(group,pred.float().cpu().numpy(),gains,anchors):
    y=dec(enc(p)/gain[:,None]);y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(out/n,y,16000,subtype='PCM_16');rows.append({'file':n,'minimum_input_gain_db':float(20*np.log10(gain.min())),'maximum_input_gain_db':float(20*np.log10(gain.max()))})
   if (start+len(group))%16==0 or start+len(group)==164:print(json.dumps({'candidate':'r80_whitened','done':start+len(group),'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Noise-PSD-derived smooth prewhitening, frozen public GAP, matched inverse spectral response; no permanent band removal','maximum_input_whitening_gain_db':3.,'dewhitening_after_inference':True,'checkpoint_sha256':hashlib.file_digest((W/'Predictor.pt').open('rb'),'sha256').hexdigest(),'strict_state_load':True,'precision':'BF16','fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'hard_output_band_cut':False,'Noisy_derived_baseline_rms_preserved':True,'seconds':time.time()-started},indent=2));root=R/'research_r80';root.mkdir(exist_ok=True);(root/'diagnostics.json').write_text(json.dumps({'provided_clean_used':False,'rows':rows},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
