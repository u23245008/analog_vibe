import sys
from infer_gap_r6 import R
from bandnet_r65 import BandNet
import torch,numpy as np,soundfile as sf,json,hashlib
def main():
 root=R/'noisy_adaptation_r65';m=json.loads((root/'training_manifest.json').read_text());assert m['complete'] and not m['provided_clean_used'] and not m['validation_audio_used'];assert all(hashlib.file_digest((R/n).open('rb'),'sha256').hexdigest()==h for n,h in m['source_hashes'].items());ck=root/'checkpoints'/m['selected_checkpoint'];state=torch.load(ck,map_location='cpu',weights_only=True);assert not state['provided_clean_used'] and not state['validation_audio_used'];model=BandNet();model.load_state_dict(state['model'],strict=True);model.eval().requires_grad_(False);torch.set_num_threads(2);base='r59_conservative_75';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used_in_inference'];names=sorted(bm['input_files']);assert len(names)==164;out=R/'runs/r65_bandnet';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 with torch.inference_mode():
  for n in names:
   x,sr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==16000 and x.shape==(48000,);y,_=model(torch.from_numpy(x[None]));y=y[0].numpy();assert y.shape==x.shape and np.isfinite(y).all();y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,16000,subtype='PCM_16')
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'validation_audio_used_in_training':False,'input_files':names,'parents':[base],'method':'Own bounded phase-preserving gain network trained with frozen nonintrusive quality estimates and identity regularization on Train-Noisy estimates','quality_predictor_used_in_inference':False,'checkpoint_sha256':hashlib.file_digest(ck.open('rb'),'sha256').hexdigest(),'maximum_gain_db':1.,'Noisy_derived_input_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2))
if __name__=='__main__':main()
