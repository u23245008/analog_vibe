"""Evaluate a completed Train-Noisy-only adaptation on Validation/Noisy.
Reference data is not imported; scoring occurs in a later independent process.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from pathlib import Path
import argparse,json,time,hashlib,torch,numpy as np,soundfile as sf,inspect,ast,textwrap
def install_exact_istft_length(cls):
 original=cls.forward;tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
 class FixLength(ast.NodeTransformer):
  count=0
  def visit_Call(self,node):
   self.generic_visit(node)
   if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch' and node.func.attr=='istft':
    assert not any(k.arg=='length' for k in node.keywords)
    node.keywords.append(ast.keyword(arg='length',value=ast.Name(id='n_samples',ctx=ast.Load())));self.count+=1
   return node
 fixer=FixLength();tree=fixer.visit(tree);assert fixer.count==1;ast.fix_missing_locations(tree);scope=original.__globals__.copy();exec(compile(tree,inspect.getsourcefile(original),'exec'),scope);cls.forward=scope['forward'];return original
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--checkpoint');p.add_argument('--tag',default='r8_student_selected');a=p.parse_args();assert a.noisy.name=='noisy' and a.noisy.parent.name=='validation';assert Path(a.tag).name==a.tag
 root=R/'noisy_adaptation_r8';m=json.loads((root/'training_manifest.json').read_text());assert m['complete'] and m['provided_clean_used'] is False and m['validation_audio_used'] is False and m['reference_metric_labels_used'] is False
 weight=root/'checkpoints'/(a.checkpoint or m['selected_checkpoint']);assert weight.parent==root/'checkpoints'
 ck=torch.load(weight,map_location='cpu',weights_only=True);assert ck['provided_clean_used'] is False and ck['validation_audio_used'] is False
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 original_forward=install_exact_istft_length(TFGridNet)
 init=torch.load(W/'Predictor.pt',map_location='cpu',weights_only=True,mmap=True);model=TFGridNet(**init['cfg']);del init;model.load_state_dict(ck['model'],strict=True);del ck;model.to('xpu').eval();model.requires_grad_(False)
 names=sorted(f.name for f in a.noisy.glob('*.wav'));assert len(names)==164
 out=R/'runs'/a.tag;legacy_out=R/'runs'/(a.tag+'_legacy_tail')
 for d in [out,legacy_out]:d.mkdir(exist_ok=True);assert not (d/'inference_complete.json').exists()
 started=time.time();base='r6_band_50_25_10';proof=None
 with torch.inference_mode():
  for i,n in enumerate(names):
   x,sr=sf.read(a.noisy/n,dtype='float32');b,bsr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,)
   tensor=torch.from_numpy(x[None]).to('xpu');y=model(tensor,sr=16000)[0].cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all()
   old=y.copy();tail=len(x)%int(sr*model.hop_len)
   if tail:old[-tail:]=0.
   if i==0:
    reference=original_forward(model,tensor,sr=16000)[0].cpu().numpy();error=float(abs(old-reference).max());assert error<1e-5
    proof={'provided_clean_used':False,'file':n,'exact_length_vs_native_prefix_and_zero_pad_max_error':error,'recovered_tail_samples':tail,'reference_kind':'Original public forward on the same Noisy input, not Clean'}
   for d,value in [(out,y),(legacy_out,old)]:
    value*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(value.astype('float64')**2)+1e-20));value*=min(1.,.999/max(float(abs(value).max()),1e-12));sf.write(d/n,value,sr,subtype='PCM_16')
   if i==0 or (i+1)%16==0 or i+1==164:print(json.dumps({'candidate':a.tag,'done':i+1,'seconds':time.time()-started}),flush=True)
 meta={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'parents_use':'Noisy-derived output RMS only','method':'Public GAP Predictor adapted on supplied Train/Noisy-derived pseudo-targets only','provided_clean_used_in_training':False,'validation_audio_used_in_training':False,'checkpoint':str(weight.relative_to(R)),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'training_manifest_sha256':hashlib.sha256((root/'training_manifest.json').read_bytes()).hexdigest(),'strict_state_load':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'source_url':'https://github.com/Xiaobin-Rong/gap-urgenet','seconds':time.time()-started}
 for d,fixed in [(out,True),(legacy_out,False)]:
  (d/'inference_complete.json').write_text(json.dumps({**meta,'istft_length_explicitly_restored':fixed,'legacy_zero_padding_reproduced_from_same_prediction':not fixed},indent=2));(d/'noisy_only_tail_prediction_check.json').write_text(json.dumps(proof,indent=2))
if __name__=='__main__':main()
