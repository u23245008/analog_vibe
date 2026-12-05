"""Offline loaders for the selected frozen checkpoints, identical base operations."""
from pathlib import Path
import sys,torch,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runtime_sources'))
from infer_gap_r6 import bridge,strict_constructor
PUBLIC=ROOT/'runtime_sources/external/checkpoints/gap-urgenet/Predictor.pt'
DEVICE='cpu'
def empty_cache():
 gc.collect()
 if DEVICE=='xpu':torch.xpu.empty_cache()
 elif DEVICE=='cuda':torch.cuda.empty_cache()
def bf16():
 from runner38005.precision import supports_bf16
 return supports_bf16(DEVICE)
def load_model(path,device='cpu'):
 bridge()
 from models.predictor.tfgridnet import TFGridNet
 strict_constructor(TFGridNet)
 q=torch.load(path,map_location='cpu',weights_only=True)
 assert not q['provided_course_clean_used']
 cfg=q.get('cfg')
 if cfg is None:cfg=torch.load(PUBLIC,map_location='cpu',weights_only=True,mmap=True)['cfg']
 m=TFGridNet(**cfg);m.load_state_dict(q['model'],strict=True);return m.to(device).eval().requires_grad_(False)
class Native(torch.nn.Module):
 def __init__(self,base):super().__init__();self.base=base
 def forward(self,x,n=None,sr=16000):
  assert n is None,'This selected recipe uses native Noisy-only queries'
  return self.base(x,sr=sr)
def load_reference_model(path,device='cpu'):
 bridge()
 from models.predictor.tfgridnet import TFGridNet
 q=torch.load(path,map_location='cpu',weights_only=True);assert not q['provided_course_clean_used'];m=TFGridNet(**q['cfg']);state={k[5:]:v for k,v in q['model'].items() if k.startswith('base.')};assert set(q['model'])-{'base.'+k for k in state}=={'noise_conv.weight'};m.load_state_dict(state,strict=True);return Native(m).to(device).eval().requires_grad_(False)
def public_class():
 bridge()
 from models.predictor.tfgridnet import TFGridNet
 from infer_student_r8 import install_exact_istft_length
 original=install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);return TFGridNet,original
