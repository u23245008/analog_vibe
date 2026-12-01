"""Numerical parity with pinned public SB schedule/sampler, no dataset/audio access."""
import sys
import ast,json,types,torch
from sb_runtime_r15 import R,Runtime
root=R/'external/sgmse_public/sgmse'
source=ast.parse((root/'sampling/__init__.py').read_text())
node=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='get_sb_sampler')
env={'torch':torch};exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'public_sb_sampler','exec'),env)
sde=ast.parse((root/'sdes.py').read_text(encoding='utf-8'));cls=next(n for n in sde.body if isinstance(n,ast.ClassDef) and n.name=='SBVESDE');sig=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_sigmas_alphas');exec(compile(ast.fix_missing_locations(ast.Module(body=[sig],type_ignores=[])),'public_sb_schedule','exec'),env)
state=types.SimpleNamespace(c=.4,k=2.6,N=8,T=1,eps=1e-8);state._sigmas_alphas=types.MethodType(env['_sigmas_alphas'],state)
rt=object.__new__(Runtime);rt.device='cpu';rt.h={'k':2.6,'c':.4,'eps':1e-8,'n_fft':510,'hop_length':128,'spec_abs_exponent':.5,'spec_factor':.15};rt.window=torch.hann_window(510)
torch.manual_seed(915);wave=torch.randn(48000)*.03
class Dummy(torch.nn.Module):
 def forward(self,x,y,t):return .7*x+.2*y
rt.model=Dummy();actual=rt.run(wave,8);scale=wave.abs().max();y,n=rt.encode(wave[None]/scale);expected,_=env['get_sb_sampler'](state,rt.model,y,eps=1e-4,sampler_type='ode')();expected=(rt.decode(expected,n,48000)*scale)[0].numpy();err=float(abs(actual-expected).max());assert err<2e-5,err
j={'complete':True,'provided_audio_read':False,'public_schedule_and_sampler_ast_only':True,'official_vs_runtime_max_abs_error':err,'note':'All public formulas are deterministic; synthetic random numerical tensors only, no generated speech/audio corpus.'};(R/'research_r15/numerical_audit.json').write_text(json.dumps(j,indent=2));print(json.dumps(j))
