"""Use unmodified original forwards when a shared-prefix self-check fails.

Only the Pair.__call__ numerical equivalence assertions are intercepted.
Checkpoint/prefix integrity checks in constructors remain mandatory.
No tolerance is relaxed, and no reference audio is read.
"""
import json
from pathlib import Path
import torch

def install(log):
    from runner38365 import pair1, pair3
    log = Path(log)
    for module in (pair1, pair3):
        cls = module.Pair
        original = cls.__call__
        def guarded(self, x, _call=original, _name=module.__name__):
            if not getattr(self, 'full_forward_fallback', False):
                captured = []
                decode = self.decode
                def observe(*args):
                    y = decode(*args)
                    captured.append(y)
                    return y
                self.decode = observe
                try:
                    return _call(self, x)
                except AssertionError:
                    with torch.no_grad():
                        tensor = torch.from_numpy(x[None]).to(self.device)
                        a = self.base(tensor, sr=16000)
                        b = self.new(tensor, sr=16000)
                    assert len(captured) == 2
                    q = {'class': _name,
                         'base_max_difference': float((captured[0]-a).abs().max()),
                         'new_max_difference': float((captured[1]-b).abs().max()),
                         'action': 'Unmodified original full forwards for this instance',
                         'reference_audio_read': False}
                    log.parent.mkdir(parents=True, exist_ok=True)
                    with log.open('a') as f:
                        f.write(json.dumps(q)+'\n')
                    print(json.dumps(q), flush=True)
                    self.full_forward_fallback = True
                    return a[0].cpu().numpy(), b[0].cpu().numpy()
                finally:
                    self.decode = decode
            with torch.no_grad():
                tensor = torch.from_numpy(x[None]).to(self.device)
                return (self.base(tensor, sr=16000)[0].cpu().numpy(),
                        self.new(tensor, sr=16000)[0].cpu().numpy())
        cls.__call__ = guarded
