import torch
from .models import bridge,strict_constructor,PUBLIC as W
class Pair:

    def __init__(self, path, device='xpu'):
        bridge()
        from models.predictor.tfgridnet import TFGridNet
        strict_constructor(TFGridNet)
        self.device = device
        self.base = TFGridNet.from_pretrained(W).to(device).eval()
        self.new = TFGridNet.from_pretrained(W).to(device).eval()
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert not ck['provided_course_clean_used']
        state = ck['model']
        prefix = tuple((f'blocks.{i}.' for i in range(self.base.n_layers - 3, self.base.n_layers)))
        for k, v in self.base.state_dict().items():
            if not k.startswith((*prefix, 'deconv.')):
                assert torch.equal(v.cpu(), state[k]), 'Frozen prefix changed: ' + k
        self.new.load_state_dict(state, strict=True)
        self.window = torch.hann_window(int(16000 * self.base.win_len), device=device)
        self.checked = False

    def decode(self, h, std, model, N):
        b = h
        for block in model.blocks[-3:]:
            b = block(b)
        b = model.deconv(b).permute(0, 3, 2, 1)
        fft = int(16000 * model.fft_len)
        hop = int(16000 * model.hop_len)
        y = torch.istft(b[..., 0] + 1j * b[..., 1], fft, hop, fft, self.window) * std
        return torch.nn.functional.pad(y, (0, N - y.shape[-1]))

    @torch.no_grad()
    def __call__(self, x):
        x = torch.from_numpy(x[None]).to(self.device)
        std = x.std(1, keepdim=True) + 1e-12
        mean = x.mean(1, keepdim=True)
        fft = int(16000 * self.base.fft_len)
        hop = int(16000 * self.base.hop_len)
        z = torch.view_as_real(torch.stft((x - mean) / std, fft, hop, fft, self.window, return_complex=True))
        h = self.base.conv(z.permute(0, 3, 2, 1))
        for block in self.base.blocks[:-3]:
            h = block(h)
        a = self.decode(h, std, self.base, x.shape[-1])
        b = self.decode(h, std, self.new, x.shape[-1])
        if not self.checked:
            assert float((a - self.base(x, sr=16000)).abs().max()) < 1e-05
            assert float((b - self.new(x, sr=16000)).abs().max()) < 1e-05
            self.checked = True
        return (a[0].cpu().numpy(), b[0].cpu().numpy())
