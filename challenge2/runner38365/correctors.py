import torch,math
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):

    def __init__(self, c, d):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(4, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=(1, d), dilation=(1, d), groups=c), nn.Conv2d(c, c, 1), nn.GroupNorm(4, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=(d, 1), dilation=(d, 1), groups=c), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x + 0.2 * self.net(x)

class PostCorrector(nn.Module):

    def __init__(self):
        super().__init__()
        self.front = nn.Conv2d(9, 24, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(24, d) for d in [1, 2, 4, 8, 2, 1]])
        self.head = nn.Conv2d(24, 2, 1)
        self.level = nn.Linear(24, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.level.weight)
        nn.init.zeros_(self.level.bias)
        self.register_buffer('window', torch.hann_window(512))

    def encode(self, x, b):
        scale = b.std(-1, keepdim=True).clamp_min(0.0001)
        X = torch.stft(x / scale, 512, 128, window=self.window, return_complex=True)
        B = torch.stft(b / scale, 512, 128, window=self.window, return_complex=True)
        cross = X * B.conj()
        unit = cross / (cross.abs() + 1e-08)
        lb = torch.log(B.abs() + 0.0001).clamp(-9, 5)
        lx = torch.log(X.abs() + 0.0001).clamp(-9, 5)
        flux = torch.nn.functional.pad(lb[..., 1:] - lb[..., :-1], (1, 0))
        ratio = (B.abs() / (X.abs() + 0.0001)).clamp(0, 2)
        features = torch.stack([lb, lx, torch.log((X - B).abs() + 0.0001).clamp(-9, 5), unit.real, unit.imag, ratio, flux.clamp(-3, 3), B.real / (B.abs() + 0.0001), B.imag / (B.abs() + 0.0001)], 1)
        return (features, B, scale)

    def decode(self, features, B, b, scale, strength=1.0):
        h = self.blocks(self.front(features))
        raw = self.head(h)
        g = torch.tanh(raw[:, 0])
        loggain = math.log(10) / 20 * torch.where(g >= 0, 1.5 * g, 6.0 * g)
        phase = 0.12 * torch.tanh(raw[:, 1])
        delta = B * (torch.exp(torch.complex(loggain, phase)) - 1)
        d = torch.istft(delta, 512, 128, window=self.window, length=b.shape[-1]) * scale
        power = b.square().mean(-1, keepdim=True)
        d = d * torch.minimum(torch.ones_like(power), 0.08 * ((power + 1e-12) / (d.square().mean(-1, keepdim=True) + 1e-12)).sqrt())
        level = math.log(10) * 0.25 / 20 * torch.tanh(self.level(h.mean((2, 3))))
        y = (b + float(strength) * d) * torch.exp(float(strength) * level)
        return (y, raw)

    def forward(self, x, b, strength=1.0):
        f, B, s = self.encode(x, b)
        return self.decode(f, B, b, s, strength)

def conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())

class UNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.e0 = conv(16, 16)
        self.e1 = conv(16, 24)
        self.e2 = conv(24, 40)
        self.e3 = conv(40, 64)
        self.mid = nn.Sequential(Block(64, 1), Block(64, 2), Block(64, 4))
        self.d2 = conv(104, 40)
        self.d1 = conv(64, 24)
        self.d0 = conv(40, 16)

    def forward(self, x):
        a = self.e0(x)
        b = self.e1(F.avg_pool2d(a, 2))
        c = self.e2(F.avg_pool2d(b, 2))
        d = self.mid(self.e3(F.avg_pool2d(c, 2)))
        d = self.d2(torch.cat([F.interpolate(d, size=c.shape[-2:], mode='bilinear', align_corners=False), c], 1))
        d = self.d1(torch.cat([F.interpolate(d, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1))
        return self.d0(torch.cat([F.interpolate(d, size=a.shape[-2:], mode='bilinear', align_corners=False), a], 1))

class MultiResCorrector(PostCorrector):

    def __init__(self):
        super().__init__()
        self.front = nn.Conv2d(9, 16, 3, padding=1)
        self.blocks = UNet()
        self.head = nn.Conv2d(16, 2, 1)
        self.level = nn.Linear(16, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.level.weight)
        nn.init.zeros_(self.level.bias)
        self.level.requires_grad_(False)

    def decode(self, features, B, b, scale, strength=1.0):
        y, raw = super().decode(features, B, b, scale, strength)
        power = b.square().mean(-1, keepdim=True)
        y = y * ((power + 1e-20) / (y.square().mean(-1, keepdim=True) + 1e-20)).sqrt()
        return (y, raw)

class ReferenceCorrector(PostCorrector):

    def __init__(self):
        super().__init__()
        self.front = nn.Conv2d(14, 16, 3, padding=1)
        self.blocks = UNet()
        self.head = nn.Conv2d(16, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.level = nn.Identity()

    def encode(self, x, b, n):
        f, B, s = super().encode(x, b)
        N = torch.stft(n / s, 512, 128, window=self.window, return_complex=True)
        X = torch.stft(x / s, 512, 128, window=self.window, return_complex=True)
        cross = B * N.conj()
        unit = cross / (cross.abs() + 1e-08)
        extra = torch.stack([torch.log(N.abs() + 0.0001).clamp(-9, 5), (N.abs() / (B.abs() + 0.0001)).clamp(0, 4), unit.real, unit.imag, (N.abs() / (X.abs() + 0.0001)).clamp(0, 2)], 1)
        limit = 0.5 * B.abs() + 0.05 * X.abs()
        D = N * torch.minimum(torch.ones_like(limit), limit / (N.abs() + 1e-08))
        return (torch.cat([f, extra], 1), B, s, D)

    def decode(self, features, B, b, scale, D, strength=1.0):
        raw = self.head(self.blocks(self.front(features)))
        w = torch.complex(0.4 * torch.tanh(raw[:, 0]), 0.4 * torch.tanh(raw[:, 1]))
        delta = -w * D
        d = torch.istft(delta, 512, 128, window=self.window, length=b.shape[-1]) * scale
        power = b.square().mean(-1, keepdim=True)
        d = d * torch.minimum(torch.ones_like(power), 0.08 * ((power + 1e-12) / (d.square().mean(-1, keepdim=True) + 1e-12)).sqrt())
        y = b + float(strength) * d
        y = y * ((power + 1e-20) / (y.square().mean(-1, keepdim=True) + 1e-20)).sqrt()
        return (y, raw)

    def forward(self, x, b, n, strength=1.0):
        f, B, s, D = self.encode(x, b, n)
        return self.decode(f, B, b, s, D, strength)

class NativeGuidedCorrector(nn.Module):

    def __init__(self):
        super().__init__()
        self.front = nn.Conv2d(24, 16, 3, padding=1)
        self.net = UNet()
        self.head = nn.Conv2d(16, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('window', torch.hann_window(512))

    def forward(self, x, b, n, strength=1.0, aux=False):
        assert x.ndim == b.ndim == n.ndim == 2 and x.shape == b.shape == n.shape and (x.shape[-1] == 48000)
        p = b.square().mean(-1, keepdim=True)
        n = n * ((p + 1e-12) / (n.square().mean(-1, keepdim=True) + 1e-12)).sqrt()
        scale = b.std(-1, keepdim=True).clamp_min(0.0001)
        X, B, N = [torch.stft(v / scale, 512, 128, window=self.window, return_complex=True) for v in [x, b, n]]
        mag = lambda z: (z.real.square() + z.imag.square() + 1e-10).sqrt()
        mx, mb, mn = [mag(z) for z in [X, B, N]]
        unit = lambda z: z / (mag(z) + 1e-06)
        u = unit(X * B.conj())
        lb = torch.log(mb + 0.0001).clamp(-9, 5)
        flux = F.pad(lb[..., 1:] - lb[..., :-1], (1, 0)).clamp(-3, 3)
        vb = B / (mb + 0.0001)
        f = [lb, torch.log(mx + 0.0001).clamp(-9, 5), torch.log(mag(X - B) + 0.0001).clamp(-9, 5), u.real, u.imag, (mb / (mx + 0.0001)).clamp(0, 2), flux, vb.real, vb.imag]
        v = unit(N * B.conj())
        w = unit(X * N.conj())
        vn = N / (mn + 0.0001)
        vx = X / (mx + 0.0001)
        pool = lambda z: F.avg_pool2d(z[:, None], (3, 9), stride=1, padding=(1, 4))[:, 0]
        coh = pool((N * B.conj()).real) / (pool(mn.square()) * pool(mb.square()) + 1e-06).sqrt()
        f += [torch.log(mn + 0.0001).clamp(-9, 5), torch.log(mag(N - B) + 0.0001).clamp(-9, 5), v.real, v.imag, w.real, w.imag, (mn / (mx + 0.0001)).clamp(0, 2), (mb / (mn + 0.0001)).clamp(0, 2), vn.real, vn.imag, vx.real, vx.imag, coh.clamp(-1, 1), (mn / (pool(mn.square()).sqrt() + 0.0001)).clamp(0, 3), (mb / (pool(mb.square()).sqrt() + 0.0001)).clamp(0, 3)]
        assert len(f) == 24
        raw = self.head(self.net(self.front(torch.stack(f, 1))))
        g = torch.tanh(raw[:, 0])
        gain = math.log(10) / 20 * torch.where(g >= 0, 2 * g, 4 * g)
        phase = 0.08 * torch.tanh(raw[:, 1])
        a = torch.complex(0.25 * torch.tanh(raw[:, 2]), 0.15 * torch.tanh(raw[:, 3]))
        delta = B * (torch.exp(torch.complex(gain, phase)) - 1) + a * (N - B)
        limit = 0.6 * mb + 0.03 * mn
        delta = delta * torch.minimum(torch.ones_like(limit), limit / (mag(delta) + 1e-08))
        d = torch.istft(delta, 512, 128, window=self.window, length=48000) * scale
        d = d * torch.minimum(torch.ones_like(p), 0.15 * ((p + 1e-12) / (d.square().mean(-1, keepdim=True) + 1e-12)).sqrt())
        y = b + float(strength) * d
        y = y * ((p + 1e-12) / (y.square().mean(-1, keepdim=True) + 1e-12)).sqrt()
        return (y, raw) if aux else y
