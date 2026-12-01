"""Use native BF16 where supported; otherwise retain FP32 inference."""
def supports_bf16(device):
    if device == 'xpu': return True
    if device != 'cuda': return False
    import torch
    return bool(torch.cuda.is_bf16_supported(including_emulation=False))
