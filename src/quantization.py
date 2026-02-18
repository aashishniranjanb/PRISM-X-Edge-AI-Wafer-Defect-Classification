import torch
from .model import PRISMX

def quantize():
    model = PRISMX()
    model.load_state_dict(torch.load("models/prismx_fp32.pth"))
    model.eval()

    model.qconfig = torch.quantization.get_default_qat_qconfig("fbgemm")
    torch.quantization.prepare_qat(model, inplace=True)

    # Normally fine-tune few epochs here

    torch.quantization.convert(model, inplace=True)

    torch.save(model.state_dict(), "models/prismx_int8.pth")

if __name__ == "__main__":
    quantize()
