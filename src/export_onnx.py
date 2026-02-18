import torch
from .model import PRISMX

def export():
    model = PRISMX()
    model.load_state_dict(torch.load("models/prismx_fp32.pth"))
    model.eval()

    dummy = torch.randn(1,1,128,128)

    torch.onnx.export(model,
                      dummy,
                      "models/prismx.onnx",
                      input_names=["input"],
                      output_names=["output"],
                      opset_version=13)

if __name__ == "__main__":
    export()
