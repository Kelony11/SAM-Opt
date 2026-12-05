import os
import torch
from segment_anything import sam_model_registry
from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
)

#set directory path
directory = os.path.dirname(__file__)
parent_directory = os.path.dirname(directory)

#define output path
output_path = os.path.join(directory, f'Compressed_Models/sam_vit_b_int8.pth')

#load torch
t = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

#load SAM model checkpoint
print("Load model checkpoint")
sam_checkpoint = os.path.join(parent_directory, "models/sam_vit_b_01ec64.pth")
model_type = "vit_b"
sam = sam_model_registry[model_type](checkpoint = sam_checkpoint)
sam.to(t)
sam.eval()

#quantize image encoder
print("Applying TorchAO INT8 quantization")
quantize_(sam.image_encoder, Int8WeightOnlyConfig(), device=t,)

sam.eval()

#Save compressed model
torch.save(
    {
        "state_dict": sam.state_dict(),
        "quantization": "INT8 Weight Only",
        "architecture": "SAM ViT-B",
    },
    output_path,
)


