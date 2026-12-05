import torch
import os
import torchao
from torchao.quantization import Int8Tensor

# Allow TorchAO Int8Tensor during safe loading
torch.serialization.add_safe_globals([Int8Tensor])

def get_model_info(model):
    checkpoint = torch.load(
    model,
    map_location="cpu",
    weights_only=True
)

    #extract state dictionary
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    else:
        state_dict = checkpoint

    #get tensors
    tensors = [
        tensor for tensor in state_dict.values()
        if isinstance(tensor, torch.Tensor)
    ]

    #count parameters/elements
    params = sum(tensor.numel() for tensor in tensors)

    #calculate tensor storage size
    tensor_size = sum(
        tensor.numel() * tensor.element_size()
        for tensor in tensors
    ) / (1024 ** 2)

    #actual checkpoint file size
    file_size = os.path.getsize(model) / (1024 ** 2)

    #identify data types
    dtypes = set(
        str(tensor.dtype).replace("torch.", "")
        for tensor in tensors
    )

    return params, tensor_size, file_size, ", ".join(sorted(dtypes))


directory = os.path.dirname(__file__)
parent_directory = os.path.dirname(directory)

models = {
    "Base SAM Model": os.path.join(parent_directory, "models/sam_vit_b_01ec64.pth"),
    "Quantized no retrain": os.path.join(directory, "Compressed_Models/sam_vit_b_int8.pth"),
    "Quantized with retrain": os.path.join(directory, "Compressed_Models/bce_dice_coco_500_100_best.pth")
}

results = {}

for name, model in models.items():
    params, tensor_size, file_size, dtype = get_model_info(model)

    results[name] = {
        "parameters": params,
        "tensor_size": tensor_size,
        "file_size": file_size,
        "dtype": dtype
    }

base_size = results.get("Base SAM Model", {}).get("file_size")

print("\nSAM MODEL SIZE COMPARISON") 

print( f"{'Model':<28}" f"{'Parameters':<18}" f"{'Tensor MB':<15}" f"{'File MB':<15}" f"{'Data Type':<20}" f"{'Compression':<15}" )

for name, info in results.items():
    params = info["parameters"]
    tensor_size = info["tensor_size"]
    file_size = info["file_size"]
    dtype = info["dtype"]

    if base_size is not None and base_size > 0:
        compression = ((base_size - file_size) / base_size) * 100
        compression_text = f"{compression:.2f}%"
    else:
        compression_text = "N/A"

    print(
        f"{name:<28}"
        f"{params:<18,}"
        f"{tensor_size:<15.2f}"
        f"{file_size:<15.2f}"
        f"{dtype:<20}"
        f"{compression_text:<15}"
    )
