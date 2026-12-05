import os
import torch
from segment_anything import sam_model_registry
import torch_pruning as tp

#set directory path
directory = os.path.dirname(__file__)
parent_directory = os.path.dirname(directory)

#define output path
output_path = os.path.join(directory, f'Compressed_Models/sam_vit_b_prune.pth')

#load torch
t = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

#set cores
torch.set_num_threads(8)
torch.set_num_interop_threads(4)

#load SAM model checkpoint
print("Load model checkpoint")
sam_checkpoint = os.path.join(parent_directory, "models/sam_vit_b_01ec64.pth")
model_type = "vit_b"
sam = sam_model_registry[model_type](checkpoint = sam_checkpoint)
example_inputs = (
    torch.randn(1, 3, 1024, 1024, device="cpu"),
)

sam.image_encoder.to("cpu")

print("Init Pruner")
importance = tp.importance.RandomImportance()

pruner = tp.pruner.MagnitudePruner(
    model=sam.image_encoder,
    example_inputs=example_inputs,
    importance=importance,
    pruning_ratio=0.1,
    iterative_steps=1
)

print("Pruner step")
pruner.step()

print("sam eval")
#validate model
sam.eval()

print("validate")
with torch.no_grad():
    output = sam.image_encoder(example_inputs)


print("save")
#Save compressed model
torch.save(
    {
        "state_dict": sam.state_dict(),
        "pruning_method": "Magnitude Pruning",
        "architecture": "SAM ViT-B",
    },
    output_path,
)


