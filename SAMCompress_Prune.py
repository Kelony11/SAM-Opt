import os
import torch
from segment_anything import sam_model_registry
import torch_pruning as tp

#set directory path
directory = os.path.dirname(__file__)

#define output path
output_path = os.path.join(directory, f'Outputs/sam_vit_b_prune.pth')

#load torch
t = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

#load SAM model checkpoint
print("Load model checkpoint")
sam_checkpoint = "sam_vit_b_01ec64.pth"
model_type = "vit_b"
sam = sam_model_registry[model_type](checkpoint = sam_checkpoint)
sam.to(t)
sam.eval()

#apply torch pruning
print("Applying Torch Pruning")

#generate exampple inputs, use cpu to avoid memory issues
example_inputs = torch.randn(
    1, 3, 1024, 1024,
    device=t
)

#define pruning importance
importance = tp.importance.MagnitudeImportance(p=2)

#init pruner using magintude pruning
pruner = tp.pruner.MagnitudePruner(
    sam.image_encoder,
    example_inputs,
    importance=importance,
    pruning_ratio=0.1,
    iterative_steps=1,
    unwrapped_parameters=[]
)

pruner.step()

#validate model
sam.eval()

with torch.no_grad():
    output = sam.image_encoder(example_inputs)

#Save compressed model
torch.save(
    {
        "state_dict": sam.state_dict(),
        "pruning_method": "Magnitude Pruning",
        "architecture": "SAM ViT-B",
    },
    output_path,
)


