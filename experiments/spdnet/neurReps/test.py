import torch
from spd_learn.modules import SPDBatchNormMeanVar

def discover_spdbn_attributes():
    print("Initializing SPDBatchNormMeanVar...")
    # Initialize with dummy values based on your script
    layer = SPDBatchNormMeanVar(
        num_features=5, 
        momentum=0.1,
        bias_requires_grad=False,
        weight_requires_grad=True,
        n_iter=1
    )

    print("\n=== Registered Buffers (This is where running stats live) ===")
    buffers = list(layer.named_buffers())
    if not buffers:
        print("No buffers found!")
    for name, buf in buffers:
        print(f"Name: '{name}'\t| Shape: {buf.shape}")

    print("\n=== Registered Parameters (Learnable weights/biases) ===")
    params = list(layer.named_parameters())
    if not params:
        print("No parameters found!")
    for name, param in params:
        print(f"Name: '{name}'\t| Shape: {param.shape}")

    print("\n=== All Custom Attributes ===")
    # Filter out standard PyTorch module attributes to see only what spd_learn added
    import torch.nn as nn
    standard_attrs = set(dir(nn.Module()))
    custom_attrs = [a for a in dir(layer) if a not in standard_attrs and not a.startswith('_')]
    print(custom_attrs)

if __name__ == "__main__":
    discover_spdbn_attributes()
