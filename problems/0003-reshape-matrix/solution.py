import torch
import numpy as np

def reshape_matrix(a, new_shape) -> torch.Tensor:
    """
    Reshape a 2D matrix `a` to shape `new_shape` using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a tensor of shape `new_shape`, or an empty tensor (`torch.tensor([])`)
    if the number of elements does not match.
    """
    if not isinstance(a,torch.Tensor):
        a=torch.tensor(a)
    if a.numel() != np.prod(new_shape):
        return torch.tensor([])
    return torch.reshape(a,tuple(new_shape))