import torch
import math
def pos_encoding(position: int, d_model: int):
    """
    Compute positional encodings for Transformer models.

    Args:
        position: sequence length (number of positions)
        d_model: model dimensionality

    Returns:
        torch.Tensor of shape (position, d_model) with dtype float16,
        or -1 if position == 0 or d_model <= 0.
    """
    if position == 0 or d_model <=0 :
 mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm        return -1
    # Your code here
    pe=torch.zeros((position,d_model))
    for i in range(d_model):
        for j in range(position):
            if i%2 == 0:
                pe[j][i]=math.sin(j/10000**(i/d_model))
            else:
                pe[j][i]=math.cos(j/10000**((i-1)/d_model))
    return pe.to(torch.float16)
            