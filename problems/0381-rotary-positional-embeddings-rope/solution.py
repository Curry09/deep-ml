import torch
import math

def rope(position, base, d):
    tmp=torch.zeros((d,d))
    for i in range(d-1):
        if i%2 == 0:
            theta = position/base**(i/d)
            tmp[i][i] = math.cos(theta)
            tmp[i][i+1] = -math.sin(theta)
            tmp[i+1][i] = math.sin(theta)
            tmp[i+1][i+1] = math.cos(theta)
    return tmp


def apply_rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """
    Apply Rotary Positional Embeddings (RoPE) to input embeddings.
    
    Args:
        x: Input embeddings of shape (seq_len, d), d must be even
        positions: Position indices of shape (seq_len,)
        base: Base for frequency computation (default: 10000.0)
    
    Returns:
        Embeddings with rotary positional encoding applied, shape (seq_len, d)
    """
    # Your code here
    d=x.size(dim=-1)
    for w in range(x.size(dim=0)):
        #注意这里的positions不一定是按顺序的，要加上positions[w]
        x[w] = rope(positions[w],base,d) @ x[w]
    
    return x
