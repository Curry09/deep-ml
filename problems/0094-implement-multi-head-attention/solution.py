import torch
import torch.nn.functional as F
from typing import Tuple
import math

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute Query, Key, and Value matrices.

    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)

    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    return X@W_q,X@W_k,X@W_v

def self_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product self-attention.

    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)

    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Your code here
    return F.softmax(Q@K.T/math.sqrt(Q.shape[-1]),dim=-1)@V

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, n_heads: int) -> torch.Tensor:
    """
    Compute multi-head attention.

    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads

    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    d_model=Q.shape[-1]
    if d
    d_heads=int(d_model/n_heads)
    Q_heads=Q.split(d_heads,dim=-1)
    K_heads=K.split(d_heads,dim=-1)
    V_heads=V.split(d_heads,dim=-1)
    attention_list=[]
    for i in range(len(Q_heads)):
        attention_list.append(self_attention(Q_heads[i],K_heads[i],V_heads[i]))
    return torch.cat(attention_list,dim=-1)

