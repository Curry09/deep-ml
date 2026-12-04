import torch
from typing import List
import math
def log_softmax(scores: List[float]) -> torch.Tensor:
    """
    Compute the log-softmax of a 1D list of scores using PyTorch.
    Args:
        scores: list of floats
    Returns:
        torch.Tensor of log-softmax values
    """
    # Your code here
    max_scores=max(scores)
    shift_scores = [score - max_scores for score in scores]
    exp_scores = [math.exp(score) for score in shift_scores]
    sum_scores = sum(exp_scores)
    return torch.as_tensor([score-math.log(sum_scores) for score in shift_scores])