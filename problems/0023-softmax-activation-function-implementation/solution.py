import torch
import torch.nn.functional as F
import math
def softmax(scores: list[float]) -> list[float]:
    """
    Compute the softmax activation function using PyTorch's built-in API.
    Input:
      - scores: list of floats (logits)
    Returns:
      - list of floats representing the softmax probabilities.
    """
    # Your implementation here
    max_score=max(scores)
    shift_scores=[score- max_score for score in scores]
    exp_scores= [math.exp(score) for score in shift_scores]
    sum_scores=sum(exp_scores)
    return [score/sum_scores for score in exp_scores]
