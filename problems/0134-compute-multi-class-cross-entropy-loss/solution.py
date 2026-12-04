import torch

def compute_cross_entropy_loss(predicted_probs: torch.Tensor, true_labels: torch.Tensor, epsilon: float = 1e-15) -> float:
    """Compute average cross-entropy loss for multi-class classification.
    
    Args:
        predicted_probs: Tensor of predicted probabilities (batch_size, num_classes)
        true_labels: One-hot encoded true labels (batch_size, num_classes)
        epsilon: Small value for numerical stability
    
    Returns:
        Average cross-entropy loss as a float
    """
  
    cel=torch.tensor(0.0)
    for i in range(predicted_probs.size(dim=0)):
        predicted_prob=predicted_probs[i]
        true_label=true_labels[i]
        cel=cel+true_label@torch.log(predicted_prob+epsilon)
    cel=-cel/torch.as_tensor(predicted_probs.size(dim=0))
    return cel.item()