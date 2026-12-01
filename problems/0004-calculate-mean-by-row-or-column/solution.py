import torch

def calculate_matrix_mean(matrix, mode: str) -> torch.Tensor:
    """
    Calculate mean of a 2D matrix per row or per column using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 1-D tensor of means or raises ValueError on invalid mode.
    """
    a_t = torch.as_tensor(matrix, dtype=torch.float)
    # Your implementation here
    if mode=="column":
        a_t=a_t.T

    row_len=a_t.size(dim=0)
    col_len=a_t.size(dim=1)
    result=torch.zeros(row_len)
    for i in range(row_len):
        sum_row=0
        for a_j in a_t[i]:
            sum_row += a_j

        result[i]=sum_row/col_len

    return result
