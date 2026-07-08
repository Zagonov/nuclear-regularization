import torch


@torch.no_grad()
def matrix_metrics(model, target_matrix, eps=1e-12):
    matrix = model.product_matrix().detach().cpu()
    target_matrix = target_matrix.detach().cpu()
    singular_values = torch.linalg.svdvals(matrix)
    frobenius_norm = torch.linalg.matrix_norm(matrix, ord="fro")
    spectral_norm = singular_values[0].clamp_min(eps)
    recovery_error = torch.linalg.matrix_norm(matrix - target_matrix, ord="fro")

    return {
        "stable_rank": (frobenius_norm**2 / spectral_norm**2).item(),
        "nuclear_norm": singular_values.sum().item(),
        "frobenius_norm": frobenius_norm.item(),
        "spectral_norm": singular_values[0].item(),
        "recovery_error": recovery_error.item(),
        "relative_recovery_error": (
            recovery_error / target_matrix.norm().clamp_min(eps)
        ).item(),
        "effective_rank": (singular_values > eps).sum().item(),
        "singular_values": singular_values.detach().cpu().tolist(),
    }
