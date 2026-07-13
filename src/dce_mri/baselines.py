import torch


class Bicubic(torch.nn.Module):
    """
    Deterministic smooth interpolation baseline between two time frames.

    The historical class name is retained for checkpoint and notebook
    compatibility. The operation interpolates intensities along the temporal
    axis; it does not resize the image in either spatial dimension.
    """
    group_size: int

    def __init__(self, group_size: int = 1) -> None:
        super().__init__()
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate uniformly spaced frames between the previous and next inputs.

        - Parameters:
            - x: Input tensor of shape (N, 2, H, W).
        - Returns: Upsampled tensor of shape (N, G, H, W).
        """
        if x.ndim != 4 or x.size(1) != 2:
            raise ValueError(f"Expected input of shape (N, 2, H, W), got {tuple(x.shape)}.")

        group = self.group_size
        if group <= 0:
            raise ValueError(f"group_size must be positive, got {group}.")
        prev, nxt = x[:, :1], x[:, 1:]

        # Uniformly spaced interpolation points between the neighbours (excluding endpoints)
        t = torch.linspace(
            0.0,
            1.0,
            steps=group + 2,
            device=x.device,
            dtype=x.dtype,
        )[1:-1].view(1, -1, 1, 1)

        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h01 = -2.0 * t3 + 3.0 * t2

        prev = prev.expand(-1, group, -1, -1)
        nxt = nxt.expand(-1, group, -1, -1)
        return prev.mul(h00).add_(nxt.mul(h01))
