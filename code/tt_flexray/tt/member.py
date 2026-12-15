"""A TT member as the torch.nn.Module upstream fxr expects, so FleXraySegmenter drives it unchanged."""
import torch

from tt_flexray.tt.layout import prepare_plan
from tt_flexray.tt.network import TTFlexrayUNet
from tt_flexray.tt.profiles import Profile


class TTMember(torch.nn.Module):
    def __init__(self, device, upstream_member: torch.nn.Module, profile: Profile, hw=(256, 256)):
        super().__init__()
        self.register_buffer("_host_device_marker", torch.zeros(1))   # fxr infers the member device from a buffer
        self.net = TTFlexrayUNet(device, prepare_plan(upstream_member, profile.split_input), profile, hw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 1:
            return self.net.forward(x.float())
        return torch.cat([self.net.forward(x[i:i + 1].float()) for i in range(x.shape[0])])
