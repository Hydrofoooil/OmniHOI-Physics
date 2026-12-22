import torch
from torch.nn.functional import linear


class SubmanifoldConv3d(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.out_channels = layer.out_channels

    def forward(self, x):
        coords = x.indices.long()
        features = x.features
        if not len(coords):
            return x.replace_feature(features.new_empty((0, self.out_channels)))
        a, b, c = (int(extent) + 3 for extent in x.spatial_shape)
        batch, i, j, k = coords.unbind(dim=1)
        keys = ((batch * a + i) * b + j) * c + k
        ordered, order = keys.sort()
        axis = torch.arange(-1, 2, device=coords.device)
        shifts = (axis[:, None, None] * (b * c) + axis[None, :, None] * c + axis).flatten()
        weight = self.weight.flatten(1)
        outputs = []
        for part in keys.split(max(1, (1 << 24) // weight.shape[1])):
            targets = part[:, None] + shifts
            index = torch.searchsorted(ordered, targets).clamp_max_(len(keys) - 1)
            cols = features[order[index]]
            cols.masked_fill_((targets != ordered[index]).unsqueeze(-1), 0.0)
            outputs.append(linear(cols.flatten(1), weight, self.bias))
        return x.replace_feature(torch.cat(outputs))


def ordered_convolutions(inference):
    from spconv.pytorch import SubMConv3d

    for stage in ("slat_generator", "slat_decoder_mesh"):
        model = inference._pipeline.models[stage]
        for module in model.modules():
            layer = getattr(module, "conv", None)
            if (
                isinstance(layer, SubMConv3d)
                and tuple(layer.weight.shape) == (layer.out_channels, 3, 3, 3, layer.in_channels)
                and tuple(layer.dilation) == (1, 1, 1)
                and layer.groups == 1
            ):
                module.conv = SubmanifoldConv3d(layer).eval()
