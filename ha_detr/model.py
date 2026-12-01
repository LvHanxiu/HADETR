from torch import nn

from .layers import (
    BasicBlock_Faster_Block_Rep,
    Blocks,
    Concat,
    Conv,
    ConvNormLayer,
    GetIndexOutput,
    RepC3,
)
from .context import (
    CDF,
    AFFB,
    PCE,
    AACM,
    HMDFET,
)
from .decoder import RTDETRDecoder


class HADetectionModel(nn.Module):
    """HA-DETR architecture for 640 x 640 RGB inputs."""

    def __init__(self, nc=1):
        super().__init__()
        self.nc = nc

        self.model = nn.ModuleList([
            ConvNormLayer(
                3, 32, 3, 2, None, False, 'relu'
            ),
            ConvNormLayer(
                32, 32, 3, 1, None, False, 'relu'
            ),
            ConvNormLayer(
                32, 64, 3, 1, None, False, 'relu'
            ),
            nn.MaxPool2d(3, 2, 1),

            Blocks(
                64, 64,
                BasicBlock_Faster_Block_Rep,
                2, 2, 'relu'
            ),
            Blocks(
                64, 128,
                BasicBlock_Faster_Block_Rep,
                2, 3, 'relu'
            ),
            Blocks(
                128, 256,
                BasicBlock_Faster_Block_Rep,
                2, 4, 'relu'
            ),
            Blocks(
                256, 512,
                BasicBlock_Faster_Block_Rep,
                2, 5, 'relu'
            ),

            Conv(
                512, 256, 1, 1,
                None, 1, 1, False
            ),
            TransformerEncoderLayer_Pola_SEFN_Mona(
                256, 1024, 8
            ),
            Conv(256, 256, 1, 1),

            PyramidContextExtraction([128, 256, 256]),
            GetIndexOutput(0),
            GetIndexOutput(1),
            GetIndexOutput(2),

            RCM(256),
            FuseBlockMulti(256),

            RCM(256),
            DynamicInterpolationFusion([256, 256]),
            FuseBlockMulti(256),

            RCM(128),
            DynamicInterpolationFusion([128, 256]),
            FuseBlockMulti(128),

            Conv(128, 256, 3, 2),
            Concat(1),
            RepC3(512, 256, 3, 0.5),

            Conv(256, 256, 3, 2),
            Concat(1),
            RepC3(512, 256, 3, 0.5),

            RTDETRDecoder(
                nc, [128, 256, 256],
                256, 300, 4, 8, 3
            ),
        ])

        self.sources = (
            -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1,
            (5, 6, 10),
            11, 11, 11,
            10,
            (-1, 14),
            6,
            (-1, 16),
            (-1, 13),
            5,
            (-1, 19),
            (-1, 12),
            -1,
            (-1, 19),
            -1,
            -1,
            (-1, 16),
            -1,
            (22, 25, 28),
        )

        self.save = {
            j
            for f in self.sources
            for j in (
                f if isinstance(f, tuple) else (f,)
            )
            if j != -1
        }

        # Match original model initialization settings.
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = 1e-3
                module.momentum = 0.03
            elif isinstance(
                module,
                (
                    nn.Hardswish,
                    nn.LeakyReLU,
                    nn.ReLU,
                    nn.ReLU6,
                    nn.SiLU,
                )
            ):
                module.inplace = True

        self.eval()

    def forward(self, x):
        outputs = []

        for i, (module, source) in enumerate(
            zip(self.model, self.sources)
        ):
            if isinstance(source, tuple):
                x = [
                    x if j == -1 else outputs[j]
                    for j in source
                ]
            elif source != -1:
                x = outputs[source]

            x = module(x)
            outputs.append(
                x if i in self.save else None
            )

        return x
