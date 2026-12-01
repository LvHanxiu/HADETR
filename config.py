"""Default options for HA-DETR inference."""

WEIGHTS = 'weights/ha-detr.pt'

# Image, image directory, or video.
SOURCE = 'demo.jpg'

OUTPUT = 'outputs'

# 'auto', 'cpu', 'cuda:0', ...
DEVICE = 'auto'

CONFIDENCE = 0.25
