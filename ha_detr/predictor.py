from pathlib import Path

import cv2
import numpy as np
import torch

from .model import HADetectionModel


def read_image(path):
    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    success, encoded = cv2.imencode(
        path.suffix, image
    )
    if not success:
        raise ValueError(f'Cannot encode image: {path}')

    encoded.tofile(str(path))


class HADetector:
    """Load release weights and predict original-image pixel boxes."""

    def __init__(
        self,
        weights,
        device='auto',
        conf=0.25
    ):
        if device == 'auto':
            device = (
                'cuda:0'
                if torch.cuda.is_available()
                else 'cpu'
            )

        self.device = torch.device(device)
        self.conf = conf

        try:
            checkpoint = torch.load(
                weights,
                map_location='cpu',
                weights_only=True
            )
        except TypeError:
            # Compatibility with PyTorch 1.11.
            checkpoint = torch.load(
                weights,
                map_location='cpu'
            )

        self.names = checkpoint['names']
        self.model = HADetectionModel(
            nc=checkpoint['nc']
        )
        self.model.load_state_dict(
            checkpoint['state_dict'],
            strict=True
        )
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, image):
        """Accept an image path or an HWC BGR image array."""

        if isinstance(image, (str, Path)):
            image = read_image(image)

        height, width = image.shape[:2]

        resized = cv2.resize(
            image,
            (640, 640),
            interpolation=cv2.INTER_LINEAR
        )
        rgb = np.ascontiguousarray(
            resized[:, :, ::-1].transpose(2, 0, 1)
        )

        tensor = (
            torch.from_numpy(rgb)
            .to(self.device)
            .float()
            .unsqueeze(0)
            / 255.0
        )

        predictions = self.model(tensor)[0]

        scores, class_ids = predictions[
            :, 4:
        ].max(-1)

        keep = scores > self.conf
        boxes = predictions[keep, :4]

        centers = boxes[:, :2]
        sizes = boxes[:, 2:]
        boxes = torch.cat((
            centers - sizes / 2,
            centers + sizes / 2
        ), -1)

        boxes *= boxes.new_tensor((
            width, height, width, height
        ))

        return {
            'boxes': boxes.cpu().numpy(),
            'scores': scores[keep].cpu().numpy(),
            'class_ids': class_ids[keep].cpu().numpy(),
        }

    def draw(self, image, result):
        """Return an annotated copy of the input image."""

        if isinstance(image, (str, Path)):
            image = read_image(image)

        canvas = image.copy()
        thickness = max(
            1, round(min(canvas.shape[:2]) / 350)
        )

        for box, score, class_id in zip(
            result['boxes'],
            result['scores'],
            result['class_ids']
        ):
            x1, y1, x2, y2 = np.rint(
                box
            ).astype(int)

            color = (67, 170, 75)

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                color,
                thickness
            )

            label = (
                f'{self.names[int(class_id)]} '
                f'{float(score):.2f}'
            )
            cv2.putText(
                canvas,
                label,
                (max(x1, 0), max(y1 - 6, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                thickness,
                cv2.LINE_AA
            )

        return canvas

    def to_records(self, result):
        """Convert predictions to JSON-compatible records."""

        return [
            {
                'box': box.tolist(),
                'score': float(score),
                'class_id': int(class_id),
                'label': self.names[int(class_id)],
            }
            for box, score, class_id in zip(
                result['boxes'],
                result['scores'],
                result['class_ids']
            )
        ]
