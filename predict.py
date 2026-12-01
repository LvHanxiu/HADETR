import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import config
from ha_detr.predictor import (
    HADetector,
    read_image,
    write_image,
)


IMAGE_SUFFIXES = {
    '.jpg', '.jpeg', '.png', '.bmp',
    '.tif', '.tiff', '.webp', '.jfif',
}
VIDEO_SUFFIXES = {
    '.mp4', '.avi', '.mov', '.mkv',
    '.m4v', '.webm', '.mpeg', '.mpg',
}


def predict_image(detector, source, destination):
    image = read_image(source)
    result = detector.predict(image)

    write_image(
        destination.with_name(
            destination.name + '.jpg'
        ),
        detector.draw(image, result)
    )

    record = {
        'source': source.name,
        'width': image.shape[1],
        'height': image.shape[0],
        'detections': detector.to_records(result),
    }

    destination.with_name(
        destination.name + '.json'
    ).write_text(
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2
        ),
        encoding='utf-8'
    )

    print(
        f'{source.name}: '
        f'{len(result["scores"])} detections'
    )


def predict_video(detector, source, destination):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f'Cannot open video: {source}')

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    video_path = destination.with_name(
        destination.name + '.mp4'
    )
    json_path = destination.with_name(
        destination.name + '.jsonl'
    )

    writer = None
    frame_index = 0

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    try:
        with json_path.open(
            'w', encoding='utf-8'
        ) as records:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                if writer is None:
                    size = (
                        frame.shape[1],
                        frame.shape[0]
                    )
                    writer = cv2.VideoWriter(
                        str(video_path),
                        cv2.VideoWriter_fourcc(*'mp4v'),
                        fps,
                        size
                    )
                    if not writer.isOpened():
                        raise ValueError(
                            f'Cannot create video: {video_path}'
                        )

                result = detector.predict(frame)
                writer.write(
                    detector.draw(frame, result)
                )

                record = {
                    'frame': frame_index,
                    'time_seconds': frame_index / fps,
                    'width': frame.shape[1],
                    'height': frame.shape[0],
                    'detections': detector.to_records(result),
                }
                records.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + '\n'
                )
                frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if not frame_index:
        raise ValueError(
            f'No readable frames in video: {source}'
        )

    print(f'{source.name}: {frame_index} frames')


def main():
    root = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument(
        '--weights',
        type=Path,
        default=root / config.WEIGHTS,
        help='Released HA-DETR state-dictionary file'
    )
    parser.add_argument(
        '--source',
        type=Path,
        default=root / config.SOURCE,
        help='Local image, directory or video'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=root / config.OUTPUT
    )
    parser.add_argument(
        '--device',
        default=config.DEVICE,
        help='auto, cpu, cuda:0, ...'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=config.CONFIDENCE
    )
    args = parser.parse_args()

    if not args.source.exists():
        raise FileNotFoundError(args.source)

    is_directory = args.source.is_dir()

    files = (
        sorted(
            path
            for path in args.source.rglob('*')
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_SUFFIXES | VIDEO_SUFFIXES
            )
        )
        if is_directory
        else [args.source]
    )

    if not files:
        raise ValueError(
            f'No supported images or videos in: {args.source}'
        )

    detector = HADetector(
        args.weights,
        device=args.device,
        conf=args.conf
    )

    for source in files:
        relative = (
            source.relative_to(args.source)
            if is_directory
            else Path(source.name)
        )
        destination = args.output / relative
        suffix = source.suffix.lower()

        if suffix in IMAGE_SUFFIXES:
            predict_image(
                detector, source, destination
            )
        elif suffix in VIDEO_SUFFIXES:
            predict_video(
                detector, source, destination
            )
        else:
            raise ValueError(
                f'Unsupported file type: {source.suffix}'
            )

    print(f'Results saved to {args.output}')


if __name__ == '__main__':
    main()
