"""Albumentations presets for tools/train.py, added on top of the Ultralytics defaults."""


def defaults(A) -> list:
    return [
        A.Blur(p=0.01),
        A.MedianBlur(p=0.01),
        A.ToGray(p=0.01),
        A.CLAHE(p=0.01),
        A.RandomBrightnessContrast(p=0.0),
        A.RandomGamma(p=0.0),
        A.ImageCompression(quality_range=(75, 100), p=0.0),
    ]


def video(A) -> list:
    return defaults(A) + [
        A.MotionBlur(blur_limit=(3, 9), p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.ImageCompression(quality_range=(30, 80), p=0.4),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
        A.Downscale(scale_range=(0.5, 0.9), p=0.2),
    ]


PRESETS = {"video": video}


def build(name: str) -> list:
    import albumentations as A
    return PRESETS[name](A)
