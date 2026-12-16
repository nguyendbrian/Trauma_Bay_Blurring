# Contains
This repository contains both the blurring script for video deidentification (more details below) and the data generated from the videos (Pyschosocial_Communication_raw_Coding.xlsx).

# Video Face Anonymization

A short Python script that anonymizes people in video recordings by detecting
faces with [RetinaFace](https://github.com/serengil/retinaface) and pixelating
them, while keeping the original audio. Used to de-identify participant footage
prior to analysis and sharing.

## Requirements

- Python 3.8+
- FFmpeg (on your `PATH`)
- Packages: `pip install opencv-python retina-face moviepy`
- Videos of interest should be named numerically (i.e., "1.mp4", "2.mp4", etc.)

## Usage

Set the input folder in the script:

```python
folder_path = "/path/to/your/videos"
```

Then run it:

```bash
python anonymize.py
```

The folder should contain videos named `1.mp4`–`9.mp4`; each produces a
pixelated copy `N_blur.mp4`. To process a single file:

```python
from anonymize import blur
blur("input.mp4", "output_blur.mp4")
```

Faces are detected every 3rd frame (`frame_count % 3`) and pixelated to a `6x6`
mosaic — adjust either value to trade speed for accuracy or strength.

## Note

Only faces are obscured. Other identifying features (tattoos, badges, clothing,
background, audio) are not removed, and heavily occluded, profile, or fast-moving
faces may be missed — review output before sharing sensitive data.

## License

Add a license (e.g. MIT) so the code can be reused.
