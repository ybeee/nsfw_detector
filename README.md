# NSFW Detector

Classifies an image as NSFW (adult content) or safe, using the [Open NSFW](https://github.com/bhky/opennsfw2) ResNet model re-implemented in `tf.keras`.
It ships as a container image for **AWS Lambda**, but the model is a plain Python class you can use anywhere.

> 한국어 요약: 유해(선정적) 이미지를 검출하는 프로젝트입니다. 실사용 원본 모델과 애니메이션 이미지로 추가 학습한 모델 두 가지를 제공하고, Docker 이미지로 AWS Lambda(ECR)에 바로 올릴 수 있습니다.

```python
from PIL import Image
from nsfw_model import NsfwModel

model = NsfwModel("open_nsfw_weights.h5")
model.inference(Image.open("photo.jpg"))
# {'type': 0, 'confidence': 0.0123}   type 1 = NSFW, 0 = safe
```

## Models

The weights are not stored in this repo. Download the one you need and put it in the project root with the file name shown.

| Model | Detects | File name |
| ----- | ------- | --------- |
| [Original open_nsfw](https://drive.google.com/file/d/1PXtPzLN3EVFHZTmMHfy0KeaNjWK7ZP2r/view?usp=share_link) | Photos | `open_nsfw_weights.h5` |
| [Fine-tuned on animation](https://drive.google.com/file/d/1YXSt7OxUqJG9uBmhLrM2eO3WZk32Ubuy/view?usp=share_link) | Photos and anime or illustration images | `open_nsfw_weights_v_1.0.0.h5` |

Both share the same architecture, so switching is just a different `weights_path`.

## Quick start

### Run locally

Requires Python 3.9 to 3.11.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
NSFW_WEIGHTS_PATH=./open_nsfw_weights.h5 python app.py path/to/image.jpg
# or a URL
NSFW_WEIGHTS_PATH=./open_nsfw_weights.h5 python app.py https://example.com/image.jpg
```

### Run the Lambda container locally

The AWS base image includes the Lambda Runtime Interface Emulator, so you can call the function over HTTP.

```bash
docker build -t nsfw-detector .
docker run --rm -p 9000:8080 nsfw-detector

curl -s localhost:9000/2015-03-31/functions/function/invocations \
  -d '{"url": "https://example.com/image.jpg"}'
```

### Deploy to AWS Lambda

Push the image to Amazon ECR and create a Lambda function from it ("Container image"). Give the function enough memory for TensorFlow (2 GB is a reasonable start) and a timeout long enough for cold starts.

## Lambda event and response

Send exactly one of these:

| Field | Example | Meaning |
| ----- | ------- | ------- |
| `url` | `{"url": "https://…/a.png"}` | Image fetched over HTTP(S), 10 second timeout |
| `imageData` | `{"imageData": "iVBORw0…"}` | Base64-encoded image bytes |
| `warmup` | `{"warmup": true}` | Keep-warm ping, returns `"warm up"` without inference |

Response:

```json
{"type": 1, "confidence": 0.97}
```

`confidence` is the model's NSFW probability (0 to 1). `type` is `1` when it is above the threshold, otherwise `0`.

## Configuration

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `NSFW_WEIGHTS_PATH` | `/var/task/open_nsfw_weights.h5` | Weights file to load. Use `/var/task/open_nsfw_weights_v_1.0.0.h5` in Lambda for the animation model. |
| `NSFW_THRESHOLD` | `0.9` | Confidence above which an image counts as NSFW. Lower it to catch more, at the cost of more false positives. |

## How it works

1. The image is converted to RGB, resized to 256×256, JPEG re-encoded, then center-cropped to 224×224, the same preprocessing the original Caffe model was trained with.
2. Channels are flipped to BGR and the VGG mean `[104, 117, 123]` is subtracted.
3. A ResNet-50-style network outputs `[safe, nsfw]` probabilities. The NSFW probability is compared with the threshold.

## Project layout

```
.
├── app.py           # Lambda handler + local CLI (python app.py <image>)
├── nsfw_model.py    # Network definition, preprocessing and inference
├── requirements.txt
└── Dockerfile       # AWS Lambda Python 3.11 base image
```

## Credits

Model architecture and original weights: [bhky/opennsfw2](https://github.com/bhky/opennsfw2), based on Yahoo's [open_nsfw](https://github.com/yahoo/open_nsfw).
