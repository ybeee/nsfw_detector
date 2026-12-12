"""AWS Lambda handler for the NSFW detector.

Event (one of):
    {"url": "https://example.com/image.jpg"}   image fetched over HTTP(S)
    {"imageData": "<base64-encoded image>"}    any format Pillow can read
    {"warmup": true}                           keep-warm ping, skips inference

Response:
    {"type": 1, "confidence": 0.97}   type 1 = NSFW, 0 = safe

Configuration (environment variables):
    NSFW_WEIGHTS_PATH   path to the .h5 weights (default /var/task/open_nsfw_weights.h5)
    NSFW_THRESHOLD      confidence above which an image counts as NSFW (default 0.9)
"""
import base64
import os
import sys
from io import BytesIO

import requests
from PIL import Image

from nsfw_model import DEFAULT_THRESHOLD, DEFAULT_WEIGHTS_PATH, NsfwModel

REQUEST_TIMEOUT_SECONDS = 10

# Loaded once per Lambda container, so warm invocations skip model setup.
nsfw = NsfwModel(
    weights_path=os.environ.get('NSFW_WEIGHTS_PATH', DEFAULT_WEIGHTS_PATH),
    threshold=float(os.environ.get('NSFW_THRESHOLD', DEFAULT_THRESHOLD)),
)


def read_from_url(url):
    response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert('RGB')


def read_from_b64(b64_str):
    pil_img = Image.open(BytesIO(base64.b64decode(b64_str)))
    return pil_img


def lambda_handler(event, context):
    # Keep-warm request: return early without running the model.
    if event.get('warmup'):
        print("warmup success")
        return 'warm up'

    elif event.get('url'):
        pil_image = read_from_url(event['url'])

    elif event.get('imageData'):  # base64
        pil_image = read_from_b64(event['imageData'])

    else:
        raise ValueError("No Valid Parameter Offered.")

    result = nsfw.inference(pil_image)

    return result


if __name__ == '__main__':
    # Local check: python app.py <image path or URL>
    if len(sys.argv) != 2:
        sys.exit("usage: python app.py <image path or URL>")
    target = sys.argv[1]
    if target.startswith(('http://', 'https://')):
        event = {'url': target}
    else:
        with open(target, 'rb') as f:
            event = {'imageData': base64.b64encode(f.read()).decode()}
    print(lambda_handler(event, context=None))
