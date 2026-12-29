# FingerFM: inference

Minimal inference code for the paper *FingerFM: A Shared Foundation Encoder for Fingerprint Recognition and Cross-Sensor Presentation Attack Detection* by Mao-Hsiu Hsu and Ying-Hong Shi.

FingerFM is a DINOv3 ViT-S/16 adapted with identity labels. One forward pass gives

- an **embedding** for recognition (class token after the last block, two prints are compared by the cosine), and
- an **attack score** for presentation attack detection (mean and standard deviation of the foreground patch tokens after block 6, read by a small head).

## Run

Install PyTorch for your system first, then

```bash
pip install -r requirements.txt
python -m pytest -q
python demo.py compare examples/print_a.png examples/print_b.png --encoder random
```

The last line runs the whole path with random weights, to check the installation. With weights:

```bash
python demo.py compare A.png B.png --encoder WEIGHTS --identity-head head.pt
python demo.py attack  A.png       --encoder WEIGHTS --pad-head pad.pt
```

`WEIGHTS` is a folder in the format of `transformers` (`config.json`, `model.safetensors`). The identity-adapted FingerFM weights are not part of this repository. The official DINOv3 ViT-S/16 works as well; it is the unadapted baseline of the paper. A head belongs to the encoder it was trained on, so heads must not be exchanged between the two. `head.pt` and `pad.pt` are state dicts of `IdentityHead` and `PADHead` in `fingerfm.py`. Use `--ppi` if an image does not have 500 ppi.

From Python:

```python
from fingerfm import FingerFM
model = FingerFM('WEIGHTS', identity_head='head.pt', pad_head='pad.pt')
out = model.read('A.png', 'B.png')        # 'cls', 'descriptor', 'embedding', 'attack'
```

## Attack score and threshold

The PAD head returns a sigmoid score in [0, 1]. Higher scores indicate stronger evidence of an attack. The thresholds of the paper were calibrated on the output before the sigmoid. If a threshold is supplied in logit units, convert it with the sigmoid function before comparing it with this output; a presentation is called an attack if its score is at least the threshold. No deployment threshold is included.

## What is included

| File | Content |
|---|---|
| `fingerfm.py` | image to 500 ppi, crop around the print, foreground mask, encoder, both readouts |
| `demo.py` | command line |
| `test_fingerfm.py` | tests on synthetic images, CPU |
| `examples/` | two views of one **synthetic** print made from formulas; no real fingerprint |

This repository covers inference only. Training and evaluation code, data, model weights, trained heads and calibrated thresholds are not included, so the results of the paper cannot be reproduced from it alone. The training is described in the paper and its supplement. DINOv3 has to be requested from Meta under its own license.

This is research code and no product for access control. An attack score needs a threshold that suits the capture device.

## License

Apache License 2.0 for the code. Pretrained weights and data sets keep their own licenses.
