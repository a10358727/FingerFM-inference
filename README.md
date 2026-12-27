# FingerFM: inference

Minimal inference code for the paper *Identity Adaptation for Recognition, Source Diversity for Presentation Attack Detection: Foundation Models for Fingerprints* by Mao-Hsiu Hsu and Ying-Hong Shi.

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

`WEIGHTS` is a folder in the format of `transformers` (`config.json`, `model.safetensors`). The official DINOv3 ViT-S/16 works as well; it is the frozen encoder of the paper. `head.pt` and `pad.pt` are state dicts of `IdentityHead` and `PADHead` in `fingerfm.py`. Use `--ppi` if an image does not have 500 ppi.

From Python:

```python
from fingerfm import FingerFM
model = FingerFM('WEIGHTS', identity_head='head.pt', pad_head='pad.pt')
out = model.read('A.png', 'B.png')        # 'cls', 'descriptor', 'embedding', 'attack'
```

## What is included

| File | Content |
|---|---|
| `fingerfm.py` | image to 500 ppi, crop around the print, foreground mask, encoder, both readouts |
| `demo.py` | command line |
| `test_fingerfm.py` | tests on synthetic images, CPU |
| `examples/` | two views of one **synthetic** print made from formulas; no real fingerprint |

Training code, data and model weights are not included. The training is described in the paper and its supplement. DINOv3 has to be requested from Meta under its own license.

This is research code and no product for access control. An attack score needs a threshold that suits the capture device.

## License

Apache License 2.0 for the code. Pretrained weights and data sets keep their own licenses.
