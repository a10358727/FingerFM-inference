"""FingerFM on image files.

  python demo.py compare A.png B.png --encoder WEIGHTS --identity-head head.pt    similarity of two prints (cosine, -1 to 1)
  python demo.py attack  A.png       --encoder WEIGHTS --pad-head pad.pt          attack score (0 bona fide, 1 attack)
  python demo.py compare examples/print_a.png examples/print_b.png --encoder random          tries the code without any weights
"""
import argparse

import torch

from fingerfm import FingerFM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('task', choices=('compare', 'attack'))
    ap.add_argument('images', nargs='+')
    ap.add_argument('--encoder', required=True, help="folder with config.json and model.safetensors, or 'random'")
    ap.add_argument('--identity-head')
    ap.add_argument('--pad-head')
    ap.add_argument('--ppi', type=float, default=500, help='resolution of the images')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    if a.task == 'compare' and len(a.images) != 2:
        ap.error('compare needs two images')
    model = FingerFM(a.encoder, a.identity_head, a.pad_head).to(a.device)
    out = model.read(*a.images, ppi=a.ppi)
    if a.task == 'compare':
        if a.identity_head:
            print(f"similarity {float(out['embedding'][0] @ out['embedding'][1]):.4f}")
        else:
            print(f"similarity of the class tokens (no identity head given) {float(torch.cosine_similarity(*out['cls'][:, None])):.4f}")
    else:
        for name, s in zip(a.images, out['attack'].tolist()):
            print(f'{name}  attack score {s:.4f}')
        if not a.pad_head:
            print('no PAD head given: the head has random weights and the score means nothing')
    if a.encoder == 'random':
        print('random encoder: this run only shows that the code works')


if __name__ == '__main__':
    main()
