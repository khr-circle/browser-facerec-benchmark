"""Rebuild the 26 test photographs of the phone benchmark page (version 2.0) from your own copy of WIDER FACE.

The photographs are not redistributed (WIDER FACE is licensed CC BY-NC-ND 4.0). Download the WIDER FACE validation
set from the dataset's site (http://shuoyang1213.me/WIDERFACE/), then run

    python prepare_wider_photos.py <path to WIDER_val/images> <output folder>

and copy the output files into the page's photos/ folder. With Pillow 13 the script reproduces the files used in
December 2026 byte for byte; it checks each against the SHA-256 in wider_photos.tsv and reports any difference
(another Pillow or libjpeg version can change the bytes slightly, but not the size or quality settings).

How the files were made:
  p01-p24, p_sustained: resized so the long side is 640 px (Lanczos), saved as JPEG quality 90, then decoded and
                        saved again at quality 90 (the files went through an intermediate 640-px pool).
  camera_12mp:          resized to width 4032 (Lanczos, 4032 x 3201), centre-cropped to 4032 x 3024 (rows 88-3111),
                        saved as JPEG quality 92: a 12-megapixel file for the decoding test.
"""
import csv, hashlib, io, os, sys
from PIL import Image

def jpeg(im, q):
    b = io.BytesIO(); im.save(b, 'JPEG', quality=q); return b.getvalue()

def small(src):
    im = Image.open(src).convert('RGB'); w, h = im.size; s = 640 / max(w, h)
    r = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return jpeg(Image.open(io.BytesIO(jpeg(r, 90))).convert('RGB'), 90)

def big(src):
    im = Image.open(src).convert('RGB'); w, h = im.size
    u = im.resize((4032, round(h * 4032 / w)), Image.LANCZOS); top = (u.size[1] - 3024) // 2
    return jpeg(u.crop((0, top, 4032, top + 3024)), 92)

def main(wider_images, out):
    os.makedirs(out, exist_ok=True); bad = 0
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wider_photos.tsv')), delimiter='\t'))
    for r in rows:
        data = (big if r['file'] == 'camera_12mp.jpg' else small)(os.path.join(wider_images, r['wider_val_image']))
        open(os.path.join(out, r['file']), 'wb').write(data)
        same = hashlib.sha256(data).hexdigest() == r['sha256']; bad += not same
        print(f"{r['file']:16s} {'identical' if same else 'DIFFERS from the December 2026 file'}")
    print(f'{len(rows) - bad} of {len(rows)} files identical to those used in December 2026')

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
