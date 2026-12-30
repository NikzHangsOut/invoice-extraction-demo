import numpy as np
from PIL import Image, ImageDraw

from invoice_bench.ocr import OCRToken
from invoice_bench.pipelines.ocr_gbm import OCRGBMPipeline, token_features


def test_token_features_shape():
    tok = OCRToken("Total", 10, 10, 40, 12, 90.0, 1, 1)
    feats = token_features(tok, 0, [tok], 200, 200)
    assert feats.shape[0] >= 20
    assert feats.dtype == np.float32


def test_gbm_fit_predict_tiny():
    imgs = []
    golds = []
    for total in ("9.99", "12.50", "4.00"):
        img = Image.new("RGB", (300, 200), "white")
        d = ImageDraw.Draw(img)
        d.text((10, 10), "DEMO", fill="black")
        d.text((10, 80), f"Total {total}", fill="black")
        imgs.append(img)
        golds.append({"total": total, "vendor": "DEMO"})
    pipe = OCRGBMPipeline()
    pipe.fit(imgs, golds, n_estimators=10, max_depth=2)
    out = pipe.extract(imgs[0])
    assert "parse" in out
