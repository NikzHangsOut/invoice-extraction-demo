"""Run two reviewed CPU pipelines on a small fictional holdout; no files or model downloads."""

from __future__ import annotations

import json

from invoice_bench.metrics import field_level_f1
from invoice_bench.pipelines import OCRGBMPipeline, OCRRulesPipeline
from invoice_bench.synthetic import holdout_cases, training_cases

def train_synthetic_gbm() -> OCRGBMPipeline:
    pairs = training_cases()
    return OCRGBMPipeline().fit(
        [img for img, _ in pairs], [gold for _, gold in pairs],
        n_estimators=20, max_depth=2,
    )

def run_demo() -> list[dict]:
    pipes = [OCRRulesPipeline(), train_synthetic_gbm()]
    results = []
    fields = ["total", "subtotal", "tax", "date"]
    for image, gold in holdout_cases():
        for pipe in pipes:
            out, elapsed = pipe.extract_timed(image)
            predicted = {field: out.get(field, "") for field in fields}
            scores = field_level_f1(gold, predicted, fields=fields)
            results.append({"pipeline": pipe.name, "expected": {field: gold[field] for field in fields},
                            "predicted": predicted, "field_f1": scores["f1"],
                            "elapsed_ms_local": round(elapsed, 2)})
    return results

def main() -> None:
    print(json.dumps({"scope": "tiny in-memory synthetic demonstration, not a research result",
                      "runs": run_demo()}, indent=2))

if __name__ == "__main__":
    main()
