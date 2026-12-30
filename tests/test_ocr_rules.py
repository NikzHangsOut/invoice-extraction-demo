from invoice_bench.pipelines import OCRRulesPipeline
from invoice_bench.synthetic import holdout_cases
from invoice_bench.showcase import train_synthetic_gbm, run_demo

def test_rules_extracts_synthetic_holdout_total():
    pipe = OCRRulesPipeline()
    for image, gold in holdout_cases():
        out = pipe.extract(image)
        assert out["total"] == gold["total"]
        assert out["subtotal"] == gold["subtotal"]
        assert out["tax"] == gold["tax"]
        assert out["date"] == gold["date"]

def test_gbm_is_fitted_and_extracts():
    pipe = train_synthetic_gbm()
    assert pipe.model is not None
    image, _ = holdout_cases()[0]
    result = pipe.extract(image)
    assert isinstance(result["parse"], dict)
    assert result["n_tokens"] > 0

def test_demo_comparison():
    results = run_demo()
    assert len(results) == 4
    assert {r["pipeline"] for r in results} == {"ocr_rules", "ocr_gbm"}
    assert all(0 <= r["field_f1"] <= 1 and r["elapsed_ms_local"] > 0 for r in results)
