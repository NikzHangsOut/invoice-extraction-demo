"""Local UI; only freshly generated fictional inputs, never uploads."""

from __future__ import annotations

import streamlit as st

from invoice_bench.metrics import field_level_f1
from invoice_bench.pipelines import OCRRulesPipeline
from invoice_bench.showcase import train_synthetic_gbm
from invoice_bench.synthetic import holdout_cases

st.set_page_config(page_title="Invoice Extract Showcase", layout="wide")
st.title("Invoice Extract Showcase")
st.caption("CPU-only OCR pipeline comparison · fictional fixtures only")
st.info("No real invoices, user uploads, model downloads or persisted document data.")

choice = st.radio("Fictional document", ["Invoice", "Receipt"], horizontal=True)
image, gold = holdout_cases()[0 if choice == "Invoice" else 1]
left, right = st.columns(2)
with left:
    st.image(image, caption="Generated synthetic document", use_container_width=True)
with right:
    fields = ["total", "subtotal", "tax", "date"]
    st.subheader("Expected synthetic fields")
    st.json({field: gold[field] for field in fields})

if st.button("Compare pipelines", type="primary"):
    pipelines = [OCRRulesPipeline(), train_synthetic_gbm()]
    for column, pipe in zip(st.columns(len(pipelines)), pipelines):
        with column:
            st.subheader(pipe.name)
            out, elapsed = pipe.extract_timed(image)
            predictions = {field: out.get(field, "") for field in fields}
            score = field_level_f1(gold, predictions, fields=fields)
            st.json(predictions)
            st.metric("Demonstration field F1", f"{score['f1']:.2f}")
            st.metric("Local elapsed time", f"{elapsed:.1f} ms")
