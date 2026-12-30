<h1 align="center">Invoice Extract Showcase</h1>
<p align="center"><strong>Recognize. Extract. Compare.</strong></p>
<p align="center">CPU-based OCR demo for structured invoice and receipt fields, using entirely fictional documents.</p>
<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Tesseract" src="https://img.shields.io/badge/Tesseract-OCR-334155?style=flat-square">
  <img alt="Scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white">
  <img alt="MIT licensed code" src="https://img.shields.io/badge/Code-MIT-0F766E?style=flat-square">
</p>

**Project owner and maintainer:** Nikhil Susheel Mathew · [GitHub](https://github.com/NikzHangsOut)

> AI-assisted development under the project owner’s direction. Initial implementation generated with AI and subsequently reviewed, sanitised and validated for this showcase. This public-ready snapshot is a reduced synthetic demonstration, not the original research benchmark or a production accounting system.

## At a glance

| Pipeline | How it works |
| --- | --- |
| OCR + rules | Tesseract word recognition followed by regular expression and layout heuristics |
| OCR + gradient boosting | OCR token positions and lexical cues, weak labels and a small scikit-learn classifier trained in memory |

Supported demonstration fields: subtotal, tax, total and date. The pipelines also retain general vendor, line-item and invoice-related extraction heuristics; those are not validated here.

```mermaid
flowchart LR
    A[Generated fictional document] --> B[Tesseract OCR]
    B --> C[Rules and layout]
    B --> D[Gradient boosting]
    C --> E[Compare fields]
    D --> E
    E --> F[Local demonstration]
```

## Run locally

Install Python 3.11+ and Tesseract OCR with English language data from the operating system package manager. For example, on Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-eng`. On macOS: `brew install tesseract`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[demo,test]'
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m invoice_bench.showcase
python -m pytest -q
streamlit run demo/app.py --server.address 127.0.0.1
```

The CLI generates four training and two held-out synthetic documents in memory and compares both pipelines. The Streamlit demonstration offers the two held-out fictional examples without upload controls. No API key, external dataset download, model checkpoint or document storage is required.

## Repository map

```
src/invoice_bench/ocr.py             Word tokens and layout metadata
src/invoice_bench/pipelines/        OCR rules and gradient boosting
src/invoice_bench/synthetic.py       Fresh fictional fixtures
src/invoice_bench/showcase.py        Local CLI comparison
src/invoice_bench/metrics/          Demonstration evaluation helpers
demo/app.py                        Local Streamlit view
tests/                             Synthetic-only tests
```

## Limits and privacy

- Two small, artificial evaluation documents do not establish real-world accuracy or performance.
- The learned pipeline trains only on fictional samples; there is no pretrained model in this snapshot.
- Numeric and date matching, OCR and layout heuristics can make errors. Review outputs manually. The flattened parse similarity helper is not a standard published tree-edit-distance metric.
- This snapshot omits all historical receipts, private research notes, per-document results, trained weights, model checkpoints and unpublished paper materials. No original dataset assets or screenshots are included. The Donut path and dataset loaders are deliberately excluded.
- The demonstration has no document upload or persistence feature. Do not adapt it to real invoices without assessing security and privacy requirements.

MIT code license: see [LICENSE](LICENSE). The workflow uses external free/open-source runtime packages, not bundled copies of their datasets, images or model weights.
