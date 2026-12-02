# Validation record

Prepared on 2 December 2026. This records checks actually performed during development, including their limits.

## Answer-handling update on Windows

The application suite passed all 41 tests with the project's existing Python 3.12 environment. The regression tests verify one evidence-first retry after `NOT_FOUND` and a direct quotation when the model provides no answer or invalid citations.

The Windows launcher reused the existing index. In the browser, Llama 3.2 generated a cited answer to “How long does confidentiality continue after the agreement ends?” using the fictional sample agreement. The answer said two years and cited S1 on PDF page 3. During the initial live check, the browser also displayed the same passage under **DIRECT SOURCE QUOTATION** after withholding a reply with no valid citation.

## Automated application checks

Command:

```bash
python -m unittest discover -s tests -v
```

Result: **40 tests passed** on Python 3.12.16 in a Linux build environment. The core dependency versions used are pinned in `requirements-demo.txt`.

The tests cover PDF text extraction, physical page numbers, scanned and password-protected files, overlapping chunks, token limits, vector normalization, cosine ranking, selected-document filtering, transactional writes, duplicate uploads, persistence, deletion, incompatible indexes, request validation, local-origin checks, Ollama HTTP request/response handling, prompt limits, and citation-reference validation.

The generation path uses controlled HTTP responses and the embedding boundary uses deterministic test vectors. These checks exercise the real pipeline code around those boundaries. They do not measure the quality of live MiniLM embeddings or Llama 3.2 answers. Source-ID validation does not prove that a generated claim follows from a cited passage.

## Running demo application

The actual `run.py --demo --no-browser` server was started on a local port and tested over HTTP. Its main page, static assets, health endpoint, API schema, sample ingestion, question answering, passage retrieval, and original-PDF download returned successfully. The sample's missing warranty question returned no matching evidence.

The included retrieval check (`scripts/evaluate.py`) found the expected PDF page among the top three passages for all **7 of 7** sample questions, and ranked it first for **7 of 7**. These are results for the **keyword demo on one fictional PDF**. They are not semantic-model evaluation results, an accuracy benchmark, or evidence of performance on real contracts.

## Interface and artifacts

- JavaScript passed `node --check`.
- HTML IDs, referenced element IDs, and local documentation links were checked.
- Dynamic text is rendered through `textContent`; model output is not interpreted as HTML.
- Windows batch files were checked for CRLF line endings and valid branch labels.
- The three-page sample PDF was rendered and each page visually reviewed.
- Python application and helper files compiled successfully.

## Checks still requiring the target computer

The Windows batch files were not executed on Windows. A browser executable was unavailable for graphical/interaction testing, so the page was not visually reviewed in a running browser.

The build environment did not have Ollama, Llama 3.2 weights, PyTorch, or a downloaded MiniLM model. Normal-mode model loading and real generation must therefore be checked on the computer where those models will run.

To check normal mode:

1. Complete `START_HERE_WINDOWS.md`, open Ollama, and start the normal app.
2. Load the sample. Confirm that the first embedding download finishes and indexing succeeds.
3. Ask when invoices must be paid. Inspect the answer and the source on PDF page 1.
4. Ask about termination notice. Inspect the conditions on PDF page 2.
5. Ask for the warranty period. Check that the answer acknowledges the missing evidence.
6. Run `python scripts/evaluate.py` in the same Python environment to record real semantic retrieval results.

Model quality, speed, and memory usage remain dependent on the target machine and model behavior.
