# Contract RAG Assistant

A local Python project that answers questions about your PDFs using **Ollama + Llama 3.2**, semantic retrieval, and visible source passages.

Upload a readable PDF, ask a complete question, and inspect the document name, physical PDF page, and extracted text behind the answer. The project includes a browser interface and a FastAPI backend in one process.

**Windows users: begin with [START_HERE_WINDOWS.md](START_HERE_WINDOWS.md).**

## What this project does

- Extracts text from PDF pages and splits it into overlapping chunks.
- Creates local embeddings on the CPU with `sentence-transformers/all-MiniLM-L6-v2`.
- Stores document metadata, chunks, and vectors in SQLite.
- Retrieves relevant chunks using exact cosine similarity with NumPy.
- Sends the question and retrieved evidence to `llama3.2:3b` through local Ollama.
- Shows the generated answer alongside sources with PDF page references.
- Supports retrieval without generation, document selection, duplicate detection, and deletion.
- Includes a fictional agreement and a clearly labeled demo mode.

The LLM is an existing pretrained model. This project builds the application around it; it does not train a new language model from scratch. RAG means **retrieval-augmented generation**: the app retrieves relevant document passages before asking the LLM to answer.

## Local operation and downloads

The app uses a local Ollama model and local embeddings. No paid inference API, application account, or API key is required. Initial installation needs internet access for Python packages and the embedding model; downloading the Ollama model also needs internet if it is not already installed. Model files are not included in the project archive. Your computer still supplies the processing power, storage, and electricity.

The embedding model downloads on its first use. Once the required packages and models are cached, they can run locally. The `offline` setting in `config.toml` can require use of already cached embedding files. Enable that setting only after the model has downloaded successfully.

This is a separate starter project. It does not modify or import another project on your computer. The SQLite vector store is deliberately small and inspectable, so this version does not need Docker or Weaviate.

## Quick start

Use Python **3.12** if possible. The launcher scripts accept Python 3.11–3.13.

### Windows

1. Extract the entire archive into a normal folder.
2. Double-click `setup_windows.bat` and wait for installation to finish.
3. Open Ollama. In a terminal, run `ollama list` and check for `llama3.2:3b`. If missing, run `ollama pull llama3.2:3b`.
4. Double-click `start_windows.bat`.
5. Use the browser page at <http://127.0.0.1:8000>, load the sample, and ask a question.

Leave the app's terminal window open while using the interface. Press **Ctrl+C** in that terminal to stop it. After the initial setup, normally only step 4 is needed.

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama list
python run.py
```

If the model is missing, run `ollama pull llama3.2:3b`. Ollama must be running when the app generates answers. If you manage Ollama through its CLI instead of its desktop app, use `ollama serve` in a separate terminal; an already running Ollama service does not need a second instance.

### Try the interface without models

On Windows, double-click `start_demo_windows.bat`. It creates a virtual environment if needed and installs `requirements-demo.txt`.

On macOS or Linux, create and activate a virtual environment, then run:

```bash
python -m pip install -r requirements-demo.txt
python run.py --demo
```

**Demo mode uses keyword retrieval and deterministic excerpts. No embedding model or LLM runs in demo mode.** It is useful for trying the upload, source display, and document management flow. It does not measure the quality of the real RAG system. Run the full setup before switching from a demo-only installation to normal mode.

Normal mode stores its collection in `local.sqlite3`; demo mode uses a separate `demo.sqlite3` in the configured storage directory. Documents loaded into one mode do not appear in the other mode. Load or upload them again after switching modes.

## Try these questions

Choose **Load sample** to index the included fictional service agreement.

- How much notice is needed to terminate the agreement?
- When must invoices be paid?
- What happens to confidential information after the agreement ends?
- What is the warranty period?

The last question deliberately asks about information absent from the sample. A good result should acknowledge that the evidence does not establish the answer. A retrieved passage alone does not prove that it answers the question, so inspect the sources even when the app produces an answer.

Ask a complete question each time. The interface does not assume that words such as “it” or “that clause” refer to an earlier question.

## How the pipeline works

| Stage | Component | What happens |
| --- | --- | --- |
| Read | `app/ingest.py` | Extract text and preserve the physical PDF page number. |
| Chunk | `app/ingest.py` | Split text into 200-token chunks with 40-token overlap, using character offsets to retain the original text. |
| Embed | `app/embeddings.py` | Convert chunks to normalized vectors using MiniLM on the CPU. |
| Store | `app/store.py` | Save metadata, text, and vectors in a local SQLite database. |
| Retrieve | `app/store.py`, `app/service.py` | Rank chunks by cosine similarity and return relevant evidence. |
| Generate | `app/llm.py`, `app/service.py` | Ask local Llama 3.2 to answer from the retrieved passages and cite source IDs. |
| Present | `app/main.py`, `app/static/` | Serve the API and browser interface. |

MiniLM's model card documents 384-dimensional embeddings and default truncation beyond 256 word pieces. The project's 200-token chunk default leaves room below that embedding limit. The LLM has its own context budget; these are separate limits. See the [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

The SQLite/NumPy implementation performs exact search over the stored vectors. It is appropriate for understanding the pipeline and working with a modest local collection. It is not a managed vector database or a demonstrated large-scale deployment.

## Configuration

Edit `config.toml` while the app is stopped, then restart it.

| Section | Setting | Purpose |
| --- | --- | --- |
| `models` | `chat` | Ollama chat model; defaults to `llama3.2:3b`. |
| `models` | `embedding` | Sentence Transformers model used to encode the documents and questions. |
| `models` | `ollama_url` | Address of the local Ollama service. |
| `models` | `offline` | Require the embedding model to already exist in the local cache. |
| `retrieval` | `chunk_tokens`, `chunk_overlap` | Chunk size and overlap. |
| `retrieval` | `top_k` | Number of candidate passages to return. |
| `retrieval` | `min_similarity` | Minimum retrieval similarity; this is not an answer-confidence percentage. |
| `storage` | `directory` | Location for local indexed data. |
| `limits` | `max_upload_mb`, `max_pages` | PDF upload and page limits. |

The app checks the stored embedding-model name and chunk settings when it starts. If those settings differ from an existing index, startup stops with an explanation. Changing the settings and then trying to remove documents through the interface will not work because the app has not started.

To rebuild safely:

1. Stop the app.
2. In `config.toml`, change `[storage].directory` to a fresh folder, such as `data-v2`.
3. Change the embedding or chunking settings you want to try.
4. Restart the app and upload your PDFs again.

For example, the storage section can become:

```toml
[storage]
directory = "data-v2"
```

The previous data folder remains available, so you can return to it by restoring the matching old settings. Keep a separate copy of your original PDFs.

The model names are not pinned to immutable model revisions. If the weights behind the same embedding-model name change, the name check cannot detect that change. Rebuild into a fresh storage folder after updating those weights as well. Stored vectors and question vectors must come from the same embedding model and weights.

To use another local port:

```bash
python run.py --port 8001
```

To start the server without opening a browser automatically:

```bash
python run.py --no-browser
```

The default server listens on `127.0.0.1` for use on the same computer. It has no user-account or authentication system and is not configured as a public service.

## API

While the app runs, interactive API documentation is available at <http://127.0.0.1:8000/docs>.

| Method and route | Purpose |
| --- | --- |
| `GET /api/health` | App, model, and index status. |
| `GET /api/documents` | List indexed documents. |
| `POST /api/documents` | Upload a PDF using multipart field `file`. |
| `POST /api/demo-document` | Load the bundled fictional agreement. |
| `DELETE /api/documents/{id}` | Remove a document from the app. |
| `GET /api/documents/{id}/file` | Open the stored PDF. |
| `POST /api/search` | Retrieve passages without calling the LLM. |
| `POST /api/ask` | Retrieve passages and generate an answer. |

Example request body for `/api/ask` or `/api/search`:

```json
{
  "question": "When must invoices be paid?",
  "document_ids": null,
  "top_k": 5
}
```

`document_ids: null` searches all indexed documents. A list limits the search to those document IDs; an empty list selects no documents.

## Tests and verification

See [docs/VALIDATION.md](docs/VALIDATION.md) for the completed checks and the checks still needing a Windows computer with the real models.

Run the included automated tests from the project folder:

```bash
python -m unittest discover -s tests -v
```

The tests exercise the application with deterministic data and mocked model boundaries. Demo mode allows local interface and API checks without downloading models. Tests that mock model calls do not establish the quality of live generated answers.

The build environment did not have the user's local Ollama service or a downloaded MiniLM model. A live end-to-end check therefore needs to be completed on the computer running those models: upload the sample in normal mode, ask a question, inspect the answer and cited page, then ask a question the document cannot answer.

With the app running, you can also check whether retrieval finds the expected sample pages:

```bash
python scripts/evaluate.py
```

This command loads the fictional sample into the current index, searches only that sample, and reports expected-page hits. It does not call the LLM or measure generated-answer correctness. The questions and expected PDF pages are in `samples/evaluation_questions.json`. A demo-mode result is a keyword-search check only. To use another port, add `--url http://127.0.0.1:8001`.

The completed sample PDF is included. Rebuilding it with `scripts/make_sample_pdf.py` is optional and requires the extra `reportlab` package; normal app usage does not.

## Practical limits

- PDFs must contain selectable text. This version has no OCR for image-only scans. Empty or unreadable pages may be skipped and reported.
- PDF extraction can scramble tables, columns, and unusual layouts. Page references use physical PDF page positions, starting at 1; they may differ from printed page labels.
- Retrieval can miss relevant evidence or return passages that do not answer a question. Similarity values are ranking signals, not truth probabilities.
- A cited answer can still contain unsupported statements. Source-reference checks validate that citation IDs refer to supplied passages; they do not verify that those passages support each statement. Read the quoted passages and the original PDF before relying on a result.
- The prompt treats document content as evidence rather than app instructions, but a prompt alone cannot guarantee reliable behavior against every adversarial document.
- This starter supports local exploration; production access control, multi-user separation, background jobs, OCR, and measured large-scale retrieval are outside its scope.

The [pypdf extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) explains extraction and OCR limitations in more detail.

## Learn or extend the project

Read [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) for a beginner-friendly route through the code. Useful next steps are expanding the included evaluation set with your own documents, improving handling of tables, and comparing retrieval settings. Establish a measured baseline before adding more frameworks or changing the vector store.

## Official references

- [Ollama chat endpoint](https://docs.ollama.com/api/chat)
- [Ollama installed-model endpoint](https://docs.ollama.com/api/tags)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [pypdf text extraction](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)

The sample agreement is fictional material written for this project. It is included only to test document retrieval.
