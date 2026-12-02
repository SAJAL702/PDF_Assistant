# Learn the project one stage at a time

You can run the complete app first, then study one small part of the pipeline at a time. You do not need to learn every file before asking your first question.

## 1. Separate the LLM from RAG

**Llama 3.2 is the LLM.** It receives text and generates text. Ollama is the local software that loads and runs it.

**RAG is the surrounding process.** It searches your PDF collection, selects relevant passages, and puts those passages into the LLM's input along with your question.

**FastAPI is the communication layer.** It lets the browser ask the Python application to upload a file, search the index, or generate an answer. It does not perform semantic retrieval by itself.

Open `app/service.py` to see how the stages are connected. Read it once for the sequence of actions; come back to details after the next sections.

## 2. Read a PDF page

Open `app/ingest.py`.

The PDF reader extracts text from each page. The app keeps the page number with the extracted text because an answer is more useful when you can check its source.

The relevant number is the page's position in the PDF, starting at 1. A printed label such as “A-12” is part of the document text and may not match that position.

Try uploading a short readable PDF, then compare the displayed source text with the original page. Notice whether tables or columns were extracted in the expected order.

## 3. Split the page into chunks

A long PDF is too large to include in every question. The app divides each page into chunks and retrieves a few relevant chunks later.

Normal mode uses chunks of 200 content tokens with 40-token overlap. For example, the second chunk begins before the first chunk ends. That overlap helps preserve a sentence or clause near a boundary.

The code slices the original text using tokenizer character positions. This retains the capitalization and punctuation in the extracted page text.

The embedding model has a token limit, so chunk size is a model-dependent choice. The [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) reports default truncation after 256 word pieces.

## 4. Convert chunks into embeddings

Open `app/embeddings.py`.

An embedding is a list of numbers that represents a piece of text. In normal mode the project uses MiniLM to create 384-number vectors for chunks and questions. Text with related meaning can produce nearby vectors.

The model runs on the CPU and encodes both sides of the comparison. A question cannot meaningfully be compared with document vectors produced by an unrelated embedding model. The stored vectors and question vectors must also use the same model weights; the project does not pin model names to immutable revisions.

The vectors are normalized so the app can use a dot product as cosine similarity. This is a mathematical ranking signal, not a probability that a passage is correct.

## 5. Store and retrieve the chunks

Open `app/store.py`.

The database keeps the original extracted chunk text, its source document and page, and its embedding. At question time, the app compares the question vector with stored vectors and ranks the results.

This implementation uses SQLite for storage and NumPy for exact vector comparison. You can read the search code directly without setting up a separate database service.

Try passage search in the interface before generating an answer. Ask yourself: “Do these passages actually contain the answer?” If they do not, changing the generation prompt alone will not fix the retrieval problem.

## 6. Give the LLM evidence

Open `app/llm.py` and the answer-generation section of `app/service.py`.

The app sends instructions, the question, and retrieved passages to Ollama's [chat endpoint](https://docs.ollama.com/api/chat). Each passage has a source ID, such as `S1`, for the answer to cite.

The prompt tells the model to use the evidence and acknowledge missing information. The source list remains visible so you can verify the result. The app checks citation IDs against the supplied sources, but this does not establish whether a passage supports each statement in the answer.

Compare a question the sample answers with one it does not answer. This is an early check of whether the system acknowledges missing evidence.

## 7. Understand the browser/API boundary

Open `app/main.py`, then `app/static/app.js`.

When you press a button, the browser sends a request to a FastAPI route. Python carries out the requested work and returns JSON. The browser then displays the result.

For example, `/api/search` retrieves passages, while `/api/ask` also requests generation. This separation helps you inspect retrieval independently of the LLM.

Visit <http://127.0.0.1:8000/docs> while the app is running to try the routes directly.

## 8. Measure an improvement

Before changing a model or adding a framework, write a small set of questions whose answers you can verify in your own documents. Include questions that the documents cannot answer.

For each question, record:

- The expected source document and page.
- Whether the retrieved passages contain the necessary evidence.
- Whether the final answer is correct and supported by its cited passages.
- Whether the app acknowledges missing information.

Then change one setting, such as chunk size or the number of retrieved passages, and repeat the same questions. Compare the results instead of assuming that a larger model or more retrieved text must be better.

Automated tests verify application behavior under controlled inputs. A manually checked question set helps evaluate whether the retrieval and generated answers are useful on your actual documents. Both checks matter for different reasons.
