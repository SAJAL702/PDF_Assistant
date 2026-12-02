# Start here — Windows

This project lets you ask questions about PDFs using the Llama 3.2 model running in Ollama on your own computer.

## 1. Extract the project

Right-click the downloaded ZIP file and choose **Extract All**. Open the extracted `contract-rag-assistant` folder.

You should see files such as `setup_windows.bat`, `start_windows.bat`, `run.py`, and `config.toml` together. Do not run the project from inside the ZIP viewer.

You can put the folder somewhere convenient, for example:

```text
D:\AI_Projects\contract-rag-assistant
```

That is an example folder for this new project. Your earlier work can stay in its own folder.

## 2. Install the Python packages

Double-click **`setup_windows.bat`**.

A terminal window will open. The script finds Python, creates a `.venv` environment inside this project, and installs the required packages. Wait until it says setup completed. The first installation can take several minutes and needs internet access.

Python **3.12** is recommended. Your existing Python 3.12 installation should be suitable. If the script says it cannot find a supported Python version, install Python 3.12 and rerun the script.

You only need to run this setup again if installation failed or the project dependencies change.

## 3. Check Ollama

Open **Ollama** from the Windows Start menu.

Then open a new Command Prompt or PowerShell window and enter:

```powershell
ollama list
```

Look for:

```text
llama3.2:3b
```

You previously used this model. If it still appears in the list, you do not need to download it again. If it is missing, enter:

```powershell
ollama pull llama3.2:3b
```

Wait for the download to finish. This command downloads the local model; it does not require a paid API key.

## 4. Start the app

Return to the project folder and double-click **`start_windows.bat`**.

Keep its terminal window open. Your browser should open the app. If it does not open automatically, paste this address into your browser:

<http://127.0.0.1:8000>

If the app reports that Ollama is unavailable, confirm Ollama is open. The app and Ollama are two separate local processes.

## 5. Try the included sample

In the app, select **Load sample**. The first normal-mode upload may take longer because the embedding model downloads once. Wait for the document to finish indexing.

Ask:

> How much notice is needed to terminate the agreement?

Read the answer, then open its source passage and PDF page. The sample is fictional, so it is safe to experiment with.

Next, try:

> When must invoices be paid?

Then try a question that the sample does not answer:

> What is the warranty period?

For the last question, the app should acknowledge the missing evidence. If it invents an answer, you have found a useful case for improving the prompt or retrieval settings.

## 6. Upload your own PDF

Choose a PDF in the upload area. For this version, use a PDF whose text you can select and copy with your mouse. An image-only scanned document needs OCR first.

After indexing finishes, select the document you want to ask about and enter a complete question. Each question is searched independently.

The sources show the PDF's physical page number. For example, “PDF page 7” means the seventh page in the file, even if the printed page label is different.

## Starting and stopping later

For future sessions:

1. Open Ollama.
2. Double-click `start_windows.bat`.

To stop the app, click its terminal window and press **Ctrl+C**. If Windows asks whether to terminate the batch job, answer **Y**. Closing the browser tab alone does not stop the server.

Your indexed documents are stored locally between sessions.

## Want to try the interface first?

Double-click **`start_demo_windows.bat`**.

This installs the smaller demo dependencies if needed, then starts **demo mode**. It uses keyword search and displays extracted passages. It does not download or run an LLM or embedding model.

The page will show a demo banner. To use real Llama 3.2 answers afterward, stop the demo, run `setup_windows.bat`, and start `start_windows.bat`.

The two modes keep separate document collections. Load the sample or upload your PDFs again when you switch to normal mode.

## If something does not work

| What you see | What to do |
| --- | --- |
| Python is not found | Install Python 3.12, reopen the project folder, and run `setup_windows.bat` again. |
| Package installation failed | Keep the error message, check your internet connection, and rerun `setup_windows.bat`. |
| Ollama is unavailable | Open Ollama from the Start menu. Check that `ollama list` works in a separate terminal. |
| `llama3.2:3b` is missing | Run `ollama pull llama3.2:3b` in a terminal and wait for completion. |
| The first upload is slow | MiniLM may be downloading or loading. Keep the app open and watch its terminal for progress or an error. |
| No readable text was found | Try a PDF with selectable text. Image-only scans are not supported in this version. |
| A page was skipped | That page had no usable extracted text. Open the original PDF and check it. |
| The answer looks wrong | Read the source text. Try a more specific question or use passage search to inspect retrieval directly. |
| Port 8000 is already in use | Stop the other running copy, or run `.venv\Scripts\python.exe run.py --port 8001` from the project folder. |
| A model download fails while offline | Connect to the internet for the initial download. Leave `offline = false` until the model has been cached successfully. |
| The saved index uses different embedding or chunk settings | Stop the app. Either restore the old settings, or change `[storage].directory` in `config.toml` to a fresh folder such as `data-v2`, then restart and upload your PDFs again. The old data folder is preserved. |

If you need help, copy the exact terminal error or send a screenshot showing it. Do not delete your earlier project to troubleshoot this separate starter.

## What has been checked?

The project includes offline automated tests and a model-free demo path. The build environment did not have your Windows Ollama service or a downloaded MiniLM model, so the first live-model check must happen on your computer. The sample questions above are the quickest way to perform that check.

For the architecture, configuration, API, and limitations, open `README.md`.
