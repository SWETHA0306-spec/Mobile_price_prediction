# LangChain Document Ingestion

This project loads documents, splits them into chunks, creates OpenAI embeddings,
and stores the vectors in a local Chroma database.

## Setup

```powershell
pip install -r requirements.txt
copy .env.example .env
```

If pip is configured with `PIP_NO_INDEX=1`, use:

```powershell
pip install --isolated --index-url https://pypi.org/simple -r requirements.txt
```

Add your OpenAI API key to `.env`:

```text
OPENAI_API_KEY=your_key_here
```

## Add Documents

Put your source files in the `documents` folder. Supported formats:

- `.txt`
- `.md`
- `.csv`
- `.pdf`

## Run

```powershell
python ingest.py
```

By default, embeddings are stored in `chroma_db`.

You can customize paths and chunk settings:

```powershell
python ingest.py --documents-dir documents --persist-dir chroma_db --chunk-size 1000 --chunk-overlap 200
```
