# Techno Language-Learning Assistant

A FastAPI-based assistant for teaching English to Arabic-speaking learners. The project combines a web API, Google Gemini integration, text-to-speech generation with gTTS, audio-file management, and static HTML interfaces.

## Features

The service exposes conversational and health-oriented API functionality, supports text-to-speech requests, stores generated audio under `audio_files/`, and serves browser-facing pages. The application prompt and interface are designed around beginner-friendly English instruction.

## Requirements

Python 3.9 or newer is recommended. Install dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Create a `.env` file containing a valid Gemini API key:

```dotenv
GEMINI_API_KEY=replace-with-your-key
```

The API key is required by the Gemini client initialization in `main.py`. Never commit this file or expose the key in frontend code.

## Run the API

```bash
uvicorn main:app --reload
```

The FastAPI documentation is normally available at `/docs` and `/redoc` while the development server is running. The static pages are `index.html` and `text-to-speec.html`.

## Project layout

| Path | Responsibility |
| --- | --- |
| `main.py` | FastAPI application, models, routes, Gemini configuration, and audio handling |
| `index.html` | Main browser interface |
| `text-to-speec.html` | Text-to-speech interface |
| `audio_files/` | Runtime output directory created by the application |
| `requirements.txt` | Python dependencies |

## Operational notes

The application currently enables permissive CORS and creates runtime audio files locally. Review CORS origins, file retention, request limits, and authentication before deploying it to an untrusted network.
