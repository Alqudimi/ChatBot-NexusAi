# Project documentation

## Architecture

`main.py` creates a FastAPI application, configures permissive development CORS, initializes Google Gemini through `GEMINI_API_KEY`, and creates the runtime `audio_files/` directory. Pydantic models define text-to-speech and health responses. gTTS is used for speech generation and Uvicorn serves the API.

## Configuration

The required secret is `GEMINI_API_KEY`. The code also defines a maximum text length and supported language settings. Move these values to environment configuration when deploying multiple environments.

## Runtime flow

A request enters through a FastAPI route, is validated by a Pydantic model, optionally invokes Gemini or gTTS, writes generated audio to the runtime directory, and returns a JSON or file response. Add authentication and per-user quotas before exposing the service publicly.

## Safety and operations

Restrict CORS, validate uploaded files, limit generated audio retention, handle provider failures, and monitor API usage. Never log API keys or untrusted prompt contents without a clear privacy policy.
