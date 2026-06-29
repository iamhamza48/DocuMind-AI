# DocuMind AI Frontend

A simple React, Vite, and Tailwind CSS interface for the DocuMind AI backend.

## Run locally

Make sure the FastAPI backend is running at `http://127.0.0.1:8000`, then:

```bash
npm install
npm run dev
```

Open the URL shown by Vite (usually `http://localhost:5173`).

The backend URL is defined once in `src/api/documindApi.js`.

## Backend CORS

The FastAPI backend must allow requests from the Vite origin. Add FastAPI's
`CORSMiddleware` with `http://localhost:5173` and `http://127.0.0.1:5173` as
allowed origins if it is not already configured.
