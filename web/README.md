# RoadInspect web

React + TypeScript inspection workspace.

## Run locally

```powershell
cd web
npm install
Copy-Item .env.example .env
npm run dev
```

The Vite dev server proxies `/api` to `http://127.0.0.1:8000` by default. Set `VITE_API_ORIGIN` in `.env` to use a different API host. For a separately hosted frontend build, set `VITE_API_BASE_URL` to the full API v1 URL, for example `https://api.example.com/api/v1`.

Accepted uploads are JPEG and PNG, up to 20 MB. The review screen uses the API's deterministic demo fixture when **Try a sample** is selected. It is labeled as a fixture and is not model output. The Model results page only renders benchmark values returned by the API; when the report is missing, it explains that evaluation has not run.
