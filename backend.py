# backend.py — Neurax Footprint consolidated backend
# Run: python -m uvicorn backend:app --reload --port 8000

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import os
import glob
import shutil
import tempfile
import io
import httpx
from dotenv import load_dotenv
from PIL import Image
from urllib.parse import quote

# Optional DeepFace — gracefully skip if not installed
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except Exception as e:
    print(f"[warn] DeepFace not available: {e}")
    DEEPFACE_AVAILABLE = False

# ============================================================
# SETUP
# ============================================================
load_dotenv()

app = FastAPI(title="Neurax Footprint API", version="0.3.1-beta")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

KNOWN_FACES_DIR = "known_faces"
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

GOOGLE_KG_API_KEY = os.getenv("GOOGLE_KG_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

# A proper User-Agent is required by Wikimedia's robot policy.
# Format: "AppName/Version (ContactURL or email)"
WIKI_HEADERS = {
    "User-Agent": "NeuraxFootprint/0.3.1 (https://github.com/yourusername/neurax-footprint)",
    "Accept": "application/json",
}

# ============================================================
# HEALTH
# ============================================================
@app.get("/")
def root():
    return {"service": "Neurax Footprint API", "version": "0.3.1-beta", "status": "ok"}

@app.get("/api/health")
def health():
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files.extend(glob.glob(os.path.join(KNOWN_FACES_DIR, ext)))
    return {
        "status": "ok",
        "known_faces_count": len(files),
        "known_faces": [os.path.basename(f) for f in files],
        "deepface_available": DEEPFACE_AVAILABLE,
        "youtube_configured": bool(YOUTUBE_API_KEY),
        "google_kg_configured": bool(GOOGLE_KG_API_KEY),
        "wikipedia_enabled": True,
    }

# ============================================================
# WIKIPEDIA — fixed with User-Agent + origin=*
# ============================================================
@app.get("/api/search-wikipedia/")
async def search_wikipedia(query: str = Query(...), limit: int = 3):
    WIKI_API = "https://en.wikipedia.org/w/api.php"
    try:
        # Step 1: search for matching article titles
        async with httpx.AsyncClient(timeout=15.0, headers=WIKI_HEADERS) as client:
            r = await client.get(WIKI_API, params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "origin": "*",
                "srlimit": limit,
            })
            r.raise_for_status()
            hits = r.json().get("query", {}).get("search", [])

        if not hits:
            return {"success": True, "query": query, "results": [], "note": "No Wikipedia articles matched this query."}

        titles = "|".join(h["title"] for h in hits)

        # Step 2: fetch extracts, thumbnails, and URLs
        async with httpx.AsyncClient(timeout=15.0, headers=WIKI_HEADERS) as client:
            r2 = await client.get(WIKI_API, params={
                "action": "query",
                "prop": "extracts|pageimages|info",
                "exintro": 1,
                "explaintext": 1,
                "piprop": "thumbnail",
                "pithumbsize": 240,
                "inprop": "url",
                "titles": titles,
                "format": "json",
                "origin": "*",
            })
            r2.raise_for_status()
            pages = r2.json().get("query", {}).get("pages", {})

        results = []
        for page in pages.values():
            if "missing" in page:
                continue
            extract = (page.get("extract") or "").strip()
            results.append({
                "title": page.get("title"),
                "extract": extract[:800] + ("…" if len(extract) > 800 else ""),
                "thumbnail": page.get("thumbnail", {}).get("source"),
                "url": page.get("fullurl"),
                "pageid": page.get("pageid"),
            })

        return {"success": True, "query": query, "count": len(results), "results": results}

    except httpx.HTTPStatusError as e:
        return {"error": f"Wikipedia API error: HTTP {e.response.status_code}", "results": []}
    except Exception as e:
        return {"error": f"Wikipedia search failed: {e}", "results": []}

# ============================================================
# YOUTUBE — general search (no channel filter)
# ============================================================
@app.get("/api/search-youtube/")
async def search_youtube(query: str = Query(...), max_results: int = 5):
    if not YOUTUBE_API_KEY:
        return {"error": "YouTube API key not configured. Add YOUTUBE_API_KEY to .env", "results": []}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                "https://www.googleapis.com/youtube/v3/search",
                params={
                    "part": "snippet",
                    "q": query,
                    "maxResults": max_results,
                    "key": YOUTUBE_API_KEY,
                },
            )
            r.raise_for_status()
            data = r.json()

        results = []
        for item in data.get("items", []):
            s = item.get("snippet", {})
            id_obj = item.get("id", {})
            kind = id_obj.get("kind", "")

            if "channelId" in id_obj:
                url = f"https://www.youtube.com/channel/{id_obj['channelId']}"
            elif "videoId" in id_obj:
                url = f"https://www.youtube.com/watch?v={id_obj['videoId']}"
            elif "playlistId" in id_obj:
                url = f"https://www.youtube.com/playlist?list={id_obj['playlistId']}"
            else:
                url = "https://www.youtube.com"

            results.append({
                "name": s.get("title"),
                "description": s.get("description"),
                "thumbnail": s.get("thumbnails", {}).get("default", {}).get("url"),
                "url": url,
                "kind": kind.replace("youtube#", ""),
                "channel": s.get("channelTitle"),
            })

        return {"success": True, "results": results, "platform": "YouTube"}

    except httpx.HTTPStatusError as e:
        return {"error": f"YouTube API error: HTTP {e.response.status_code}", "results": []}
    except Exception as e:
        return {"error": f"YouTube search failed: {e}", "results": []}

# ============================================================
# FACE VERIFICATION (DeepFace + Facenet)
# ============================================================
@app.post("/api/verify-face/")
async def verify_face(file: UploadFile = File(...)):
    if not DEEPFACE_AVAILABLE:
        return {"error": "DeepFace not installed. Run: pip install deepface tensorflow"}

    suffix = os.path.splitext(file.filename or "query.jpg")[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        query_path = tmp.name

    try:
        known_files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            known_files.extend(glob.glob(os.path.join(KNOWN_FACES_DIR, ext)))

        if not known_files:
            return {"error": "No reference faces. Add JPGs to the known_faces/ folder.", "matches": [], "best_match": None}

        results = []
        for known_path in known_files:
            try:
                r = DeepFace.verify(
                    img1_path=query_path,
                    img2_path=known_path,
                    model_name="Facenet",
                    detector_backend="opencv",
                    enforce_detection=False,
                )
                distance = float(r["distance"])
                threshold = float(r["threshold"])
                similarity = max(0.0, (1.0 - distance) * 100.0)
                results.append({
                    "known_face": os.path.basename(known_path),
                    "verified": bool(r["verified"]),
                    "distance": round(distance, 4),
                    "threshold": round(threshold, 4),
                    "similarity": round(similarity, 2),
                    "model": r.get("model", "Facenet"),
                })
            except Exception as e:
                print(f"[skip] {known_path}: {e}")

        results.sort(key=lambda x: x["distance"])
        return {
            "query_face_detected": len(results) > 0,
            "total_references": len(known_files),
            "matches": results,
            "best_match": results[0] if results else None,
        }
    finally:
        try:
            os.unlink(query_path)
        except Exception:
            pass

# ============================================================
# LOCATION PREDICTION (GeoGuessr-55)
# ============================================================
@app.post("/api/predict-location/")
async def predict_location(file: UploadFile = File(...)):
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 10 MB)")

    try:
        img = Image.open(io.BytesIO(contents))
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        img_bytes = buf.getvalue()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    headers = {"Content-Type": "application/json"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                "https://api-inference.huggingface.co/models/prithivMLmods/GeoGuessr-55",
                headers=headers,
                content=img_bytes,
            )
            if resp.status_code == 503:
                return {"error": "Model is loading. Please try again in 20-30 seconds."}
            resp.raise_for_status()
            predictions = resp.json()

        if not isinstance(predictions, list) or not predictions:
            return {"error": "Empty response from model"}

        results = [{"label": p.get("label", "unknown"), "score": round(p.get("score", 0.0) * 100, 2)} for p in predictions[:5]]
        return {"success": True, "top_prediction": results[0] if results else None, "all_predictions": results}

    except httpx.TimeoutException:
        return {"error": "Model timed out."}
    except httpx.HTTPStatusError as e:
        return {"error": f"Model HTTP {e.response.status_code}"}
    except Exception as e:
        return {"error": f"Failed to reach model: {e}"}

# ============================================================
# PERSON DETAILS (Google KG + GitHub)
# ============================================================
@app.get("/api/person-details/")
async def person_details(name: str = Query(..., description="Person name")):
    out = {"name": name, "sources": [], "details": {}}

    if GOOGLE_KG_API_KEY:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                r = await client.get(
                    "https://kgsearch.googleapis.com/v1/entities:search",
                    params={"query": name, "types": "Person", "limit": 5, "key": GOOGLE_KG_API_KEY},
                )
                if r.status_code == 200:
                    people = []
                    for item in r.json().get("itemListElement", []):
                        result = item.get("result", {})
                        if "person" in str(result.get("@type", "")).lower():
                            people.append({
                                "name": result.get("name"),
                                "description": result.get("description"),
                                "image": result.get("image", {}).get("contentUrl"),
                                "url": result.get("detailedDescription", {}).get("url"),
                                "wikidata_id": result.get("@id", ""),
                            })
                    if people:
                        out["sources"].append("Google Knowledge Graph")
                        out["details"]["knowledge_graph"] = people
        except Exception as e:
            print(f"[KG] {e}")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"https://api.github.com/users/{name}")
            if r.status_code == 200:
                g = r.json()
                out["sources"].append("GitHub")
                out["details"]["github"] = {
                    "login": g.get("login"), "name": g.get("name"), "bio": g.get("bio"),
                    "company": g.get("company"), "location": g.get("location"),
                    "blog": g.get("blog"), "avatar": g.get("avatar_url"),
                    "followers": g.get("followers"), "repos": g.get("public_repos"),
                    "url": g.get("html_url"),
                }
    except Exception as e:
        print(f"[GH] {e}")

    if not out["sources"]:
        out["error"] = "No public information found for this name."
    return out

# ============================================================
# SOCIAL DEEP LINKS (Instagram, LinkedIn, Pinterest)
# ============================================================
@app.get("/api/search-instagram/")
async def search_instagram(query: str = Query(...)):
    return {
        "success": True, "platform": "Instagram",
        "note": "Instagram requires authentication for API access. Use the deep-link below.",
        "results": [{
            "name": f'Search "{query}" on Instagram',
            "description": "Opens Instagram search page",
            "url": f"https://www.instagram.com/explore/search/keyword/?q={quote(query)}",
        }],
    }

@app.get("/api/search-linkedin/")
async def search_linkedin(query: str = Query(...)):
    return {
        "success": True, "platform": "LinkedIn",
        "note": "LinkedIn requires authentication for API access. Use the deep-link below.",
        "results": [{
            "name": f'Search "{query}" on LinkedIn',
            "description": "Opens LinkedIn people search",
            "url": f"https://www.linkedin.com/search/results/people/?keywords={quote(query)}",
        }],
    }

@app.get("/api/search-pinterest/")
async def search_pinterest(query: str = Query(...)):
    return {
        "success": True, "platform": "Pinterest",
        "note": "Pinterest requires OAuth for API access. Use the deep-link below.",
        "results": [{
            "name": f'Search "{query}" on Pinterest',
            "description": "Opens Pinterest search page",
            "url": f"https://www.pinterest.com/search/pins/?q={quote(query)}",
        }],
    }