# Neurax Footprint

**Digital Identity Intelligence System — Neurax Hackathon 3.0 · Domain 3: AI in Cybersecurity**

A browser-native OSINT system that discovers, correlates, and verifies publicly available information about a person from a single input — a name, username, email, phone number, or face photograph — and returns a ranked, evidence-backed profile with a relationship graph.

---

## Table of Contents

1. [Problem Understanding](#1-problem-understanding)
2. [Solution Overview](#2-solution-overview)
3. [Features](#3-features)
4. [Architecture](#4-architecture)
5. [Tech Stack](#5-tech-stack)
6. [Setup & Installation](#6-setup--installation)
7. [Usage](#7-usage)
8. [OSINT Sources](#8-osint-sources)
9. [Confidence Scoring](#9-confidence-scoring)
10. [Themes](#10-themes)
11. [Repository Structure](#11-repository-structure)
12. [Privacy & Responsible Design](#12-privacy--responsible-design)
13. [Limitations & Roadmap](#13-limitations--roadmap)
14. [Credits](#14-credits)
15. [License](#15-license)

---

## 1. Problem Understanding

A person's public digital presence is fragmented across dozens of independent platforms. The same individual may use:

- Different usernames on different sites (`@aayush_ml` on X, `aayush-sharma` on LinkedIn, `aayushsharma` on GitHub)
- Different profile photographs or avatars
- Different name variations (`Aayush Sharma`, `A. Sharma`, `Aayush S.`, `ayush`)
- Aliases, handles, and stage names

Piecing this together manually is slow, error-prone, and unreliable — especially when names are common, usernames differ between platforms, profiles are incomplete, or multiple people share similar identities.

**The core challenge:** build a system that discovers, correlates, and verifies fragmented public information about a person from minimal input, and produces a ranked, evidence-backed dossier — not just a list of links.

**What this is *not*:**
- A reverse-image search tool (though it can use one)
- A generic web scraper
- A people-search aggregator

**What this *is*:** a digital identity intelligence system that resolves ambiguity, cross-references sources, and quantifies confidence in every claim.

---

## 2. Solution Overview

Neurax Footprint is a **two-part system**:

1. **Frontend** (`index.html`) — a single-page application that runs entirely in the browser
2. **Backend** (`backend.py`) — a FastAPI server that handles face verification, geolocation prediction, and person lookups

The frontend:

1. **Accepts any input type** — name, username, email, phone, or face photo (or any combination)
2. **Fans out** across public OSINT sources concurrently
3. **Correlates** results by name similarity, username pattern, and cross-platform signals
4. **Scores** every candidate with a weighted confidence model
5. **Renders** results grouped by platform, with a relationship graph, timeline, and evidence trail

The backend provides:
- **Face verification** using DeepFace + Facenet
- **Location prediction** using GeoGuessr-55 (Hugging Face)
- **Person detail lookup** via Google Knowledge Graph + GitHub

---

## 3. Features

### Search
- ✅ Multi-input: name, username, email, phone, face image, or any combination
- ✅ Live input-type detection with routing hint
- ✅ Drag-and-drop image upload with preview and 10 MB cap
- ✅ Platform restriction chips (9 platforms)
- ✅ Three depth modes: standard, deep sweep, similar names

### Image Intelligence
- ✅ **8 reverse image engines** via form POST — Yandex, Bing Visual, TinEye, SauceNAO, Google Images, Baidu, Sogou, Pinterest
- ✅ **6 deep-link engines** — Lenso.ai, PimEyes, FaceCheck.id, Search4Faces, Repost Sleuth, Root About, Geospy, Picarta
- ✅ **DeepFace** face verification against local reference faces
- ✅ **GeoGuessr-55** location prediction (country-level)

### Results
- ✅ Per-platform sections (Instagram grouped separately from GitHub)
- ✅ Confidence-scored findings with visual badges
- ✅ 7-signal confidence breakdown (username, email, phone, name, bio, face, timeline)
- ✅ Similar-names panel with reason for each match
- ✅ Relationship graph (interactive vis-network)
- ✅ Timeline with confidence colour-coding
- ✅ Evidence trail (source URL, method, timestamp)

### Experience
- ✅ **14 theme presets** (8 light, 6 dark)
- ✅ **Custom theme builder** with live colour mixing
- ✅ Theme persistence via localStorage
- ✅ Search history sidebar (last 40 searches)

---

## 4. Architecture



---

## 5. Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Markup** | HTML5 | Single-file frontend |
| **Styling** | Vanilla CSS with custom properties | 14 themes via CSS variables |
| **Logic** | Vanilla JavaScript (ES5 syntax) | No framework, no bundler |
| **Graph** | [vis-network](https://visjs.github.io/vis-network/) | Relationship graph |
| **Backend** | FastAPI + Uvicorn | Async Python API |
| **Face AI** | DeepFace + TensorFlow + Facenet | Face verification |
| **Location** | GeoGuessr-55 (Hugging Face) | Country prediction |
| **Person** | Google Knowledge Graph API | Structured info |
| **HTTP** | httpx | Async HTTP client |
| **Images** | Pillow | Image processing |

---

## 6. Setup & Installation

### Prerequisites

- **Python 3.12** (NOT 3.13 or 3.14 — TensorFlow doesn't support them yet)
  - Download: https://www.python.org/downloads/release/python-31210/
  - ⚠️ During installation, check **"Add python.exe to PATH"**
- Modern browser (Chrome, Firefox, Edge, Safari)

### Step 1 — Clone or create the project folder

### Step 2 — Create a Python 3.12 virtual environment

Open CMD in the project folder:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate