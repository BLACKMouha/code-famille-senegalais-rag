"""
app.py — Serveur FastAPI pour l'interface web du RAG
=====================================================
Expose deux endpoints :
  GET  /              → interface HTML
  POST /api/query     → réponse JSON complète (non-streaming)
  GET  /api/stream    → réponse en streaming SSE (Server-Sent Events)
  GET  /api/status    → état du pipeline (modèle, nb chunks)

Installation :
    pip install fastapi uvicorn[standard] chromadb sentence-transformers ollama

Lancement :
    uvicorn app:app --reload --port 8080
    # puis ouvrir http://localhost:8080
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import AsyncIterator

import ollama
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

# Import du pipeline existant (même dossier)
from rag_pipeline_free import RAGPipeline, build_prompt, SYSTEM_PROMPT, LIVRES

# ──────────────────────────────────────────────────────────────────────────────
# Initialisation (chargement unique au démarrage du serveur)
# ──────────────────────────────────────────────────────────────────────────────

pipeline = RAGPipeline()
app = FastAPI(title="Code de la Famille — Assistant Juridique", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────────────────────
# Modèles Pydantic
# ──────────────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    livre:    str | None = None
    top_k:    int = 5


# ──────────────────────────────────────────────────────────────────────────────
# API JSON (non-streaming)
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/api/query")
async def api_query(req: QueryRequest):
    response = pipeline.query(
        question=req.question,
        top_k=req.top_k,
        livre=req.livre or None,
        stream=False,
    )
    return {
        "answer": response.answer,
        "latency_ms": response.latency_ms,
        "model": response.model,
        "sources": [
            {
                "article_numero": c.article_numero,
                "article_titre":  c.article_titre,
                "breadcrumb":     c.breadcrumb,
                "content":        c.content,
                "page":           c.page,
                "score":          c.score,
            }
            for c in response.chunks_used
        ],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Streaming SSE
# ──────────────────────────────────────────────────────────────────────────────

async def _stream_rag(question: str, livre: str | None, top_k: int) -> AsyncIterator[str]:
    """
    Génère les événements SSE :
      1. event: sources  → articles récupérés (JSON)
      2. event: token    → chaque token généré par Ollama
      3. event: done     → métriques finales
    """

    def sse(event: str, data: str) -> str:
        # Échapper les sauts de ligne dans data
        data = data.replace("\n", "\\n")
        return f"event: {event}\ndata: {data}\n\n"

    # ── Retrieval (synchrone, rapide) ─────────────────────────────────────────
    chunks = pipeline.retriever.retrieve(
        query=question, top_k=top_k, livre=livre or None
    )

    if not chunks:
        yield sse("error", "Aucun article pertinent trouvé.")
        return

    # Envoyer les sources immédiatement
    sources_payload = json.dumps([
        {
            "article_numero": c.article_numero,
            "article_titre":  c.article_titre,
            "breadcrumb":     c.breadcrumb,
            "content":        c.content,
            "page":           c.page,
            "score":          c.score,
        }
        for c in chunks
    ], ensure_ascii=False)
    yield sse("sources", sources_payload)

    # ── Génération Ollama en streaming ────────────────────────────────────────
    user_prompt = build_prompt(question, chunks)
    t0 = time.time()

    # ollama.chat streaming est synchrone → on le délègue à un thread
    loop = asyncio.get_event_loop()

    def _ollama_stream():
        return ollama.chat(
            model=pipeline.generator._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            stream=True,
        )

    stream_iter = await loop.run_in_executor(None, _ollama_stream)

    for part in stream_iter:
        token = part["message"]["content"]
        if token:
            yield sse("token", token)
        await asyncio.sleep(0)  # laisser la main à l'event loop

    latency = int((time.time() - t0) * 1000)
    yield sse("done", json.dumps({
        "latency_ms": latency,
        "model": pipeline.generator._model,
    }))


@app.get("/api/stream")
async def api_stream(
    question: str  = Query(...),
    livre:    str  = Query(default=""),
    top_k:    int  = Query(default=5),
):
    return StreamingResponse(
        _stream_rag(question, livre or None, top_k),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # désactive le buffering nginx si présent
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# Statut
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def api_status():
    try:
        models = [m.model for m in ollama.list().models]
    except Exception:
        models = []
    return {
        "chunks_indexed": pipeline.retriever._col.count(),
        "embed_model":    pipeline.retriever._model.get_sentence_embedding_dimension(),
        "ollama_model":   pipeline.generator._model,
        "ollama_models":  models,
        "livres":         {k: v[0] for k, v in LIVRES.items()},
    }


# ──────────────────────────────────────────────────────────────────────────────
# Interface HTML (servie depuis Python, aucun fichier statique séparé)
# ──────────────────────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Code de la Famille — Assistant Juridique</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;1,400&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* ── Tokens ──────────────────────────────────────────────────────────────── */
:root {
  --noir:       #0D0D0D;
  --parchemin:  #F5EDD6;
  --parchemin2: #EDE2C4;
  --or:         #C9A84C;
  --or-pale:    #E8D49A;
  --rouge:      #8B1A1A;
  --ardoise:    #4A4A5A;
  --gris-clair: #DEDAD2;
  --blanc:      #FDFAF4;

  --garamond:   'EB Garamond', Georgia, serif;
  --inter:      'Inter', system-ui, sans-serif;

  --radius:     4px;
  --shadow:     0 2px 16px rgba(13,13,13,.12);
}

/* ── Reset & base ─────────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; }

body {
  font-family: var(--inter);
  background: var(--parchemin);
  color: var(--noir);
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

/* ── En-tête ─────────────────────────────────────────────────────────────── */
header {
  background: var(--noir);
  border-bottom: 3px solid var(--or);
  padding: 0 2rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 64px;
  flex-shrink: 0;
}

.header-brand {
  display: flex;
  align-items: baseline;
  gap: .75rem;
}

.header-title {
  font-family: var(--garamond);
  font-size: 1.35rem;
  font-weight: 600;
  color: var(--parchemin);
  letter-spacing: .01em;
}

.header-subtitle {
  font-size: .72rem;
  color: var(--or);
  letter-spacing: .12em;
  text-transform: uppercase;
  font-weight: 500;
}

.header-seal {
  width: 36px;
  height: 36px;
  border: 2px solid var(--or);
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--or);
  font-family: var(--garamond);
  font-size: 1.1rem;
  flex-shrink: 0;
}

/* ── Barre de contrôles ──────────────────────────────────────────────────── */
.controls {
  background: var(--noir);
  border-bottom: 1px solid #2a2a2a;
  padding: .6rem 2rem;
  display: flex;
  gap: 1rem;
  align-items: center;
  flex-shrink: 0;
}

.controls label {
  font-size: .72rem;
  color: var(--or);
  letter-spacing: .1em;
  text-transform: uppercase;
  font-weight: 600;
  white-space: nowrap;
}

.controls select, .controls input[type=number] {
  background: #1a1a1a;
  border: 1px solid #3a3a3a;
  border-radius: var(--radius);
  color: var(--parchemin);
  font-family: var(--inter);
  font-size: .82rem;
  padding: .35rem .65rem;
  outline: none;
  cursor: pointer;
  transition: border-color .15s;
}
.controls select:hover,
.controls input[type=number]:hover { border-color: var(--or); }
.controls input[type=number] { width: 64px; }

.status-dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  background: #555;
  flex-shrink: 0;
  transition: background .3s;
}
.status-dot.online  { background: #4caf50; box-shadow: 0 0 6px #4caf5088; }
.status-dot.offline { background: var(--rouge); }
.status-label {
  font-size: .72rem;
  color: #888;
  margin-left: .3rem;
  white-space: nowrap;
}

/* ── Layout principal ────────────────────────────────────────────────────── */
.main {
  flex: 1;
  display: grid;
  grid-template-columns: 1fr 380px;
  grid-template-rows: 1fr;
  overflow: hidden;
}

/* ── Colonne chat ────────────────────────────────────────────────────────── */
.chat-col {
  display: flex;
  flex-direction: column;
  border-right: 1px solid var(--gris-clair);
  overflow: hidden;
}

/* ── Fil de conversation ─────────────────────────────────────────────────── */
#thread {
  flex: 1;
  overflow-y: auto;
  padding: 2rem;
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
  scroll-behavior: smooth;
}

/* Message utilisateur */
.msg-user {
  align-self: flex-end;
  max-width: 72%;
}
.msg-user .bubble {
  background: var(--noir);
  color: var(--parchemin);
  border-radius: var(--radius) var(--radius) 0 var(--radius);
  padding: .85rem 1.1rem;
  font-size: .9rem;
  line-height: 1.55;
}

/* Message assistant */
.msg-assistant {
  align-self: flex-start;
  max-width: 85%;
}
.msg-assistant .role {
  font-family: var(--garamond);
  font-size: .78rem;
  color: var(--or);
  letter-spacing: .1em;
  text-transform: uppercase;
  margin-bottom: .35rem;
}
.msg-assistant .bubble {
  background: var(--blanc);
  border: 1px solid var(--gris-clair);
  border-radius: 0 var(--radius) var(--radius) var(--radius);
  padding: 1rem 1.2rem;
  font-family: var(--garamond);
  font-size: 1.02rem;
  line-height: 1.7;
  box-shadow: var(--shadow);
}

/* Citations [Art. X] en gras doré */
.msg-assistant .bubble .art-ref {
  color: var(--rouge);
  font-weight: 600;
  font-style: normal;
}

/* Curseur clignotant pendant le streaming */
.cursor {
  display: inline-block;
  width: 2px;
  height: 1em;
  background: var(--or);
  vertical-align: text-bottom;
  margin-left: 2px;
  animation: blink .7s step-end infinite;
}
@keyframes blink { 50% { opacity: 0; } }

/* Message d'accueil */
.welcome {
  text-align: center;
  padding: 4rem 2rem;
  color: var(--ardoise);
}
.welcome-icon {
  font-family: var(--garamond);
  font-size: 3.5rem;
  color: var(--or);
  margin-bottom: 1rem;
  line-height: 1;
}
.welcome h2 {
  font-family: var(--garamond);
  font-size: 1.6rem;
  font-weight: 400;
  margin-bottom: .75rem;
  color: var(--noir);
}
.welcome p {
  font-size: .88rem;
  line-height: 1.65;
  max-width: 400px;
  margin: 0 auto .5rem;
}
.welcome .suggestions {
  display: flex;
  flex-direction: column;
  gap: .5rem;
  max-width: 440px;
  margin: 1.5rem auto 0;
}
.suggestion-btn {
  background: var(--blanc);
  border: 1px solid var(--gris-clair);
  border-radius: var(--radius);
  padding: .6rem 1rem;
  text-align: left;
  cursor: pointer;
  font-family: var(--garamond);
  font-size: .92rem;
  color: var(--ardoise);
  transition: border-color .15s, color .15s;
}
.suggestion-btn:hover {
  border-color: var(--or);
  color: var(--noir);
}

/* ── Barre de saisie ─────────────────────────────────────────────────────── */
.input-bar {
  padding: 1rem 1.5rem;
  background: var(--blanc);
  border-top: 1px solid var(--gris-clair);
  display: flex;
  gap: .75rem;
  align-items: flex-end;
}

#question {
  flex: 1;
  background: var(--parchemin);
  border: 1px solid var(--gris-clair);
  border-radius: var(--radius);
  padding: .7rem 1rem;
  font-family: var(--inter);
  font-size: .9rem;
  color: var(--noir);
  resize: none;
  min-height: 44px;
  max-height: 140px;
  outline: none;
  transition: border-color .15s;
  line-height: 1.5;
}
#question:focus { border-color: var(--or); }
#question::placeholder { color: #aaa; }

#send-btn {
  background: var(--noir);
  border: 2px solid var(--or);
  border-radius: var(--radius);
  color: var(--or);
  padding: .55rem .9rem;
  cursor: pointer;
  font-family: var(--inter);
  font-size: .82rem;
  font-weight: 600;
  letter-spacing: .06em;
  text-transform: uppercase;
  transition: background .15s, color .15s;
  white-space: nowrap;
  height: 44px;
  display: flex;
  align-items: center;
  gap: .4rem;
}
#send-btn:hover:not(:disabled) {
  background: var(--or);
  color: var(--noir);
}
#send-btn:disabled { opacity: .45; cursor: not-allowed; }

/* ── Panneau sources (droite) ────────────────────────────────────────────── */
.sources-col {
  display: flex;
  flex-direction: column;
  overflow: hidden;
  background: var(--blanc);
}

.sources-header {
  padding: 1rem 1.25rem .75rem;
  border-bottom: 1px solid var(--gris-clair);
  flex-shrink: 0;
}

.sources-header h3 {
  font-family: var(--garamond);
  font-size: 1rem;
  font-weight: 600;
  color: var(--noir);
  letter-spacing: .01em;
}
.sources-header p {
  font-size: .75rem;
  color: var(--ardoise);
  margin-top: .2rem;
}

#sources-list {
  flex: 1;
  overflow-y: auto;
  padding: .75rem;
  display: flex;
  flex-direction: column;
  gap: .6rem;
}

.source-card {
  border: 1px solid var(--gris-clair);
  border-radius: var(--radius);
  overflow: hidden;
  font-size: .82rem;
  transition: border-color .2s;
  animation: fadeSlide .25s ease both;
}
@keyframes fadeSlide {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0); }
}
.source-card:hover { border-color: var(--or); }

.source-card-head {
  background: var(--parchemin2);
  padding: .5rem .75rem;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: .5rem;
  cursor: pointer;
}
.source-art-num {
  font-family: var(--garamond);
  font-weight: 600;
  font-size: .9rem;
  color: var(--rouge);
  white-space: nowrap;
}
.source-art-titre {
  flex: 1;
  font-family: var(--garamond);
  font-style: italic;
  color: var(--ardoise);
  font-size: .85rem;
  line-height: 1.3;
}
.source-score {
  font-size: .7rem;
  color: var(--blanc);
  background: var(--ardoise);
  border-radius: 2px;
  padding: .1rem .35rem;
  white-space: nowrap;
  align-self: flex-start;
  margin-top: 2px;
}
.source-score.high { background: var(--rouge); }

.source-breadcrumb {
  padding: .3rem .75rem;
  font-size: .7rem;
  color: var(--ardoise);
  background: var(--parchemin);
  border-top: 1px solid var(--gris-clair);
  font-style: italic;
  line-height: 1.4;
}

.source-content {
  padding: .6rem .75rem;
  line-height: 1.55;
  color: var(--noir);
  display: none;
  font-family: var(--garamond);
  font-size: .88rem;
  border-top: 1px solid var(--gris-clair);
}
.source-content.open { display: block; }

.source-page {
  font-size: .68rem;
  color: #aaa;
  margin-top: .4rem;
  text-align: right;
}

/* placeholder sources */
.sources-placeholder {
  padding: 2rem 1.25rem;
  text-align: center;
  color: var(--ardoise);
}
.sources-placeholder p {
  font-family: var(--garamond);
  font-style: italic;
  font-size: .9rem;
  line-height: 1.6;
}

/* ── Spinner ─────────────────────────────────────────────────────────────── */
.thinking {
  display: flex;
  gap: 5px;
  padding: .8rem 1.1rem;
  align-items: center;
}
.thinking span {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: var(--or);
  animation: bounce .9s infinite ease-in-out;
}
.thinking span:nth-child(2) { animation-delay: .15s; }
.thinking span:nth-child(3) { animation-delay: .3s;  }
@keyframes bounce {
  0%,60%,100% { transform: translateY(0); }
  30%         { transform: translateY(-7px); }
}

/* ── Scrollbar ───────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--gris-clair); border-radius: 3px; }

/* ── Responsive ──────────────────────────────────────────────────────────── */
@media (max-width: 768px) {
  .main { grid-template-columns: 1fr; grid-template-rows: 1fr auto; }
  .sources-col { max-height: 300px; border-right: none; border-top: 1px solid var(--gris-clair); }
  .controls { flex-wrap: wrap; padding: .5rem 1rem; }
  header { padding: 0 1rem; }
}
</style>
</head>

<body>

<!-- En-tête -->
<header>
  <div class="header-brand">
    <div class="header-seal">⚖</div>
    <div>
      <div class="header-title">Code de la Famille Sénégalais</div>
      <div class="header-subtitle">Assistant Juridique · RAG Local</div>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:.5rem">
    <div class="status-dot" id="status-dot"></div>
    <span class="status-label" id="status-label">Connexion…</span>
  </div>
</header>

<!-- Contrôles -->
<div class="controls">
  <label for="livre-select">Filtrer par livre</label>
  <select id="livre-select">
    <option value="">Tout le Code</option>
    <option value="LIVRE PREMIER">LIVRE PREMIER — Des personnes</option>
    <option value="LIVRE II">LIVRE II — Du lien matrimonial</option>
    <option value="LIVRE III">LIVRE III — De la filiation</option>
    <option value="LIVRE IV">LIVRE IV — De la parenté et de l'alliance</option>
    <option value="LIVRE V">LIVRE V — Des incapacités</option>
    <option value="LIVRE VI">LIVRE VI — Des régimes matrimoniaux</option>
    <option value="LIVRE VII">LIVRE VII — Des successions ab intestat</option>
    <option value="LIVRE VIII">LIVRE VIII — Des libéralités</option>
  </select>

  <label for="topk-input" style="margin-left:.5rem">Articles</label>
  <input type="number" id="topk-input" value="5" min="1" max="10" title="Nombre d'articles récupérés">

  <span id="model-badge" style="margin-left:auto;font-size:.72rem;color:#666;font-family:var(--inter)"></span>
</div>

<!-- Layout principal -->
<div class="main">

  <!-- Colonne chat -->
  <div class="chat-col">
    <div id="thread">
      <div class="welcome" id="welcome">
        <div class="welcome-icon">§</div>
        <h2>Interrogez le Code de la Famille</h2>
        <p>Posez votre question en français. L'assistant retrouve les articles pertinents et formule une réponse sourcée.</p>
        <div class="suggestions">
          <button class="suggestion-btn" onclick="suggest(this)">Quelles sont les conditions requises pour se marier au Sénégal ?</button>
          <button class="suggestion-btn" onclick="suggest(this)">Comment s'effectue la dévolution successorale ab intestat ?</button>
          <button class="suggestion-btn" onclick="suggest(this)">Quels sont les droits du conjoint survivant dans une succession ?</button>
          <button class="suggestion-btn" onclick="suggest(this)">Dans quels cas peut-on prononcer le divorce ?</button>
        </div>
      </div>
    </div>

    <div class="input-bar">
      <textarea id="question" placeholder="Posez votre question juridique…" rows="1"></textarea>
      <button id="send-btn" onclick="sendQuestion()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
          <line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>
        </svg>
        Envoyer
      </button>
    </div>
  </div>

  <!-- Panneau sources -->
  <div class="sources-col">
    <div class="sources-header">
      <h3>Articles mobilisés</h3>
      <p>Extraits du Code retrouvés par similarité sémantique</p>
    </div>
    <div id="sources-list">
      <div class="sources-placeholder">
        <p>Les articles pertinents apparaîtront ici après votre première question.</p>
      </div>
    </div>
  </div>

</div>

<script>
// ── État ────────────────────────────────────────────────────────────────────
let isStreaming = false;

// ── Statut Ollama ───────────────────────────────────────────────────────────
async function checkStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('status-dot').className   = 'status-dot online';
    document.getElementById('status-label').textContent = `${d.chunks_indexed} articles indexés`;
    document.getElementById('model-badge').textContent  = `Modèle : ${d.ollama_model}`;
  } catch {
    document.getElementById('status-dot').className   = 'status-dot offline';
    document.getElementById('status-label').textContent = 'Hors ligne';
  }
}
checkStatus();

// ── Suggestions ─────────────────────────────────────────────────────────────
function suggest(btn) {
  document.getElementById('question').value = btn.textContent.trim();
  sendQuestion();
}

// ── Auto-resize textarea ────────────────────────────────────────────────────
const ta = document.getElementById('question');
ta.addEventListener('input', () => {
  ta.style.height = 'auto';
  ta.style.height = Math.min(ta.scrollHeight, 140) + 'px';
});
ta.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendQuestion();
  }
});

// ── Envoi de la question ────────────────────────────────────────────────────
async function sendQuestion() {
  if (isStreaming) return;
  const question = ta.value.trim();
  if (!question) return;

  const livre = document.getElementById('livre-select').value;
  const topk  = parseInt(document.getElementById('topk-input').value) || 5;

  // Cacher le message de bienvenue
  const welcome = document.getElementById('welcome');
  if (welcome) welcome.remove();

  // Ajouter le message utilisateur
  appendUserMsg(question);
  ta.value = '';
  ta.style.height = 'auto';

  // Créer le message assistant (en cours)
  const { bubble, cursor } = appendAssistantMsg();

  // Vider les sources précédentes
  setSourcesPlaceholder('Recherche en cours…');

  isStreaming = true;
  document.getElementById('send-btn').disabled = true;

  // ── SSE streaming ──────────────────────────────────────────────────────────
  const params = new URLSearchParams({ question, livre, top_k: topk });
  const es = new EventSource(`/api/stream?${params}`);
  let fullAnswer = '';

  es.addEventListener('sources', e => {
    const sources = JSON.parse(e.data);
    renderSources(sources);
  });

  es.addEventListener('token', e => {
    fullAnswer += e.data;
    // Remplacer les \n échappés par de vrais sauts de ligne
    const display = fullAnswer.replace(/\\n/g, '\n');
    bubble.innerHTML = formatAnswer(display);
    bubble.appendChild(cursor);
    scrollThread();
  });

  es.addEventListener('done', e => {
    const meta = JSON.parse(e.data);
    cursor.remove();
    bubble.innerHTML = formatAnswer(fullAnswer.replace(/\\n/g, '\n'));

    // Badge latence
    const badge = document.createElement('div');
    badge.style.cssText = 'font-size:.72rem;color:#aaa;margin-top:.6rem;font-family:var(--inter)';
    badge.textContent = `${meta.model} · ${meta.latency_ms} ms`;
    bubble.appendChild(badge);

    es.close();
    isStreaming = false;
    document.getElementById('send-btn').disabled = false;
    scrollThread();
  });

  es.addEventListener('error', e => {
    cursor.remove();
    bubble.innerHTML = '<span style="color:var(--rouge)">Erreur de connexion. Vérifiez qu\'Ollama est lancé (<code>ollama serve</code>).</span>';
    es.close();
    isStreaming = false;
    document.getElementById('send-btn').disabled = false;
  });
}

// ── Formatage de la réponse ─────────────────────────────────────────────────
function formatAnswer(text) {
  return text
    // Citations [Art. X]
    .replace(/\[Art\.\s*(\d+[a-z]?)\]/gi,
      '<span class="art-ref">[Art. $1]</span>')
    // Sauts de ligne → paragraphes
    .split('\n\n').map(p => `<p style="margin:.45rem 0">${
      p.replace(/\n/g, '<br>')
    }</p>`).join('');
}

// ── DOM helpers ─────────────────────────────────────────────────────────────
function appendUserMsg(text) {
  const div = document.createElement('div');
  div.className = 'msg-user';
  div.innerHTML = `<div class="bubble">${escHtml(text)}</div>`;
  document.getElementById('thread').appendChild(div);
  scrollThread();
}

function appendAssistantMsg() {
  const div = document.createElement('div');
  div.className = 'msg-assistant';

  const role = document.createElement('div');
  role.className = 'role';
  role.textContent = 'Assistant juridique';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  // Spinner initial
  bubble.innerHTML = `
    <div class="thinking">
      <span></span><span></span><span></span>
    </div>`;

  const cursor = document.createElement('span');
  cursor.className = 'cursor';

  div.appendChild(role);
  div.appendChild(bubble);
  document.getElementById('thread').appendChild(div);
  scrollThread();
  return { bubble, cursor };
}

// ── Rendu des sources ────────────────────────────────────────────────────────
function renderSources(sources) {
  const list = document.getElementById('sources-list');
  list.innerHTML = '';

  sources.forEach((s, i) => {
    const pct = Math.round(s.score * 100);
    const isHigh = pct >= 70;

    const card = document.createElement('div');
    card.className = 'source-card';
    card.style.animationDelay = `${i * 60}ms`;

    card.innerHTML = `
      <div class="source-card-head" onclick="toggleContent(this)">
        <div>
          <div class="source-art-num">Art. ${s.article_numero}</div>
          <div class="source-art-titre">${escHtml(s.article_titre || '')}</div>
        </div>
        <span class="source-score ${isHigh ? 'high' : ''}">${pct}%</span>
      </div>
      <div class="source-breadcrumb">${escHtml(s.breadcrumb)}</div>
      <div class="source-content">
        ${escHtml(s.content)}
        <div class="source-page">p. ${s.page}</div>
      </div>`;

    list.appendChild(card);
  });
}

function toggleContent(head) {
  const content = head.parentElement.querySelector('.source-content');
  content.classList.toggle('open');
}

function setSourcesPlaceholder(msg) {
  document.getElementById('sources-list').innerHTML =
    `<div class="sources-placeholder"><p>${msg}</p></div>`;
}

function scrollThread() {
  const t = document.getElementById('thread');
  t.scrollTop = t.scrollHeight;
}

function escHtml(s) {
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return HTMLResponse(content=HTML)
