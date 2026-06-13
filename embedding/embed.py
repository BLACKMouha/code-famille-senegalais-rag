"""
embed.py — Génération des embeddings + indexation ChromaDB local (sans Docker)
==============================================================================
ChromaDB tourne en mode persistant sur disque : aucun serveur, aucun Docker.

Installation (une seule fois) :
    pip install chromadb sentence-transformers

Usage :
    # Indexation complète
    python embed.py

    # Repartir de zéro
    python embed.py --reset

    # Choisir un autre modèle
    python embed.py --model intfloat/multilingual-e5-large

    # Tester la recherche après indexation
    python embed.py --query "conditions du divorce"
    python embed.py --query "tutelle des mineurs" --livre "LIVRE V"
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

# Répertoire local où ChromaDB persiste les vecteurs sur disque
CHROMA_DIR  = Path("./chroma_db")

# Nom de la collection dans ChromaDB
COLLECTION  = "code_famille"

# Modèles recommandés pour le français juridique :
#   dangvantuan/sentence-camembert-large  → meilleure qualité fr  (1024 dims, ~500 MB)
#   intfloat/multilingual-e5-large        → multilingue qualité   (1024 dims, ~560 MB)
#   intfloat/multilingual-e5-small        → multilingue léger     ( 384 dims, ~120 MB)
MODEL_NAME  = "dangvantuan/sentence-camembert-large"

BATCH_SIZE  = 64       # réduire à 32 si mémoire insuffisante
CHUNKS_FILE = Path("../resources/chunks.json")


# ──────────────────────────────────────────────────────────────────────────────
# Connexion ChromaDB persistant local
# ──────────────────────────────────────────────────────────────────────────────

def get_collection(reset: bool = False) -> chromadb.Collection:
    """
    Ouvre (ou crée) la base ChromaDB persistante sur disque.
    Aucun serveur nécessaire — tout tourne en mémoire + fichiers locaux.
    """
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        try:
            client.delete_collection(COLLECTION)
            print(f"🗑   Collection « {COLLECTION} » supprimée.\n")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={
            "hnsw:space":           "cosine",  # distance cosinus
            "hnsw:construction_ef": 200,        # précision d'indexation
            "hnsw:search_ef":       100,        # précision de recherche
            "embedding_model":      MODEL_NAME,
            "description":          "Code de la Famille Sénégalais",
        },
    )

    print(f"📦  Collection « {COLLECTION} »  —  {collection.count()} chunks existants\n")
    return collection


# ──────────────────────────────────────────────────────────────────────────────
# Modèle d'embedding
# ──────────────────────────────────────────────────────────────────────────────

def load_model(model_name: str) -> SentenceTransformer:
    print(f"🤖  Chargement du modèle : {model_name}")
    print("    (1er lancement : téléchargement HuggingFace, patientez…)\n")
    t0 = time.time()
    model = SentenceTransformer(model_name)
    dims  = model.get_sentence_embedding_dimension()
    print(f"✅  Modèle prêt  —  {dims} dimensions  ({time.time()-t0:.1f}s)\n")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Indexation
# ──────────────────────────────────────────────────────────────────────────────

def index_chunks(
    chunks:     list[dict],
    collection: chromadb.Collection,
    model:      SentenceTransformer,
    batch_size: int = BATCH_SIZE,
) -> None:
    """
    Génère les embeddings et les insère dans ChromaDB.

    Idempotent : les chunks déjà présents (même chunk_id) sont ignorés.
    On utilise upsert() pour mettre à jour sans doublons.
    """
    # ── Identifier les chunks manquants (reprise sur interruption) ────────────
    print("🔍  Vérification des chunks déjà indexés …")
    existing_ids: set[str] = set()
    page = 500
    offset = 0
    while True:
        result = collection.get(limit=page, offset=offset, include=[])
        ids = result.get("ids", [])
        existing_ids.update(ids)
        if len(ids) < page:
            break
        offset += page

    to_index = [c for c in chunks if c["chunk_id"] not in existing_ids]
    print(f"   Déjà indexés : {len(existing_ids)}")
    print(f"   À indexer    : {len(to_index)}\n")

    if not to_index:
        print("✅  Rien à indexer — base déjà à jour.")
        return

    # ── Embedding + insertion par batches ─────────────────────────────────────
    batches  = [to_index[i:i+batch_size] for i in range(0, len(to_index), batch_size)]
    inserted = 0
    errors   = 0
    t0       = time.time()

    for batch in tqdm(batches, desc="⚡  Embedding & insertion", unit="batch"):
        texts = [c["text"] for c in batch]

        try:
            vectors = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,   # requis pour la distance cosinus
            ).tolist()
        except Exception as e:
            print(f"\n⚠️   Erreur embedding : {e}")
            errors += len(batch)
            continue

        try:
            collection.upsert(
                ids        = [c["chunk_id"] for c in batch],
                embeddings = vectors,
                documents  = [c["content"]  for c in batch],  # texte brut affiché
                metadatas  = [_sanitize_meta(c["metadata"]) for c in batch],
            )
            inserted += len(batch)
        except Exception as e:
            print(f"\n⚠️   Erreur insertion ChromaDB : {e}")
            errors += len(batch)

    elapsed = time.time() - t0
    rate    = inserted / elapsed if elapsed > 0 else 0

    print(f"\n{'═'*50}")
    print(f"  Insérés  : {inserted}")
    print(f"  Erreurs  : {errors}")
    print(f"  Durée    : {elapsed:.1f}s  ({rate:.1f} chunks/s)")
    print(f"  Total DB : {collection.count()} chunks")
    print(f"  Stockage : {CHROMA_DIR}/")
    print(f"{'═'*50}\n")


def _sanitize_meta(meta: dict) -> dict:
    """ChromaDB n'accepte que str | int | float | bool dans les métadonnées."""
    return {
        k: (v if isinstance(v, (str, int, float, bool)) else ("" if v is None else str(v)))
        for k, v in meta.items()
    }


# ──────────────────────────────────────────────────────────────────────────────
# Recherche (test après indexation)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Result:
    article_numero: int | str
    article_titre:  str
    breadcrumb:     str
    score:          float
    content:        str
    page:           int

    def __str__(self):
        pct = f"{self.score*100:.1f}%"
        sep = "─" * 56
        preview = self.content[:320] + ("…" if len(self.content) > 320 else "")
        return (
            f"┌ Art.{self.article_numero} — {self.article_titre}  "
            f"[pertinence: {pct}]  [p.{self.page}]\n"
            f"│ {self.breadcrumb}\n│\n"
            + "\n".join(f"│ {l}" for l in preview.splitlines())
            + f"\n└{sep}"
        )


def search(
    query:      str,
    collection: chromadb.Collection,
    model:      SentenceTransformer,
    n:          int = 5,
    livre:      str | None = None,
) -> list[Result]:
    """Recherche sémantique dans la collection."""
    vec = model.encode(query, normalize_embeddings=True).tolist()

    # Filtre optionnel sur le livre
    where = None
    if livre:
        where = {"$and": [
            {"livre":     {"$eq": livre}},
            {"is_abroge": {"$eq": False}},
        ]}
    else:
        where = {"is_abroge": {"$eq": False}}

    raw = collection.query(
        query_embeddings = [vec],
        n_results        = min(n, collection.count()),
        include          = ["documents", "metadatas", "distances"],
        where            = where,
    )

    results = []
    for doc, meta, dist in zip(
        raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
    ):
        results.append(Result(
            article_numero = meta.get("article_numero", ""),
            article_titre  = meta.get("article_titre",  ""),
            breadcrumb     = meta.get("breadcrumb",     ""),
            score          = round(1 - dist, 4),     # cosinus → similarité
            content        = doc,
            page           = int(meta.get("page", 0)),
        ))

    return results


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Indexe les chunks dans ChromaDB local et permet la recherche sémantique."
    )
    ap.add_argument("--chunks",  default=str(CHUNKS_FILE), help="Chemin vers chunks.json")
    ap.add_argument("--model",   default=MODEL_NAME,       help="Modèle sentence-transformers")
    ap.add_argument("--batch",   type=int, default=BATCH_SIZE, help="Taille des batches")
    ap.add_argument("--reset",   action="store_true", help="Réinitialiser la collection")
    ap.add_argument("--query",   help="Tester une recherche après indexation")
    ap.add_argument("--livre",   help="Filtrer la recherche sur un livre (ex: 'LIVRE V')")
    ap.add_argument("--n",       type=int, default=5, help="Nombre de résultats (défaut: 5)")
    ap.add_argument("--skip-index", action="store_true",
                    help="Ne pas indexer, aller directement à la recherche")
    args = ap.parse_args()

    print("\n" + "═"*50)
    print("  RAG — Code de la Famille · ChromaDB local")
    print("═"*50 + "\n")

    collection = get_collection(reset=args.reset)
    model      = load_model(args.model)

    if not args.skip_index:
        print(f"📂  Chargement de {args.chunks} …")
        with open(args.chunks, encoding="utf-8") as f:
            chunks = json.load(f)
        print(f"   {len(chunks)} chunks chargés\n")
        index_chunks(chunks, collection, model, batch_size=args.batch)

    if args.query:
        print(f"🔍  Requête : « {args.query} »")
        if args.livre:
            print(f"    Filtre  : {args.livre}")
        print()
        for r in search(args.query, collection, model, n=args.n, livre=args.livre):
            print(r)
            print()


if __name__ == "__main__":
    main()
