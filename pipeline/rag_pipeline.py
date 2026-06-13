"""
rag_pipeline.py — Pipeline RAG complet : Retrieval → Prompt → Claude
=====================================================================
Interroge le Code de la Famille Sénégalais en langue naturelle.

Architecture :
    Question utilisateur
         │
         ▼
    [1. RETRIEVAL]  embed la question → recherche ChromaDB → top-K chunks
         │
         ▼
    [2. AUGMENTATION]  construit le prompt avec les articles retrouvés
         │
         ▼
    [3. GENERATION]  appelle Claude → réponse sourcée avec citations

Installation :
    pip install chromadb sentence-transformers anthropic

Configuration :
    export ANTHROPIC_API_KEY="sk-ant-..."

Usage :
    # Mode interactif (REPL)
    python rag_pipeline.py

    # Question directe
    python rag_pipeline.py --query "Quelles sont les conditions du divorce ?"

    # Avec filtre sur un livre
    python rag_pipeline.py --query "Qui exerce la tutelle ?" --livre "LIVRE V"

    # Ajuster le nombre de chunks récupérés
    python rag_pipeline.py --query "..." --top-k 7

    # Voir le prompt envoyé à Claude (debug)
    python rag_pipeline.py --query "..." --debug
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
import chromadb
from sentence_transformers import SentenceTransformer


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

CHROMA_DIR   = Path("../embedding/chroma_db")   # adapter si besoin
COLLECTION   = "code_famille"
MODEL_NAME   = "dangvantuan/sentence-camembert-large"
CLAUDE_MODEL = "gemini/models/gemini-3.1-flash-lite"
TOP_K        = 5     # nombre de chunks récupérés par défaut
MAX_TOKENS   = 1024  # longueur max de la réponse Claude


# ──────────────────────────────────────────────────────────────────────────────
# 1. RETRIEVAL — Recherche vectorielle dans ChromaDB
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """Un article retrouvé avec son score de pertinence."""
    article_numero: int | str
    article_titre:  str
    breadcrumb:     str
    content:        str
    page:           int
    score:          float          # similarité cosinus [0–1]
    chunk_id:       str


class Retriever:
    """
    Embedde la question et interroge ChromaDB.
    Singleton : le modèle et la collection sont chargés une seule fois.
    """

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        model_name: str  = MODEL_NAME,
    ):
        print("🔌  Chargement du retriever …", flush=True)

        # ChromaDB persistant local — aucun serveur requis
        client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = client.get_collection(COLLECTION)
        n = self._collection.count()
        print(f"   ChromaDB  : {n} chunks indexés  ({chroma_dir})")

        # Modèle d'embedding — même que celui utilisé à l'indexation
        self._model = SentenceTransformer(model_name)
        dims = self._model.get_sentence_embedding_dimension()
        print(f"   Embedding : {model_name}  ({dims} dims)\n")

    def retrieve(
        self,
        query:      str,
        top_k:      int = TOP_K,
        livre:      str | None = None,
        chapitre:   str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Recherche les chunks les plus proches sémantiquement.

        Args:
            query:    Question en langage naturel.
            top_k:    Nombre de résultats à retourner.
            livre:    Filtre optionnel (ex: "LIVRE V").
            chapitre: Filtre optionnel (ex: "CHAPITRE II").

        Returns:
            Liste de RetrievedChunk triée par pertinence décroissante.
        """
        # Embedder la question avec la même normalisation qu'à l'indexation
        vec = self._model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()

        # Construire le filtre ChromaDB
        where = self._build_filter(livre, chapitre)

        kwargs: dict = dict(
            query_embeddings = [vec],
            n_results        = min(top_k, self._collection.count()),
            include          = ["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        chunks = []
        for doc, meta, dist in zip(
            raw["documents"][0],
            raw["metadatas"][0],
            raw["distances"][0],
        ):
            chunks.append(RetrievedChunk(
                article_numero = meta.get("article_numero", "?"),
                article_titre  = meta.get("article_titre",  ""),
                breadcrumb     = meta.get("breadcrumb",     ""),
                content        = doc,
                page           = int(meta.get("page", 0)),
                score          = round(1 - dist, 4),  # distance → similarité
                chunk_id       = meta.get("chunk_id", ""),
            ))

        return chunks

    def _build_filter(
        self, livre: str | None, chapitre: str | None
    ) -> dict | None:
        """Clause `where` ChromaDB. Exclut toujours les articles abrogés."""
        conditions = [{"is_abroge": {"$eq": False}}]
        if livre:
            conditions.append({"livre": {"$eq": livre}})
        if chapitre:
            conditions.append({"chapitre": {"$eq": chapitre}})
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}


# ──────────────────────────────────────────────────────────────────────────────
# 2. AUGMENTATION — Construction du prompt
# ──────────────────────────────────────────────────────────────────────────────

# Prompt système : définit le rôle, le ton et les règles de citation
SYSTEM_PROMPT = """Tu es un assistant juridique expert du Code de la Famille sénégalais.

Règles absolues :
1. Tu réponds UNIQUEMENT sur la base des articles fournis dans le contexte.
2. Chaque affirmation doit être sourcée : cite l'article entre crochets, ex. [Art. 152].
3. Si les articles fournis ne permettent pas de répondre, dis-le clairement.
4. Ne jamais inventer ou extrapoler au-delà du texte des articles.
5. Réponds en français, de manière claire et structurée.
6. Si la question porte sur une procédure, détaille les étapes dans l'ordre.
7. Signale si un article cité est susceptible d'avoir été modifié depuis la version du document."""

# Template du prompt utilisateur
USER_PROMPT_TEMPLATE = """\
Question : {question}

Contexte — Articles pertinents du Code de la Famille :
{context}

Réponds à la question en te basant exclusivement sur les articles ci-dessus.
Cite systématiquement les numéros d'articles entre crochets [Art. X]."""


def build_context(chunks: list[RetrievedChunk]) -> str:
    """
    Formate les chunks récupérés en bloc de contexte pour le prompt.
    Chaque article est clairement délimité avec son fil d'Ariane.
    """
    parts = []
    for i, c in enumerate(chunks, 1):
        block = (
            f"--- Article {c.article_numero}"
            + (f" — {c.article_titre}" if c.article_titre else "")
            + f"  [pertinence: {c.score:.0%}]  [p.{c.page}]\n"
            f"Localisation : {c.breadcrumb}\n"
            f"\n{c.content}"
        )
        parts.append(block)
    return "\n\n".join(parts)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Assemble le prompt utilisateur final."""
    context = build_context(chunks)
    return USER_PROMPT_TEMPLATE.format(
        question=question,
        context=context,
    )


# ──────────────────────────────────────────────────────────────────────────────
# 3. GENERATION — Appel à Claude
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """Réponse complète du pipeline RAG."""
    question:    str
    answer:      str
    chunks_used: list[RetrievedChunk]
    latency_ms:  int
    prompt_tokens:     int = 0
    completion_tokens: int = 0

    def sources(self) -> str:
        """Résumé des sources utilisées."""
        lines = ["Sources :"]
        for c in self.chunks_used:
            lines.append(
                f"  • Art. {c.article_numero}"
                + (f" — {c.article_titre}" if c.article_titre else "")
                + f"  [p.{c.page}]  [score: {c.score:.0%}]"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        sep = "═" * 60
        return (
            f"\n{sep}\n"
            f"  Question : {self.question}\n"
            f"{sep}\n\n"
            f"{self.answer}\n\n"
            f"{'─'*60}\n"
            f"{self.sources()}\n"
            f"{'─'*60}\n"
            f"  Latence : {self.latency_ms} ms  |  "
            f"Tokens : {self.prompt_tokens} → {self.completion_tokens}\n"
            f"{sep}"
        )


class Generator:
    """Appelle l'API Claude avec le prompt augmenté."""

    def __init__(self, model: str = CLAUDE_MODEL):
        self._client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )
        self._model = model

    def generate(
        self,
        question: str,
        chunks:   list[RetrievedChunk],
        max_tokens: int = MAX_TOKENS,
    ) -> RAGResponse:
        """
        Envoie le prompt augmenté à Claude et retourne la réponse structurée.

        Args:
            question:   Question originale de l'utilisateur.
            chunks:     Articles récupérés par le Retriever.
            max_tokens: Longueur max de la réponse générée.
        """
        user_prompt = build_prompt(question, chunks)
        t0 = time.time()

        response = self._client.messages.create(
            model      = self._model,
            max_tokens = max_tokens,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": user_prompt}],
        )

        latency = int((time.time() - t0) * 1000)
        answer  = response.content[0].text

        return RAGResponse(
            question          = question,
            answer            = answer,
            chunks_used       = chunks,
            latency_ms        = latency,
            prompt_tokens     = response.usage.input_tokens,
            completion_tokens = response.usage.output_tokens,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline complet
# ──────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestre les trois étapes : Retrieval → Augmentation → Generation.

    Exemple d'utilisation :
        pipeline = RAGPipeline()

        # Question simple
        response = pipeline.query("Quelles sont les conditions du mariage ?")
        print(response)

        # Avec filtre sur un livre
        response = pipeline.query(
            "Qui peut exercer la tutelle ?",
            livre="LIVRE V",
            top_k=7,
        )
        print(response)
    """

    def __init__(
        self,
        chroma_dir:   Path = CHROMA_DIR,
        model_name:   str  = MODEL_NAME,
        claude_model: str  = CLAUDE_MODEL,
    ):
        self.retriever = Retriever(chroma_dir=chroma_dir, model_name=model_name)
        self.generator = Generator(model=claude_model)

    def query(
        self,
        question:   str,
        top_k:      int = TOP_K,
        livre:      str | None = None,
        chapitre:   str | None = None,
        max_tokens: int = MAX_TOKENS,
        debug:      bool = False,
    ) -> RAGResponse:
        """
        Exécute le pipeline complet pour une question.

        Args:
            question:   Question en langage naturel.
            top_k:      Nombre d'articles à récupérer (défaut: 5).
            livre:      Restreindre la recherche à un livre (ex: "LIVRE V").
            chapitre:   Restreindre à un chapitre (ex: "CHAPITRE II").
            max_tokens: Longueur max de la réponse Claude.
            debug:      Si True, affiche le prompt complet avant génération.

        Returns:
            RAGResponse avec la réponse, les sources et les métriques.
        """
        # ── Étape 1 : Retrieval ───────────────────────────────────────────────
        chunks = self.retriever.retrieve(
            query   = question,
            top_k   = top_k,
            livre   = livre,
            chapitre= chapitre,
        )

        if not chunks:
            return RAGResponse(
                question    = question,
                answer      = "Aucun article pertinent trouvé dans la base.",
                chunks_used = [],
                latency_ms  = 0,
            )

        # ── Étape 2 : Augmentation ────────────────────────────────────────────
        if debug:
            prompt = build_prompt(question, chunks)
            print("\n" + "─"*60)
            print("DEBUG — PROMPT ENVOYÉ À CLAUDE :")
            print("─"*60)
            print(f"[SYSTEM]\n{SYSTEM_PROMPT}\n")
            print(f"[USER]\n{prompt}")
            print("─"*60 + "\n")

        # ── Étape 3 : Generation ──────────────────────────────────────────────
        return self.generator.generate(
            question   = question,
            chunks     = chunks,
            max_tokens = max_tokens,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Mode interactif (REPL)
# ──────────────────────────────────────────────────────────────────────────────

LIVRES = {
    "1": "LIVRE PREMIER",
    "2": "LIVRE II",
    "3": "LIVRE III",
    "4": "LIVRE IV",
    "5": "LIVRE V",
    "6": "LIVRE VI",
    "7": "LIVRE VII",
    "8": "LIVRE VIII",
}

LIVRES_LABELS = {
    "LIVRE PREMIER": "Des personnes",
    "LIVRE II":      "Du lien matrimonial",
    "LIVRE III":     "De la filiation",
    "LIVRE IV":      "De la parenté et de l'alliance",
    "LIVRE V":       "Des incapacités",
    "LIVRE VI":      "Des régimes matrimoniaux",
    "LIVRE VII":     "Des successions ab intestat",
    "LIVRE VIII":    "Des libéralités",
}


def run_repl(pipeline: RAGPipeline, top_k: int, debug: bool):
    """Mode interactif : questions/réponses en boucle."""
    print("\n" + "═"*60)
    print("  RAG — Code de la Famille Sénégalais")
    print("  Tapez votre question  |  'quit' pour quitter")
    print("  'filtre' pour restreindre à un livre")
    print("═"*60)

    livre_actif = None

    while True:
        try:
            # Afficher le filtre actif
            filtre_label = ""
            if livre_actif:
                filtre_label = f" [{livre_actif} — {LIVRES_LABELS.get(livre_actif,'')}]"

            question = input(f"\n❓{filtre_label} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋  Au revoir.")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("👋  Au revoir.")
            break

        # Commande : changer de filtre
        if question.lower() == "filtre":
            print("\nLivres disponibles (entrez le numéro, ou 0 pour aucun filtre) :")
            print("  0  — Tout le Code")
            for num, livre in LIVRES.items():
                print(f"  {num}  — {livre} : {LIVRES_LABELS.get(livre,'')}")
            choix = input("Choix : ").strip()
            livre_actif = LIVRES.get(choix) if choix != "0" else None
            if livre_actif:
                print(f"✅  Filtre activé : {livre_actif}")
            else:
                print("✅  Filtre désactivé")
            continue

        # Traitement de la question
        print("\n⏳  Recherche et génération …", flush=True)
        try:
            response = pipeline.query(
                question = question,
                top_k    = top_k,
                livre    = livre_actif,
                debug    = debug,
            )
            print(response)
        except anthropic.APIError as e:
            print(f"\n❌  Erreur API Claude : {e}")
        except Exception as e:
            print(f"\n❌  Erreur : {e}")
            raise


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Pipeline RAG — Code de la Famille Sénégalais"
    )
    ap.add_argument("--query",     help="Question directe (sans mode interactif)")
    ap.add_argument("--livre",     help="Filtrer sur un livre (ex: 'LIVRE V')")
    ap.add_argument("--chapitre",  help="Filtrer sur un chapitre")
    ap.add_argument("--top-k",     type=int, default=TOP_K,
                    help=f"Nombre d'articles récupérés (défaut: {TOP_K})")
    ap.add_argument("--max-tokens",type=int, default=MAX_TOKENS,
                    help=f"Longueur max réponse Claude (défaut: {MAX_TOKENS})")
    ap.add_argument("--chroma-dir",default=str(CHROMA_DIR),
                    help="Chemin vers le répertoire chroma_db")
    ap.add_argument("--model",     default=MODEL_NAME,
                    help="Modèle d'embedding sentence-transformers")
    ap.add_argument("--debug",     action="store_true",
                    help="Afficher le prompt complet avant génération")
    args = ap.parse_args()

    # Initialiser le pipeline (chargement unique du modèle + ChromaDB)
    pipeline = RAGPipeline(
        chroma_dir   = Path(args.chroma_dir),
        model_name   = args.model,
        claude_model = CLAUDE_MODEL,
    )

    if args.query:
        # Mode single-shot
        response = pipeline.query(
            question   = args.query,
            top_k      = args.top_k,
            livre      = args.livre,
            chapitre   = args.chapitre,
            max_tokens = args.max_tokens,
            debug      = args.debug,
        )
        print(response)
    else:
        # Mode interactif
        run_repl(pipeline, top_k=args.top_k, debug=args.debug)


if __name__ == "__main__":
    main()
