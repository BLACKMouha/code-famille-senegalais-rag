"""
rag_pipeline_free.py — Pipeline RAG local 100% gratuit
==================================================
Utilise ChromaDB (persistant) + Ollama (LLM local) — zéro clé API.

Stack :
    sentence-transformers  →  embedding des questions
    ChromaDB               →  recherche vectorielle
    Ollama                 →  génération (LLM local gratuit)

Installation :
    # 1. Ollama
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull mistral          # recommandé  (~4 GB, français correct)
    # ou : ollama pull qwen2.5   # alternative compacte (~2 GB)

    # 2. Dépendances Python
    pip install chromadb sentence-transformers ollama

Usage :
    python rag_pipeline_free.py                                   # REPL interactif
    python rag_pipeline_free.py --query "Conditions du divorce ?"
    python rag_pipeline_free.py --query "..." --livre "LIVRE V"
    python rag_pipeline_free.py --query "..." --debug             # afficher le prompt
    python rag_pipeline_free.py --list-models                     # modèles Ollama dispos
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb
import ollama
from sentence_transformers import SentenceTransformer


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

CHROMA_DIR   = Path("../embedding/chroma_db")
COLLECTION   = "code_famille"
EMBED_MODEL  = "dangvantuan/sentence-camembert-large"

# Modèle Ollama  — changer selon ce que vous avez installé :
#   mistral          ~4 GB   bon français, context 32k  ← recommandé
#   qwen2.5          ~2 GB   compact et efficace
#   llama3.2         ~2 GB   très rapide
#   mixtral          ~26 GB  meilleure qualité si GPU
OLLAMA_MODEL = "llama3.2"  # adapter selon votre installation locale

TOP_K = 5


# ──────────────────────────────────────────────────────────────────────────────
# Prompt système — identique à la version Claude
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """Tu es un assistant juridique expert du Code de la Famille sénégalais.

Règles :
1. Réponds UNIQUEMENT à partir des articles fournis dans le contexte.
2. Cite systématiquement chaque article utilisé entre crochets : [Art. 152].
3. Si les articles ne permettent pas de répondre, dis-le clairement.
4. Ne jamais inventer ni extrapoler au-delà du texte des articles.
5. Réponds en français, de façon claire et structurée."""

USER_TEMPLATE = """\
Question : {question}

Articles pertinents du Code de la Famille :
{context}

Réponds à la question en citant les numéros d'articles [Art. X]."""


# ──────────────────────────────────────────────────────────────────────────────
# 1. RETRIEVAL
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    article_numero: int | str
    article_titre:  str
    breadcrumb:     str
    content:        str
    page:           int
    score:          float


class Retriever:
    """Charge ChromaDB + modèle d'embedding une seule fois."""

    def __init__(self, chroma_dir: Path = CHROMA_DIR, model_name: str = EMBED_MODEL):
        print("🔌  Initialisation du retriever …", flush=True)

        client = chromadb.PersistentClient(path=str(chroma_dir))
        self._col = client.get_collection(COLLECTION)
        print(f"   ChromaDB  : {self._col.count()} chunks  ({chroma_dir})")

        self._model = SentenceTransformer(model_name)
        dims = self._model.get_sentence_embedding_dimension()
        print(f"   Embedding : {model_name}  ({dims} dims)\n")

    def retrieve(
        self,
        query:    str,
        top_k:    int = TOP_K,
        livre:    str | None = None,
        chapitre: str | None = None,
    ) -> list[RetrievedChunk]:

        vec = self._model.encode(query, normalize_embeddings=True).tolist()

        # Filtre ChromaDB
        conditions = [{"is_abroge": {"$eq": False}}]
        if livre:
            conditions.append({"livre": {"$eq": livre}})
        if chapitre:
            conditions.append({"chapitre": {"$eq": chapitre}})
        where = conditions[0] if len(conditions) == 1 else {"$and": conditions}

        raw = self._col.query(
            query_embeddings=[vec],
            n_results=min(top_k, self._col.count()),
            include=["documents", "metadatas", "distances"],
            where=where,
        )

        return [
            RetrievedChunk(
                article_numero=m.get("article_numero", "?"),
                article_titre =m.get("article_titre",  ""),
                breadcrumb    =m.get("breadcrumb",     ""),
                content       =doc,
                page          =int(m.get("page", 0)),
                score         =round(1 - dist, 4),
            )
            for doc, m, dist in zip(
                raw["documents"][0],
                raw["metadatas"][0],
                raw["distances"][0],
            )
        ]


# ──────────────────────────────────────────────────────────────────────────────
# 2. AUGMENTATION
# ──────────────────────────────────────────────────────────────────────────────

def build_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        header = f"--- Article {c.article_numero}"
        if c.article_titre:
            header += f" — {c.article_titre}"
        header += f"  [p.{c.page}]"
        blocks.append(f"{header}\n{c.breadcrumb}\n\n{c.content}")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return USER_TEMPLATE.format(
        question=question,
        context=build_context(chunks),
    )


# ──────────────────────────────────────────────────────────────────────────────
# 3. GENERATION — Ollama (streaming)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    question:    str
    answer:      str
    chunks_used: list[RetrievedChunk]
    latency_ms:  int
    model:       str

    def sources(self) -> str:
        lines = ["Sources :"]
        for c in self.chunks_used:
            titre = f" — {c.article_titre}" if c.article_titre else ""
            lines.append(
                f"  • Art. {c.article_numero}{titre}"
                f"  [p.{c.page}]  [score : {c.score:.0%}]"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        sep = "═" * 60
        return (
            f"\n{sep}\n"
            f"  {self.question}\n"
            f"{sep}\n\n"
            f"{self.answer}\n\n"
            f"{'─'*60}\n"
            f"{self.sources()}\n"
            f"{'─'*60}\n"
            f"  Modèle : {self.model}  |  Latence : {self.latency_ms} ms\n"
            f"{sep}"
        )


class Generator:
    """Génère la réponse via Ollama avec streaming en temps réel."""

    def __init__(self, model: str = OLLAMA_MODEL):
        self._model = model
        self._check_model()

    def _check_model(self):
        """Vérifie que le modèle est disponible localement."""
        try:
            local = [m.model for m in ollama.list().models]
            # Normaliser : "mistral:latest" contient "mistral"
            available = [m.split(":")[0] for m in local]
            if self._model not in available:
                print(f"⚠️   Modèle « {self._model} » non trouvé localement.")
                print(f"    Modèles disponibles : {', '.join(available) or 'aucun'}")
                print(f"    Installez-le : ollama pull {self._model}\n")
        except Exception:
            print("⚠️   Ollama ne répond pas. Lancez : ollama serve\n")

    def generate(
        self,
        question: str,
        chunks:   list[RetrievedChunk],
        stream:   bool = True,
    ) -> RAGResponse:
        """
        Appelle Ollama et stream la réponse token par token.

        Args:
            question : question originale.
            chunks   : articles récupérés par le Retriever.
            stream   : si True, affiche la réponse au fur et à mesure.
        """
        user_prompt = build_prompt(question, chunks)
        t0 = time.time()
        answer_parts: list[str] = []

        if stream:
            print("\n🤖  ", end="", flush=True)
            for part in ollama.chat(
                model=self._model,
                messages=[
                    {"role": "system",  "content": SYSTEM_PROMPT},
                    {"role": "user",    "content": user_prompt},
                ],
                stream=True,
            ):
                token = part["message"]["content"]
                print(token, end="", flush=True)
                answer_parts.append(token)
            print()  # saut de ligne final
        else:
            resp = ollama.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
            )
            answer_parts.append(resp["message"]["content"])

        return RAGResponse(
            question    = question,
            answer      = "".join(answer_parts),
            chunks_used = chunks,
            latency_ms  = int((time.time() - t0) * 1000),
            model       = self._model,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline complet
# ──────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestre Retrieval → Augmentation → Generation.

    Exemple :
        pipeline = RAGPipeline()
        r = pipeline.query("Conditions pour se marier au Sénégal ?")
        print(r.sources())

        # Avec filtre
        r = pipeline.query("Qui exerce la tutelle ?", livre="LIVRE V", top_k=7)
    """

    def __init__(
        self,
        chroma_dir:   Path = CHROMA_DIR,
        embed_model:  str  = EMBED_MODEL,
        ollama_model: str  = OLLAMA_MODEL,
    ):
        self.retriever = Retriever(chroma_dir=chroma_dir, model_name=embed_model)
        self.generator = Generator(model=ollama_model)

    def query(
        self,
        question: str,
        top_k:    int = TOP_K,
        livre:    str | None = None,
        chapitre: str | None = None,
        stream:   bool = True,
        debug:    bool = False,
    ) -> RAGResponse:

        # ── Retrieval ─────────────────────────────────────────────────────────
        chunks = self.retriever.retrieve(
            query=question, top_k=top_k, livre=livre, chapitre=chapitre,
        )

        if not chunks:
            return RAGResponse(
                question="", answer="Aucun article pertinent trouvé.",
                chunks_used=[], latency_ms=0, model=self.generator._model,
            )

        # ── Debug : afficher le prompt avant génération ───────────────────────
        if debug:
            prompt = build_prompt(question, chunks)
            sep = "─" * 60
            print(f"\n{sep}\nDEBUG — SYSTEM\n{sep}\n{SYSTEM_PROMPT}")
            print(f"\n{sep}\nDEBUG — USER PROMPT\n{sep}\n{prompt}\n{sep}\n")

        # ── Génération ────────────────────────────────────────────────────────
        return self.generator.generate(question=question, chunks=chunks, stream=stream)


# ──────────────────────────────────────────────────────────────────────────────
# REPL interactif
# ──────────────────────────────────────────────────────────────────────────────

LIVRES = {
    "1": ("LIVRE PREMIER", "Des personnes"),
    "2": ("LIVRE II",      "Du lien matrimonial"),
    "3": ("LIVRE III",     "De la filiation"),
    "4": ("LIVRE IV",      "De la parenté et de l'alliance"),
    "5": ("LIVRE V",       "Des incapacités"),
    "6": ("LIVRE VI",      "Des régimes matrimoniaux"),
    "7": ("LIVRE VII",     "Des successions ab intestat"),
    "8": ("LIVRE VIII",    "Des libéralités"),
}


def run_repl(pipeline: RAGPipeline, top_k: int, debug: bool):
    print("\n" + "═"*60)
    print("  RAG — Code de la Famille Sénégalais  [Ollama local]")
    print("  Commandes : 'filtre' | 'modele' | 'quit'")
    print("═"*60)

    livre_actif = None

    while True:
        filtre_hint = f" [{livre_actif}]" if livre_actif else ""
        try:
            question = input(f"\n❓{filtre_hint} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋  Au revoir.")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("👋  Au revoir.")
            break

        # ── Changer de filtre livre ───────────────────────────────────────────
        if question.lower() == "filtre":
            print("\n  0 — Tout le Code (pas de filtre)")
            for num, (livre, label) in LIVRES.items():
                print(f"  {num} — {livre} : {label}")
            choix = input("Choix > ").strip()
            if choix == "0":
                livre_actif = None
                print("✅  Filtre désactivé")
            elif choix in LIVRES:
                livre_actif = LIVRES[choix][0]
                print(f"✅  Filtre : {livre_actif}")
            continue

        # ── Changer de modèle Ollama ──────────────────────────────────────────
        if question.lower() == "modele":
            try:
                local = [m.model for m in ollama.list().models]
                print(f"  Modèles installés : {', '.join(local)}")
                choix = input(f"  Modèle actuel : {pipeline.generator._model}\n  Nouveau > ").strip()
                if choix:
                    pipeline.generator._model = choix
                    print(f"✅  Modèle changé : {choix}")
            except Exception as e:
                print(f"❌  {e}")
            continue

        # ── Traitement normal ─────────────────────────────────────────────────
        print(f"\n⚡  Retrieval ({top_k} articles) + génération …", flush=True)
        try:
            response = pipeline.query(
                question=question,
                top_k=top_k,
                livre=livre_actif,
                stream=True,
                debug=debug,
            )
            # La réponse a déjà été streamée ; afficher seulement les sources
            print(f"\n{'─'*60}")
            print(response.sources())
            print(f"{'─'*60}")
            print(f"  Latence : {response.latency_ms} ms  |  Modèle : {response.model}")
        except Exception as e:
            print(f"\n❌  {e}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="RAG local — Code de la Famille (Ollama + ChromaDB)"
    )
    ap.add_argument("--query",        help="Question directe")
    ap.add_argument("--livre",        help="Filtrer sur un livre (ex: 'LIVRE V')")
    ap.add_argument("--chapitre",     help="Filtrer sur un chapitre")
    ap.add_argument("--top-k",        type=int, default=TOP_K)
    ap.add_argument("--ollama-model", default=OLLAMA_MODEL,
                    help=f"Modèle Ollama (défaut: {OLLAMA_MODEL})")
    ap.add_argument("--chroma-dir",   default=str(CHROMA_DIR))
    ap.add_argument("--no-stream",    action="store_true",
                    help="Désactiver le streaming (attendre la réponse complète)")
    ap.add_argument("--debug",        action="store_true",
                    help="Afficher le prompt envoyé au LLM")
    ap.add_argument("--list-models",  action="store_true",
                    help="Lister les modèles Ollama installés et quitter")
    args = ap.parse_args()

    # Lister les modèles disponibles
    if args.list_models:
        try:
            models = ollama.list().models
            print("\nModèles Ollama installés :")
            for m in models:
                size_gb = m.size / 1e9
                print(f"  • {m.model:<30} {size_gb:.1f} GB")
        except Exception:
            print("❌  Ollama ne répond pas. Lancez : ollama serve")
        return

    pipeline = RAGPipeline(
        chroma_dir   = Path(args.chroma_dir),
        ollama_model = args.ollama_model,
    )

    if args.query:
        response = pipeline.query(
            question = args.query,
            top_k    = args.top_k,
            livre    = args.livre,
            chapitre = args.chapitre,
            stream   = not args.no_stream,
            debug    = args.debug,
        )
        if not args.no_stream:
            # Réponse déjà affichée en streaming ; afficher les sources
            print(f"\n{'─'*60}\n{response.sources()}")
            print(f"  Latence : {response.latency_ms} ms")
        else:
            print(response)
    else:
        run_repl(pipeline, top_k=args.top_k, debug=args.debug)


if __name__ == "__main__":
    main()
