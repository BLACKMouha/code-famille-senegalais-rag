"""
Code de la Famille — Module de Chunking pour RAG
=================================================
Transforme le JSON structuré (issu de code_famille_extractor.py) en chunks
prêts pour l'embedding, avec enrichissement du contexte hiérarchique.

Stratégie de chunking :
  • Chunk principal   : 1 article = 1 chunk  (cas standard, ~95% des articles)
  • Chunk sous-divisé : articles > MAX_CHARS sont découpés en blocs de paragraphes
    tout en conservant le contexte de l'article parent dans chaque sous-chunk
  • Chunk fusionné    : articles très courts (< MIN_CHARS) sont regroupés
    avec le suivant si ils partagent le même chapitre

Chaque chunk expose :
  - chunk_id       : identifiant unique reproductible (hash stable)
  - text           : texte à embedder (contexte + contenu)
  - content        : contenu brut de l'article (pour affichage)
  - metadata       : toutes les métadonnées pour le filtrage et la citation

Usage :
    python chunker.py code_famille.json [--output chunks.json] [--stats]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Paramètres de chunking
# ──────────────────────────────────────────────────────────────────────────────

MIN_CHARS = 60     # En dessous : fusionner avec l'article suivant du même chapitre
MAX_CHARS = 1200   # Au dessus  : sous-diviser en blocs de paragraphes


# ──────────────────────────────────────────────────────────────────────────────
# Structure d'un chunk
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    chunk_id:    str            # SHA-1 court du texte enrichi (stable et reproductible)
    text:        str            # Texte à embedder : contexte hiérarchique + contenu
    content:     str            # Contenu brut (pour affichage dans la réponse RAG)
    metadata:    dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ──────────────────────────────────────────────────────────────────────────────
# Nettoyage du texte
# ──────────────────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """
    Nettoie les artefacts résiduels de l'extraction PDF :
      - Mots coupés dont la seconde partie a fusionné dans le titre ou le texte
      - Espaces multiples
      - Sauts de ligne superflus
    """
    # Coller les restes de coupure de fin de colonne dans les titres
    # ex: "Preuve de l'état des per-" + texte commençant par "sonnes …"
    # → le nettoyage se fait ici sur le texte final
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _merge_broken_title_and_text(titre: str, texte: str) -> tuple[str, str]:
    """
    Cas : le titre a été coupé en fin de colonne et sa fin se trouve au début
    du texte. Ex : titre="Preuve de l'état des per-", texte="sonnes L'état…"

    Détecte ce cas (titre finit par '-' OU texte commence par une minuscule)
    et recolle proprement.
    """
    if titre.endswith("-"):
        # Le titre est coupé, la fin est au début du texte
        # Extraire le premier mot du texte (jusqu'au 1er espace)
        parts = texte.split(" ", 1)
        titre_complet = titre[:-1] + parts[0]
        texte_reste   = parts[1] if len(parts) > 1 else ""
        return titre_complet, texte_reste

    # Cas où le texte commence par une minuscule (continuation du titre)
    if texte and texte[0].islower():
        parts = texte.split(" ", 1)
        titre_complet = titre + parts[0]
        texte_reste   = parts[1] if len(parts) > 1 else ""
        return titre_complet, texte_reste

    return titre, texte


# ──────────────────────────────────────────────────────────────────────────────
# Construction du contexte hiérarchique
# ──────────────────────────────────────────────────────────────────────────────

def _build_breadcrumb(sec: dict) -> str:
    """
    Construit un fil d'Ariane lisible.
    Ex: "LIVRE II — DU LIEN MATRIMONIAL > CHAPITRE II — DIVORCE > SECTION I"
    """
    parts = []

    livre = sec.get("livre", "")
    titre_livre = sec.get("titre_livre", "")
    if livre:
        parts.append(f"{livre} — {titre_livre}".rstrip(" —") if titre_livre else livre)

    chapitre = sec.get("chapitre", "")
    titre_chapitre = sec.get("titre_chapitre", "")
    if chapitre:
        parts.append(f"{chapitre} — {titre_chapitre}".rstrip(" —") if titre_chapitre else chapitre)

    section = sec.get("section", "")
    if section:
        parts.append(section)

    sous_section = sec.get("sous_section", "")
    if sous_section:
        parts.append(sous_section)

    paragraphe = sec.get("paragraphe", "")
    if paragraphe:
        parts.append(paragraphe)

    return " > ".join(p for p in parts if p)


def _build_enriched_text(
    breadcrumb: str,
    article_num: int | str,
    titre: str,
    content: str,
    sub_index: int | None = None,
    sub_total: int | None = None,
) -> str:
    """
    Assemble le texte final à embedder.

    Format :
        [Contexte] LIVRE II — DU LIEN MATRIMONIAL > CHAPITRE II — DIVORCE
        [Article 166] Causes du divorce
        Le divorce peut être prononcé : …
    """
    lines = []
    if breadcrumb:
        lines.append(f"[Contexte] {breadcrumb}")

    art_label = f"[Article {article_num}]"
    if sub_index is not None:
        art_label += f" (partie {sub_index}/{sub_total})"
    if titre:
        art_label += f" {titre}"
    lines.append(art_label)

    lines.append(content)
    return "\n".join(lines)


def _make_chunk_id(text: str) -> str:
    """SHA-1 court (12 hex chars) — stable pour un même texte."""
    return hashlib.sha1(text.encode()).hexdigest()[:12]


# ──────────────────────────────────────────────────────────────────────────────
# Sous-découpage des articles longs
# ──────────────────────────────────────────────────────────────────────────────

def _split_long_article(texte: str, max_chars: int = MAX_CHARS) -> list[str]:
    """
    Divise un article long en blocs cohérents en respectant les frontières
    de paragraphes (double saut de ligne) ou de listes (lignes commençant
    par un numéro/tiret).

    Retourne une liste de blocs dont chacun fait < max_chars.
    """
    # Découper sur les séparateurs naturels
    separators = [
        r'\n\n',                        # Paragraphes
        r'(?<=\.) (?=[A-ZÀÂÉÈÊ])',      # Fin de phrase + majuscule
        r'(?<=;) ',                     # Point-virgule (listes)
    ]

    blocks = [texte]
    for sep in separators:
        new_blocks = []
        for block in blocks:
            if len(block) <= max_chars:
                new_blocks.append(block)
            else:
                parts = re.split(sep, block)
                # Regrouper les parties trop courtes avec la suivante
                merged = []
                current = ""
                for part in parts:
                    if len(current) + len(part) + 1 <= max_chars:
                        current = (current + " " + part).strip() if current else part
                    else:
                        if current:
                            merged.append(current)
                        current = part
                if current:
                    merged.append(current)
                new_blocks.extend(merged)
        blocks = new_blocks
        if all(len(b) <= max_chars for b in blocks):
            break

    return [b.strip() for b in blocks if b.strip()]


# ──────────────────────────────────────────────────────────────────────────────
# Moteur de chunking principal
# ──────────────────────────────────────────────────────────────────────────────

def build_chunks(data: dict) -> list[Chunk]:
    """
    Produit la liste complète des chunks à partir du JSON extrait.

    Logique :
      1. Parcourir chaque section et chaque article
      2. Nettoyer et recoller les titres coupés
      3. Décider de la stratégie : chunk simple / sous-découpage / fusion
      4. Construire le texte enrichi + les métadonnées
    """
    chunks: list[Chunk] = []
    pending_merge: dict | None = None   # article court en attente de fusion

    for sec in data["structure"]:
        breadcrumb = _build_breadcrumb(sec)

        # Métadonnées communes à toute la section
        base_meta = {
            "livre":           sec.get("livre", ""),
            "titre_livre":     sec.get("titre_livre", ""),
            "chapitre":        sec.get("chapitre", ""),
            "titre_chapitre":  sec.get("titre_chapitre", ""),
            "section":         sec.get("section", ""),
            "sous_section":    sec.get("sous_section", ""),
            "paragraphe":      sec.get("paragraphe", ""),
            "breadcrumb":      breadcrumb,
        }

        articles = sec.get("articles", [])

        for i, art in enumerate(articles):
            # ── 1. Nettoyage ─────────────────────────────────────────────────
            titre  = _clean(art.get("titre", ""))
            texte  = _clean(art.get("texte", ""))
            numero = art.get("numero")
            page   = art.get("page", 0)

            titre, texte = _merge_broken_title_and_text(titre, texte)

            # Détecter les articles abrogés (contenu non normatif)
            is_abroge = bool(re.search(r'abrog', titre + texte, re.IGNORECASE))

            # ── 2. Fusion des articles très courts ───────────────────────────
            if pending_merge is not None:
                # On fusionne le pending avec l'article courant s'ils sont
                # dans le même chapitre ; sinon on flush le pending tel quel
                same_chap = (pending_merge["chapitre"] == sec.get("chapitre", ""))
                if same_chap and not is_abroge:
                    texte = pending_merge["texte"] + " — " + texte
                    # Conserver le numéro du premier article du groupe
                else:
                    chunks.append(_make_single_chunk(pending_merge, base_meta))
                pending_merge = None

            content_len = len(texte)

            # ── 3a. Article court → mise en attente de fusion ────────────────
            if content_len < MIN_CHARS and not is_abroge:
                pending_merge = {
                    "numero": numero, "titre": titre, "texte": texte,
                    "page": page, "breadcrumb": breadcrumb, "chapitre": sec.get("chapitre", ""),
                    **base_meta,
                }
                # Si c'est le dernier article de la section, flush immédiat
                if i == len(articles) - 1:
                    chunks.append(_make_single_chunk(pending_merge, base_meta))
                    pending_merge = None
                continue

            # ── 3b. Article long → sous-découpage ────────────────────────────
            if content_len > MAX_CHARS:
                blocks = _split_long_article(texte)
                for idx, block in enumerate(blocks, 1):
                    enriched = _build_enriched_text(
                        breadcrumb, numero, titre, block,
                        sub_index=idx, sub_total=len(blocks)
                    )
                    chunk = Chunk(
                        chunk_id = _make_chunk_id(enriched),
                        text     = enriched,
                        content  = block,
                        metadata = {
                            **base_meta,
                            "article_numero": numero,
                            "article_titre":  titre,
                            "page":           page,
                            "is_abroge":      is_abroge,
                            "sub_chunk":      True,
                            "sub_index":      idx,
                            "sub_total":      len(blocks),
                            "char_count":     len(block),
                        },
                    )
                    chunks.append(chunk)
                continue

            # ── 3c. Chunk simple (cas standard) ──────────────────────────────
            enriched = _build_enriched_text(breadcrumb, numero, titre, texte)
            chunk = Chunk(
                chunk_id = _make_chunk_id(enriched),
                text     = enriched,
                content  = texte,
                metadata = {
                    **base_meta,
                    "article_numero": numero,
                    "article_titre":  titre,
                    "page":           page,
                    "is_abroge":      is_abroge,
                    "sub_chunk":      False,
                    "char_count":     content_len,
                },
            )
            chunks.append(chunk)

    # Flush du dernier pending_merge s'il reste
    if pending_merge is not None:
        chunks.append(_make_single_chunk(pending_merge, pending_merge))

    return chunks


def _make_single_chunk(art_dict: dict, meta: dict) -> Chunk:
    """Crée un chunk simple depuis un dictionnaire d'article."""
    numero = art_dict["numero"]
    titre  = art_dict["titre"]
    texte  = art_dict["texte"]
    page   = art_dict.get("page", 0)
    bc     = art_dict.get("breadcrumb", meta.get("breadcrumb", ""))
    is_ab  = bool(re.search(r'abrog', titre + texte, re.IGNORECASE))

    enriched = _build_enriched_text(bc, numero, titre, texte)
    return Chunk(
        chunk_id = _make_chunk_id(enriched),
        text     = enriched,
        content  = texte,
        metadata = {
            **{k: meta.get(k, "") for k in [
                "livre", "titre_livre", "chapitre", "titre_chapitre",
                "section", "sous_section", "paragraphe", "breadcrumb",
            ]},
            "article_numero": numero,
            "article_titre":  titre,
            "page":           page,
            "is_abroge":      is_ab,
            "sub_chunk":      False,
            "char_count":     len(texte),
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# Statistiques et aperçu
# ──────────────────────────────────────────────────────────────────────────────

def print_stats(chunks: list[Chunk]):
    sizes = [c.metadata["char_count"] for c in chunks]
    sub   = [c for c in chunks if c.metadata.get("sub_chunk")]
    abr   = [c for c in chunks if c.metadata.get("is_abroge")]

    sizes_sorted = sorted(sizes)
    n = len(sizes_sorted)

    print(f"\n{'═'*58}")
    print(f"  Chunking — Statistiques")
    print(f"{'═'*58}")
    print(f"  Chunks total         : {len(chunks)}")
    print(f"  Sous-chunks (longs)  : {len(sub)}")
    print(f"  Articles abrogés     : {len(abr)}")
    print(f"{'─'*58}")
    print(f"  Taille min           : {min(sizes)} chars")
    print(f"  Taille max           : {max(sizes)} chars")
    print(f"  Médiane              : {sizes_sorted[n//2]} chars")
    print(f"  Moyenne              : {sum(sizes)//len(sizes)} chars")
    print(f"  p25                  : {sizes_sorted[n//4]} chars")
    print(f"  p75                  : {sizes_sorted[3*n//4]} chars")
    print(f"{'─'*58}")

    # Distribution par livre
    from collections import Counter
    livres = Counter(c.metadata.get("livre","?") for c in chunks)
    print(f"\n  Distribution par Livre :")
    for livre, count in sorted(livres.items()):
        print(f"    {livre:<25}  {count:>4} chunks")
    print(f"{'═'*58}\n")


def print_sample(chunks: list[Chunk], n: int = 3):
    """Affiche quelques exemples de chunks enrichis."""
    import random
    samples = random.sample(chunks, min(n, len(chunks)))
    for c in samples:
        print(f"\n{'─'*58}")
        print(f"chunk_id : {c.chunk_id}")
        print(f"chars    : {c.metadata['char_count']}")
        print(f"page     : {c.metadata['page']}")
        print(f"\n[TEXTE ENRICHI À EMBEDDER]\n{c.text[:500]}{'…' if len(c.text)>500 else ''}")


# ──────────────────────────────────────────────────────────────────────────────
# API publique
# ──────────────────────────────────────────────────────────────────────────────

def chunk_document(json_path: str | Path, output_path: str | Path | None = None) -> list[Chunk]:
    """
    Point d'entrée principal.
    Charge le JSON extrait, produit les chunks et (optionnellement) sauvegarde.

    Returns:
        Liste de Chunk prêts pour l'embedding.
    """
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    chunks = build_chunks(data)

    if output_path:
        out = Path(output_path)
        with open(out, "w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in chunks], f, ensure_ascii=False, indent=2)

    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Chunking du Code de la Famille pour pipeline RAG."
    )
    ap.add_argument("json", help="Fichier JSON produit par code_famille_extractor.py")
    ap.add_argument("-o", "--output", default="chunks.json",
                    help="Fichier JSON de sortie (défaut : chunks.json)")
    ap.add_argument("--stats",  action="store_true", help="Afficher les statistiques")
    ap.add_argument("--sample", action="store_true", help="Afficher 3 exemples de chunks")
    args = ap.parse_args()

    print(f"⏳  Chunking de « {args.json} » …", flush=True)
    chunks = chunk_document(args.json, args.output)
    print(f"✅  {len(chunks)} chunks écrits dans : {args.output}\n")

    if args.stats:
        print_stats(chunks)

    if args.sample:
        print_sample(chunks)


if __name__ == "__main__":
    main()
