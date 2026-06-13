"""
Code de la Famille Sénégalais — Extracteur PDF
================================================
Extrait un PDF juridique en 3 colonnes en reconstituant :
  - La hiérarchie légale : LIVRE > CHAPITRE > SECTION > Paragraphe > Article
  - L'ordre de lecture correct (colonne 1 → 2 → 3)
  - Le texte complet de chaque article avec sa reconstitution des mots coupés

Usage :
    python code_famille_extractor.py <input.pdf> [options]

Options :
    -o, --output FILE    Fichier JSON de sortie (défaut : code_famille.json)
    --pages N-M          Traiter uniquement les pages N à M (1-based)
    --search TERME       Recherche un terme après extraction
    --include-toc        Inclure les pages de table des matières

Sortie JSON :
    {
      "metadata": { ... },
      "structure": [
        {
          "livre": "LIVRE PREMIER",
          "titre_livre": "DES PERSONNES",
          "chapitre": "CHAPITRE I",
          "titre_chapitre": "DU NOM",
          "section": "SECTION I",
          "sous_section": "",
          "paragraphe": "Paragraphe I",
          "articles": [
            {
              "numero": 1,
              "titre": "Du nom de famille",
              "texte": "Toute personne physique...",
              "page": 7
            }
          ]
        }
      ]
    }
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pdfplumber


# ──────────────────────────────────────────────────────────────────────────────
# Configuration mise en page (A4, 595×842 pts)
# ──────────────────────────────────────────────────────────────────────────────

# Zone de contenu — on ignore l'en-tête (logo CODE DE LA FAMILLE + Sénégalais)
CONTENT_TOP    = 130   # pts depuis le haut
CONTENT_BOTTOM = 820   # pts depuis le haut

# Les 3 colonnes (déterminées empiriquement : gaps à ~215 et ~372)
COLUMN_BOUNDARIES = [
    (0,   222),   # Colonne 1
    (222, 370),   # Colonne 2
    (370, 600),   # Colonne 3
]

# Pages de table des matières (0-indexed) : pages 1 à 6
TOC_PAGE_RANGE = range(0, 6)


# ──────────────────────────────────────────────────────────────────────────────
# Patterns de la hiérarchie juridique (MAJUSCULES obligatoires pour les titres)
# ──────────────────────────────────────────────────────────────────────────────

# Strict : ne reconnaît que les formes en majuscules (évite les faux positifs
# dans le corps des articles)
RE_LIVRE      = re.compile(r'^LIVRE\s+(PREMIER|[IVX]+)\b')
RE_TITRE      = re.compile(r'^TITRE\s+(PREMIER|[IVX]+)\b')
RE_CHAPITRE   = re.compile(r'^CHAPITRE\s+(PREMIER|[IVX]+)\b')
RE_SECTION    = re.compile(r'^SECTION\s+([IVX]+)\b')
RE_SOUS_SEC   = re.compile(r'^SOUS[- ]SECTION\s+', re.IGNORECASE)
RE_PARAGRAPHE = re.compile(r'^Paragraphe\s+(PREMIER|[IVX]+|\d+)\b', re.IGNORECASE)
RE_ARTICLE    = re.compile(r'^Article\s+(premier|\d+)\s*$', re.IGNORECASE)
RE_PAGE_NUM   = re.compile(r'^\d{1,3}$')


# ──────────────────────────────────────────────────────────────────────────────
# Structures de données
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Article:
    numero: int | str
    titre: str = ""
    texte: str = ""
    page: int = 0


@dataclass
class Section:
    livre: str = ""
    titre_livre: str = ""
    titre_section: str = ""    # titre après LIVRE X (ex: "DES PERSONNES")
    chapitre: str = ""
    titre_chapitre: str = ""
    section: str = ""
    sous_section: str = ""
    paragraphe: str = ""
    articles: list[Article] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# Extraction des colonnes avec repositionnement spatial
# ──────────────────────────────────────────────────────────────────────────────

def extract_columns(page) -> list[list[str]]:
    """
    Filtre les mots de la zone de contenu et les répartit dans les 3 colonnes.
    Retourne une liste de 3 listes de lignes (haut → bas pour chaque colonne).
    """
    words = [
        w for w in page.extract_words(x_tolerance=3, y_tolerance=3, keep_blank_chars=False)
        if CONTENT_TOP < w["top"] < CONTENT_BOTTOM
    ]

    col_words: list[list] = [[] for _ in COLUMN_BOUNDARIES]
    for w in words:
        cx = (w["x0"] + w["x1"]) / 2
        for idx, (lo, hi) in enumerate(COLUMN_BOUNDARIES):
            if lo <= cx < hi:
                col_words[idx].append(w)
                break

    return [_words_to_lines(col) for col in col_words]


def _words_to_lines(words: list, y_tolerance: float = 4.0) -> list[str]:
    """Regroupe les mots en lignes selon leur ordonnée (avec tolérance)."""
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: (round(w["top"] / y_tolerance), w["x0"]))
    lines, cur_y, cur_line = [], None, []
    for w in words_sorted:
        y_bucket = round(w["top"] / y_tolerance)
        if cur_y is None or y_bucket != cur_y:
            if cur_line:
                lines.append(" ".join(cur_line))
            cur_line, cur_y = [w["text"]], y_bucket
        else:
            cur_line.append(w["text"])
    if cur_line:
        lines.append(" ".join(cur_line))
    return lines


# ──────────────────────────────────────────────────────────────────────────────
# Parseur de hiérarchie juridique
# ──────────────────────────────────────────────────────────────────────────────

class LegalParser:
    """
    Consomme le flux de lignes et construit la hiérarchie :
    LIVRE > TITRE > CHAPITRE > SECTION > SOUS-SECTION > PARAGRAPHE > ARTICLE

    Gestion des cas délicats :
    - Titres multi-lignes (continuent après la ligne de structure)
    - Mots coupés en fin de colonne (trait d'union)
    - Pages qui commencent au milieu d'un article existant
    - "Article premier" → numéro 1
    """

    def __init__(self):
        self.sections: list[Section] = []
        self._cur = Section()
        self._article: Article | None = None
        self._art_lines: list[str] = []
        # Drapeaux pour capturer les titres multi-lignes
        self._expect_livre_title = False
        self._expect_chapitre_title = False

    # ── API publique ──────────────────────────────────────────────────────────

    def feed_line(self, raw: str, page_num: int):
        line = raw.strip()
        if not line or RE_PAGE_NUM.match(line):
            return

        # ── LIVRE ────────────────────────────────────────────────────────────
        if RE_LIVRE.match(line):
            self._flush_article()
            self._flush_section()
            self._cur = Section(livre=line)
            self._expect_livre_title = True
            self._expect_chapitre_title = False
            return

        # Titre du livre (1re ligne non-structurelle après "LIVRE X")
        if self._expect_livre_title:
            if not any(p.match(line) for p in [RE_TITRE, RE_CHAPITRE, RE_SECTION,
                                                RE_ARTICLE, RE_PARAGRAPHE, RE_SOUS_SEC]):
                self._cur.titre_livre = line
                self._expect_livre_title = False
                return
            self._expect_livre_title = False

        # ── TITRE ────────────────────────────────────────────────────────────
        if RE_TITRE.match(line):
            self._flush_article()
            self._cur.section = ""
            self._cur.sous_section = ""
            self._cur.paragraphe = ""
            # titre_section reste vide; sera renseigné sur la ligne suivante
            self._cur.titre_section = line
            return

        # ── CHAPITRE ─────────────────────────────────────────────────────────
        if RE_CHAPITRE.match(line):
            self._flush_article()
            self._flush_section()
            self._cur = Section(
                livre=self._cur.livre,
                titre_livre=self._cur.titre_livre,
                titre_section=self._cur.titre_section,
                chapitre=line,
            )
            self._expect_chapitre_title = True
            self._expect_livre_title = False
            return

        # Titre du chapitre (1re ligne non-structurelle après "CHAPITRE X")
        if self._expect_chapitre_title:
            if not any(p.match(line) for p in [RE_SECTION, RE_ARTICLE, RE_PARAGRAPHE,
                                                RE_SOUS_SEC, RE_CHAPITRE, RE_TITRE]):
                self._cur.titre_chapitre = line
                self._expect_chapitre_title = False
                return
            self._expect_chapitre_title = False

        # ── SECTION ──────────────────────────────────────────────────────────
        if RE_SECTION.match(line):
            self._flush_article()
            self._flush_section()
            self._cur = Section(
                livre=self._cur.livre,
                titre_livre=self._cur.titre_livre,
                titre_section=self._cur.titre_section,
                chapitre=self._cur.chapitre,
                titre_chapitre=self._cur.titre_chapitre,
                section=line,
            )
            self._expect_chapitre_title = False
            return

        # ── SOUS-SECTION ─────────────────────────────────────────────────────
        if RE_SOUS_SEC.match(line):
            self._flush_article()
            self._flush_section()
            self._cur = Section(
                livre=self._cur.livre,
                titre_livre=self._cur.titre_livre,
                titre_section=self._cur.titre_section,
                chapitre=self._cur.chapitre,
                titre_chapitre=self._cur.titre_chapitre,
                section=self._cur.section,
                sous_section=line,
            )
            return

        # ── PARAGRAPHE ───────────────────────────────────────────────────────
        if RE_PARAGRAPHE.match(line):
            self._flush_article()
            self._cur.paragraphe = line
            return

        # ── ARTICLE ──────────────────────────────────────────────────────────
        m = RE_ARTICLE.match(line)
        if m:
            self._flush_article()
            raw_num = m.group(1)
            num = 1 if raw_num.lower() == "premier" else int(raw_num)
            self._article = Article(numero=num, page=page_num)
            self._art_lines = []
            return

        # ── Corps d'article ───────────────────────────────────────────────────
        if self._article is not None:
            if not self._article.titre:
                self._article.titre = line
            else:
                self._art_lines.append(line)
            return

    def _flush_article(self):
        if self._article is not None:
            self._article.texte = _join_hyphenated(self._art_lines)
            self._cur.articles.append(self._article)
            self._article = None
            self._art_lines = []

    def _flush_section(self):
        if self._cur.articles:
            self.sections.append(self._cur)

    def finalize(self) -> list[Section]:
        self._flush_article()
        self._flush_section()
        return self.sections


def _join_hyphenated(lines: list[str]) -> str:
    """
    Reconstitue le texte en collant les syllabes coupées (trait d'union en fin de ligne).
    Préserve les sauts de paragraphe (lignes vides).
    """
    result = []
    for line in lines:
        line = line.strip()
        if not line:
            if result and result[-1] != "\n":
                result.append("\n")
        elif line.endswith("-"):
            result.append(line[:-1])        # coller directement avec le mot suivant
        else:
            result.append(line + " ")
    return "".join(result).strip()


# ──────────────────────────────────────────────────────────────────────────────
# Extraction principale
# ──────────────────────────────────────────────────────────────────────────────

def extract_pdf(
    pdf_path: str | Path,
    page_range: tuple[int, int] | None = None,
    skip_toc: bool = True,
) -> dict:
    """
    Extrait l'intégralité du Code de la Famille en respectant
    l'architecture 3 colonnes et la hiérarchie juridique.

    Args:
        pdf_path:   Chemin vers le PDF.
        page_range: Tuple (début, fin) en numérotation 1-based, inclus.
                    None = traiter tout le document.
        skip_toc:   Si True, ignore les pages 1–6 (table des matières).

    Returns:
        dict avec les clés "metadata" et "structure".
    """
    pdf_path = Path(pdf_path)
    parser = LegalParser()

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        start = max(0, (page_range[0] - 1) if page_range else 0)
        end   = min(total_pages, page_range[1] if page_range else total_pages)

        pages_processed = 0
        for pg_idx in range(start, end):
            if skip_toc and pg_idx in TOC_PAGE_RANGE:
                continue

            page = pdf.pages[pg_idx]
            page_num = pg_idx + 1

            for col_lines in extract_columns(page):
                for line in col_lines:
                    parser.feed_line(line, page_num)

            pages_processed += 1

    sections = parser.finalize()

    return {
        "metadata": {
            "source": pdf_path.name,
            "total_pages_pdf": total_pages,
            "pages_processed": pages_processed,
            "total_sections": len(sections),
            "total_articles": sum(len(s.articles) for s in sections),
        },
        "structure": [asdict(s) for s in sections],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Utilitaires de consultation
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(result: dict):
    """Affiche un résumé lisible de l'extraction."""
    meta = result["metadata"]
    print(f"\n{'═'*62}")
    print(f"  Code de la Famille Sénégalais — Extraction terminée")
    print(f"{'═'*62}")
    print(f"  Fichier        : {meta['source']}")
    print(f"  Pages PDF      : {meta['total_pages_pdf']}")
    print(f"  Pages traitées : {meta['pages_processed']}")
    print(f"  Sections       : {meta['total_sections']}")
    print(f"  Articles       : {meta['total_articles']}")
    print(f"{'═'*62}\n")

    cur_livre = cur_chapitre = None
    for sec in result["structure"]:
        if sec["livre"] != cur_livre:
            cur_livre = sec["livre"]
            label = sec["livre"]
            if sec["titre_livre"]:
                label += f" — {sec['titre_livre']}"
            print(f"\n📕  {label}")
            cur_chapitre = None

        chap_key = (sec["chapitre"], sec["titre_chapitre"])
        if chap_key != cur_chapitre:
            cur_chapitre = chap_key
            n = len(sec["articles"])
            label = sec["chapitre"]
            if sec["titre_chapitre"]:
                label += f" — {sec['titre_chapitre']}"
            print(f"   📑  {label}  ({n} art.)")


def get_article(result: dict, numero: int) -> dict | None:
    """Récupère un article par son numéro."""
    for sec in result["structure"]:
        for art in sec["articles"]:
            if art["numero"] == numero:
                return {**art, "contexte": {
                    "livre": sec["livre"],
                    "titre_livre": sec["titre_livre"],
                    "chapitre": sec["chapitre"],
                    "titre_chapitre": sec["titre_chapitre"],
                    "section": sec["section"],
                    "paragraphe": sec["paragraphe"],
                }}
    return None


def search_articles(result: dict, query: str) -> list[dict]:
    """
    Recherche plein-texte dans les articles (titre + texte).
    Retourne les occurrences avec un extrait contextuel.
    """
    q = query.lower()
    hits = []
    for sec in result["structure"]:
        for art in sec["articles"]:
            haystack = (art["titre"] + " " + art["texte"]).lower()
            if q in haystack:
                hits.append({
                    "article": art["numero"],
                    "titre": art["titre"],
                    "page": art["page"],
                    "livre": f"{sec['livre']} — {sec['titre_livre']}".strip(" —"),
                    "chapitre": f"{sec['chapitre']} — {sec['titre_chapitre']}".strip(" —"),
                    "section": sec["section"],
                    "extrait": _snippet(art["texte"], q),
                })
    return hits


def _snippet(text: str, query: str, ctx: int = 140) -> str:
    idx = text.lower().find(query)
    if idx == -1:
        return text[:ctx] + ("…" if len(text) > ctx else "")
    s = max(0, idx - ctx // 2)
    e = min(len(text), idx + ctx // 2)
    out = text[s:e]
    if s > 0: out = "…" + out
    if e < len(text): out += "…"
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Interface en ligne de commande
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Extrait le Code de la Famille sénégalais (PDF 3 colonnes) vers JSON."
    )
    ap.add_argument("pdf", help="Chemin vers le fichier PDF source")
    ap.add_argument("-o", "--output", default="code_famille.json",
                    help="Fichier JSON de sortie (défaut : code_famille.json)")
    ap.add_argument("--pages", metavar="N-M",
                    help="Traiter uniquement les pages N à M (ex: 8-50)")
    ap.add_argument("--search", metavar="TERME",
                    help="Rechercher un terme dans les articles extraits")
    ap.add_argument("--article", type=int, metavar="N",
                    help="Afficher l'article numéro N")
    ap.add_argument("--include-toc", action="store_true",
                    help="Inclure les pages de table des matières")
    args = ap.parse_args()

    page_range = None
    if args.pages:
        try:
            a, b = args.pages.split("-")
            page_range = (int(a), int(b))
        except Exception:
            print(f"❌  Format --pages invalide : {args.pages}. Attendu : N-M", file=sys.stderr)
            sys.exit(1)

    print(f"⏳  Extraction de « {args.pdf} » …", flush=True)
    result = extract_pdf(args.pdf, page_range=page_range, skip_toc=not args.include_toc)

    out_path = Path(args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print_summary(result)
    print(f"✅  JSON écrit dans : {out_path}\n")

    if args.article:
        art = get_article(result, args.article)
        if art:
            print(f"📄  Article {art['numero']} — {art['titre']}  [p.{art['page']}]")
            print(f"    {art['contexte']['livre']} > {art['contexte']['chapitre']}")
            if art['contexte']['section']:
                print(f"    {art['contexte']['section']}")
            print(f"\n    {art['texte']}\n")
        else:
            print(f"Article {args.article} non trouvé.")

    if args.search:
        print(f"🔍  Recherche : « {args.search} »")
        hits = search_articles(result, args.search)
        if not hits:
            print("    Aucun résultat.")
        for h in hits[:15]:
            print(f"\n  Art. {h['article']} — {h['titre']}  [p.{h['page']}]")
            print(f"  {h['livre']} > {h['chapitre']}")
            if h["section"]:
                print(f"  {h['section']}")
            print(f"  {h['extrait']}")


if __name__ == "__main__":
    main()
