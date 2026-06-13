# Les étapes pour mettre en place un RAG

Un système RAG (Retrieval-Augmented Generation) se construit en deux grandes phases : **l'indexation** (offline) et **la requête** (online).

---

## Phase 1 — Indexation (préparation de la base de connaissance)

**1. Chargement et nettoyage des documents**
C'est exactement ce que fait votre extracteur : récupérer le texte structuré depuis le PDF. Pour le Code de la Famille, vous avez déjà le JSON avec 852 articles bien délimités.

**2. Chunking (découpage en morceaux)**
Diviser le contenu en unités cohérentes à indexer. Votre cas est idéal : chaque article est un chunk naturel. On peut enrichir chaque chunk avec son contexte hiérarchique (Livre + Chapitre + Section) pour améliorer la pertinence.

**3. Génération des embeddings**
Transformer chaque chunk en vecteur numérique via un modèle d'embedding *`dangvantuan/sentence-camembert-large`*. Ce vecteur capture le sens sémantique du texte.

**4. Stockage dans une base vectorielle**
Persister les vecteurs dans une vector store : `Chroma`. Chaque entrée stocke le vecteur + le texte original + les métadonnées (numéro d'article, livre, chapitre, page).

---

## Phase 2 — Requête (à chaque question utilisateur)

**5. Embedding de la question**
La question de l'utilisateur est transformée en vecteur avec le même modèle d'embedding.

**6. Recherche par similarité (Retrieval)**
La base vectorielle retourne les K chunks les plus proches sémantiquement (ex: les 5 articles les plus pertinents). On peut combiner avec une recherche lexicale (BM25) — c'est le  *hybrid search* .

**7. Construction du prompt (Augmentation)**
Les chunks récupérés sont injectés dans le prompt envoyé au LLM, avec la question de l'utilisateur.

**8. Génération de la réponse**
Le LLM (Claude, GPT, etc.) génère une réponse en se basant sur les extraits fournis, avec possibilité de citer les sources.

---

## Appliqué à votre projet

Grâce à votre extracteur, vous avez une base idéale. Les prochaines étapes concrètes seraient :

```text
code_famille.json
       ↓
Enrichir chaque chunk  →  "Article 155 [LIVRE II — Divorce]  : …"
       ↓
Embeddings (dangvantuan/sentence-camembert-large)
       ↓
Vector store (Chroma local)
       ↓
API de questions  →  "Quelles sont les conditions du divorce ?"
       ↓
Réponse citant les articles pertinents
```
