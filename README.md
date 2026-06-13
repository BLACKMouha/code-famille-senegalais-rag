# RAG — Code de la Famille Sénégalais

Système de questions-réponses juridiques sur le  **Code de la Famille sénégalais** , entièrement local et gratuit.

Posez une question en français — le pipeline retrouve les articles pertinents par similarité sémantique, puis génère une réponse sourcée avec citations précises.

**Stack :** `pdfplumber` · `ChromaDB` · `sentence-transformers` · `Ollama` · `FastAPI`

**Zéro clé API. Zéro Docker. Zéro cloud.**

---

## Architecture

```
extracting/   →   chunking/   →   embedding/   →   pipeline/
  PDF brut         Chunks JSON      ChromaDB         RAG + Web UI
```

Le dépôt est organisé en quatre étapes correspondant au pipeline RAG complet :

```
.
├── extracting/                   # Étape 1 — Extraction du PDF
│   ├── CODE_FAMILLE.pdf
│   ├── code_famille_extractor.py
│   └── requirements.txt
│
├── chunking/                     # Étape 2 — Découpage en chunks
│   └── chunker.py
│
├── embedding/                    # Étape 3 — Embeddings + indexation
│   ├── embed.py
│   └── chroma_db/                # Base vectorielle persistante (générée)
│
├── pipeline/                     # Étape 4 — RAG + interface web
│   ├── rag_pipeline_free.py      # Pipeline CLI (REPL interactif)
│   ├── app.py                    # Serveur FastAPI + UI web
│   └── general_pipeline.md
│
└── resources/                    # Artefacts générés
    ├── code_famille.json         # Articles extraits (structurés)
    └── chunks.json              # Chunks enrichis prêts à embedder
```

---

## Prérequis

* Python 3.10+
* [Ollama](https://ollama.com/) installé et en cours d'exécution

---

## Installation

**1. Cloner le dépôt**

```bash
git clone https://github.com/BLACKMouha/code-famille-senegalais-rag.git
cd rag
```

**2. Installer les dépendances Python**

```bash
pip install pdfplumber chromadb sentence-transformers ollama fastapi "uvicorn[standard]"
```

**3. Installer Ollama et télécharger un modèle**

```bash
# Installer Ollama (Linux / macOS)
curl -fsSL https://ollama.com/install.sh | sh

# Télécharger un modèle (choisir selon la RAM disponible)
ollama pull mistral       # recommandé — ~4 GB, bon français
ollama pull qwen2.5       # alternatif  — ~2 GB, compact
# La version utilisée dans le RAG est llama3.2 que vous pouvez modifier directement dans le fichier rag_pipeline_free.py avec la variable OLLAMA_MODEL
```

| Modèle      | Taille | RAM min | Qualité français |
| ------------ | ------ | ------- | ------------------ |
| `mistral`  | 4 GB   | 8 GB    | ✅ bon             |
| `qwen2.5`  | 2 GB   | 6 GB    | ✅ bon             |
| `llama3.2` | 2 GB   | 6 GB    | ⚠️ moyen         |
| `mixtral`  | 26 GB  | 32 GB   | ✅✅ excellent     |

---

## Utilisation

### Lancement rapide (interface web)

Si `resources/chunks.json` et `embedding/chroma_db/` sont déjà présents :

```bash
ollama serve &
cd pipeline
uvicorn app:app --port 8080
# Ouvrir http://localhost:8080
```

### Pipeline complet (depuis le PDF brut)

#### Étape 1 — Extraire le PDF

```bash
cd extracting
python code_famille_extractor.py CODE_FAMILLE.pdf -o ../resources/code_famille.json
```

Le script gère l'architecture **3 colonnes** du document et reconstitue la hiérarchie juridique complète : `LIVRE → CHAPITRE → SECTION → Paragraphe → Article`.

#### Étape 2 — Découper en chunks

```bash
cd chunking
python chunker.py ../resources/code_famille.json -o ../resources/chunks.json --stats
```

Chaque chunk correspond à un article enrichi de son fil d'Ariane hiérarchique. Les articles longs sont subdivisés, les très courts fusionnés avec le suivant.

#### Étape 3 — Générer les embeddings

```bash
cd embedding
python embed.py --chunks ../resources/chunks.json
```

Les vecteurs sont générés avec `dangvantuan/sentence-camembert-large` (modèle spécialisé français, 1024 dimensions) et persistés dans `chroma_db/`. L'opération est **idempotente** : relancer ne crée pas de doublons.

Durée estimée : 2–5 min sur CPU, < 1 min avec GPU.

#### Étape 4 — Interroger le pipeline

**Mode CLI (REPL interactif) :**

```bash
cd pipeline
python rag_pipeline_free.py
```

**Commandes disponibles dans le REPL :**

| Commande   | Action                                       |
| ---------- | -------------------------------------------- |
| `filtre` | Restreindre la recherche à un livre du Code |
| `modele` | Changer de modèle Ollama à chaud           |
| `quit`   | Quitter                                      |

**Mode question directe :**

```bash
python rag_pipeline_free.py --query "Quelles sont les conditions du mariage ?"
python rag_pipeline_free.py --query "Qui exerce la tutelle ?" --livre "LIVRE V"
python rag_pipeline_free.py --query "..." --top-k 7 --debug
```

**Interface web :**

```bash
uvicorn app:app --reload --port 8080
```

---

## Fonctionnement du pipeline

```
Question utilisateur
       │
       ▼
[RETRIEVAL]   embed la question → recherche ChromaDB → top-K articles
       │
       ▼
[AUGMENTATION]  construit le prompt avec les articles et leur contexte
       │
       ▼
[GENERATION]   Ollama génère une réponse sourcée en streaming
```

Chaque réponse cite les articles utilisés sous la forme `[Art. 152]`. Le modèle est contraint par le prompt système à ne jamais extrapoler hors des extraits fournis.

---

## Structure du Code de la Famille couvert

| Livre           | Domaine                         | Chunks               |
| --------------- | ------------------------------- | -------------------- |
| LIVRE PREMIER   | Des personnes                   | 110                  |
| LIVRE II        | Du lien matrimonial             | 94                   |
| LIVRE III       | De la filiation                 | 68                   |
| LIVRE IV        | De la parenté et de l'alliance | 20                   |
| LIVRE V         | Des incapacités                | 103                  |
| LIVRE VI        | Des régimes matrimoniaux       | 29                   |
| LIVRE VII       | Des successions ab intestat     | 260                  |
| LIVRE VIII      | Des libéralités               | 206                  |
| **Total** |                                 | **890 chunks** |

---

## Variables de configuration

Les paramètres principaux se trouvent en tête de chaque script :

| Fichier                  | Variable         | Valeur par défaut                       | Description                        |
| ------------------------ | ---------------- | ---------------------------------------- | ---------------------------------- |
| `embed.py`             | `MODEL_NAME`   | `dangvantuan/sentence-camembert-large` | Modèle d'embedding                |
| `embed.py`             | `BATCH_SIZE`   | `64`                                   | Réduire à 32 si OOM              |
| `rag_pipeline_free.py` | `OLLAMA_MODEL` | `llama3.2`                             | Modèle de génération            |
| `rag_pipeline_free.py` | `TOP_K`        | `5`                                    | Articles récupérés par requête |
| `rag_pipeline_free.py` | `CHROMA_DIR`   | `../embedding/chroma_db`               | Chemin de la base vectorielle      |

---

## Ajouter un autre document juridique

1. Adapter `code_famille_extractor.py` à la mise en page du nouveau document (nombre de colonnes, regex de hiérarchie).
2. Relancer les étapes 1 → 3 avec un nom de collection ChromaDB différent (`COLLECTION = "nouveau_code"`).
3. Pointer `rag_pipeline_free.py` vers la nouvelle collection.

---

## Licence

Document source : *Code de la Famille sénégalais* — domaine public.

Code : MIT.
