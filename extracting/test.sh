#!/bin/bash

# Extraction complète
python code_famille_extractor.py CODE_FAMILLE.pdf -o sortie.json

# Extraire seulement le Livre II (mariage/divorce, p.21–33)
python code_famille_extractor.py CODE_FAMILLE.pdf --pages 21-33

# Recherche plein-texte
python code_famille_extractor.py CODE_FAMILLE.pdf --search "puissance paternelle"

# Afficher un article précis
python code_famille_extractor.py CODE_FAMILLE.pdf --article 155