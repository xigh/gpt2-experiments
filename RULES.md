# RULES - Règles du Projet

## Modèles

**INTERDIT** de télécharger des modèles depuis HuggingFace Hub ou toute autre source.

Tous les tests et exécutions doivent utiliser **uniquement** les modèles présents dans le dossier `models/`.

### Modèles disponibles

Vérifier le contenu de `models/` avant tout test :
```bash
ls -la models/
```

### Si un modèle est nécessaire

1. **Demander** à l'utilisateur avant tout téléchargement
2. **Argumenter** pourquoi ce modèle spécifique est nécessaire
3. **Attendre** l'approbation explicite
4. Utiliser `./download-models.sh` ou les commandes dans `SETUP.md`

### Conséquences

Le non-respect de cette règle entraîne :
- Consommation de bande passante non autorisée
- Téléchargement de fichiers volumineux (plusieurs Go pour les gros modèles)
- Temps d'attente inutile
