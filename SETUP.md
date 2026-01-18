# Setup - Téléchargement des modèles

## Prérequis

Installer la CLI HuggingFace :
```bash
pip install huggingface_hub[cli]
```

## Téléchargement automatique

```bash
./download-models.sh
```

## Téléchargement manuel

### GPT-2 Small (124M params, ~523 Mo)

```bash
hf download openai-community/gpt2 \
    config.json tokenizer.json model.safetensors \
    --local-dir models/openai-community/gpt2
```

### GPT-2 Medium (355M params, ~1.4 Go)

```bash
hf download openai-community/gpt2-medium \
    config.json tokenizer.json model.safetensors \
    --local-dir models/openai-community/gpt2-medium
```

### GPT-2 Large (774M params, ~3.1 Go)

```bash
hf download openai-community/gpt2-large \
    config.json tokenizer.json model.safetensors \
    --local-dir models/openai-community/gpt2-large
```

### GPT-2 XL (1.5B params, ~6.2 Go)

```bash
hf download openai-community/gpt2-xl \
    config.json tokenizer.json model.safetensors \
    --local-dir models/openai-community/gpt2-xl
```

## Fichiers nécessaires

Chaque modèle nécessite uniquement 3 fichiers :

| Fichier | Description |
|---------|-------------|
| `config.json` | Configuration du modèle (vocab size, layers, etc.) |
| `tokenizer.json` | Tokenizer BPE |
| `model.safetensors` | Poids du modèle |

## Structure attendue

```
models/
└── openai-community/
    └── gpt2/
        ├── config.json
        ├── tokenizer.json
        └── model.safetensors
```
