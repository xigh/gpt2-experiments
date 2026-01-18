# transformers-gpt2

Minimal GPT-2 inference using Hugging Face Transformers.
Uses the local `models/<repo_id>` directory (downloaded if missing).

## Usage

```bash
python main.py "Once upon a time"
python main.py --model openai-community/gpt2-large "Once upon a time"
python main.py --model openai-community/gpt2-xl "Once upon a time"
python main.py --dtype 32 "Once upon a time"
```

## Requirements

- Python 3.9+
- torch
- transformers
- tokenizers
- huggingface_hub
- safetensors
