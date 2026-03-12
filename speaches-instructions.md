# Fork Speaches — Paramètres de transcription exposés

## Paramètres ajoutés à `POST /v1/audio/transcriptions`

| Paramètre | Type | Défaut | Description |
|---|---|---|---|
| `beam_size` | int | 5 (faster-whisper) | Nombre de beams pour la recherche. 1 = greedy, 5 = défaut |
| `best_of` | int | 1 | Nombre de candidats échantillonnés, retourne le meilleur |
| `patience` | float | 1.0 | Facteur de patience pour le beam search |
| `no_speech_threshold` | float | 0.6 | Seuil de probabilité pour filtrer les segments sans parole |
| `condition_on_previous_text` | bool | true | Conditionner sur le texte précédent comme prompt |
| `compression_ratio_threshold` | float | 2.4 | Seuil de ratio de compression pour filtrer les segments |
| `no_repeat_ngram_size` | int | 0 | Taille des n-grams à ne pas répéter (0 = désactivé) |
| `vad_filter` | bool | false | Activer le filtre VAD de faster-whisper |

Tous les paramètres sont optionnels. Si non fournis, faster-whisper utilise ses valeurs par défaut.

## Build Docker

```bash
cd ~/speaches
docker build -t speaches-custom:latest-cuda -f Dockerfile.cuda .
```

Ou avec compose :

```bash
docker compose --file compose.cuda.yaml build
```

## Déploiement (docker-compose.yml)

```yaml
services:
  whisper-server:
    image: speaches-custom:latest-cuda
    container_name: whisper-server
    restart: unless-stopped
    ports:
      - "7991:8000"
    environment:
      - WHISPER__MODEL=Systran/faster-whisper-large-v3
      - WHISPER__INFERENCE_DEVICE=auto
      - WHISPER__COMPUTE_TYPE=float16
    volumes:
      - hf-hub-cache:/home/ubuntu/.cache/huggingface/hub
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

volumes:
  hf-hub-cache:
```

## Test avec curl

```bash
# beam_size=1 (greedy, rapide)
curl http://10.1.1.102:7991/v1/audio/transcriptions \
  -F "file=@test.wav" \
  -F "model=Systran/faster-whisper-large-v3" \
  -F "language=fr" \
  -F "beam_size=1" \
  -F "condition_on_previous_text=false"

# beam_size=5 (défaut, plus précis)
curl http://10.1.1.102:7991/v1/audio/transcriptions \
  -F "file=@test.wav" \
  -F "model=Systran/faster-whisper-large-v3" \
  -F "language=fr" \
  -F "beam_size=5" \
  -F "condition_on_previous_text=false"
```

## Utilisation depuis le SDK OpenAI (Relance)

```python
transcript = client.audio.transcriptions.create(
    model=model,
    file=audio_file,
    language=language,
    response_format="verbose_json",
    extra_body={
        "beam_size": 1,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "vad_filter": True,
    },
)
```

Le SDK OpenAI envoie `extra_body` comme champs additionnels dans le multipart form.

## Fichiers modifiés

- `src/speaches/executors/shared/handler_protocol.py` — champs dans `TranscriptionRequest`
- `src/speaches/routers/stt.py` — `Form()` fields dans l'endpoint
- `src/speaches/executors/whisper.py` — propagation vers `model.transcribe()`
