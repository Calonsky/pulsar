# Pulsar ⚡

**Modelli AI enormi sul tuo PC normale.**

Pulsar è un engine di inferenza locale che permette di eseguire modelli linguistici di grandi dimensioni (30B+ parametri) su hardware moderato. Basato su [colibri](https://github.com/JustVugg/colibri) con ottimizzazioni aggiuntive, una nuova interfaccia e integrazioni pensate per l'uso quotidiano.

```
$ ./start-here.sh

  ██████  ██    ██ ██      ███████  █████  ██████
  ██   ██ ██    ██ ██      ██      ██   ██ ██   ██
  ██████  ██    ██ ██      ███████ ███████ ██████
  ██      ██    ██ ██           ██ ██   ██ ██   ██
  ██       ██████  ███████ ███████ ██   ██ ██   ██

  Scansione hardware...
  GPU: NVIDIA RTX 3070 · 8 GB VRAM ✅
  Backend consigliato: CUDA
  Modello consigliato: Qwen3-30B-A3B · ~18 tok/s
```

---

## Come funziona

Pulsar usa l'architettura **Mixture-of-Experts (MoE)**: modelli con centinaia di miliardi di parametri che usano solo una piccola parte di sé per ogni token. Pulsar tiene gli esperti più usati in GPU o RAM e legge gli altri dal disco NVMe quando il modello li richiede.

```
Token → Router → sceglie 2-4 esperti tra 128
   ↓
Esperti caldi   → GPU (VRAM)      → istantaneo
Esperti tiepidi → RAM              → ~1ms
Esperti freddi  → NVMe (mmap)     → ~5ms
```

---

## Requisiti

| Componente | Minimo | Consigliato |
|---|---|---|
| RAM | 8 GB | 16–32 GB |
| GPU VRAM | — (CPU only) | 6–8 GB |
| Disco | SSD SATA | NVMe PCIe 3/4 |
| CPU | x86-64, 4 core | 8+ core, AVX2 |
| OS | Windows 10, Ubuntu 20.04, macOS 12 | — |
| Python | 3.10+ | 3.11–3.12 |

---

## Avvio rapido

**Linux / macOS**
```bash
git clone https://github.com/YOUR_USERNAME/pulsar
cd pulsar
chmod +x start-here.sh
./start-here.sh
```

**Windows**
1. Scarica o clona il repository
2. Doppio click su `START-HERE.bat`

---

## Comandi

```bash
./start-here.sh              # avvio con TUI (default)
python -m launcher.main setup    # scansione + download guidato
python -m launcher.main chat     # chat da terminale
python -m launcher.main status   # stato del server
python -m launcher.main stop     # ferma il server
python -m launcher.main models   # lista modelli disponibili
```

---

## Modelli supportati

| Modello | Tipo | Dimensione | RAM min | Parametri attivi |
|---|---|---|---|---|
| Qwen3-30B-A3B | MoE | 15 GB | 16 GB | 3B/token |
| Qwen3-14B | Dense | 8.5 GB | 12 GB | 14B/token |
| Qwen3-8B | Dense | 5 GB | 8 GB | 8B/token |
| OLMoE-7B | MoE | 4 GB | 6 GB | 1B/token |
| DeepSeek V3 Flash | MoE | 12 GB | 16 GB | ~3B/token |

---

## Integrazioni

- **API OpenAI-compatibile** su `http://localhost:8000/v1`
- **API Anthropic-compatibile** su `http://localhost:8000`
- **MCP server** per assistenti AI (Claude Code, Cursor, etc.)
- **Bot Telegram** (in arrivo)
- **RAG su documenti locali** (in arrivo)
- **Voce STT+TTS** (in arrivo)

---

## Backend supportati

| Backend | Requisito | Velocità tipica |
|---|---|---|
| **CUDA** | NVIDIA GPU + CUDA toolkit | ⭐⭐⭐⭐⭐ |
| **Vulkan** | GPU AMD/Intel/NVIDIA | ⭐⭐⭐ |
| **CPU** | Solo RAM sufficiente | ⭐⭐ |

Pulsar rileva automaticamente il backend ottimale al primo avvio.

---

## Differenze da colibri

- Scanner hardware automatico con raccomandazione modello
- Interfaccia TUI moderna (Textual)
- App desktop cross-platform (Tauri) — in sviluppo
- Downloader con resume e verifica hash
- Catalogo modelli aggiornato
- Integrazioni aggiuntive (Telegram, RAG, voce)
- Prefetching predittivo degli esperti

---

## Crediti

- Engine core basato su [colibri](https://github.com/JustVugg/colibri) di Vincenzo Fornaro — licenza Apache 2.0
- Pulsar aggiunge il layer di integrazione, l'interfaccia e le ottimizzazioni

---

## Licenza

Apache 2.0 — vedi [LICENSE](LICENSE)
