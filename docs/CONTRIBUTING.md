# Come contribuire a Pulsar

Grazie per l'interesse! Pulsar è un progetto open source che accetta contributi di ogni tipo.

## Come iniziare

1. Fai un fork del repository
2. Crea un branch: `git checkout -b feature/nome-funzione`
3. Fai le modifiche e aggiungi test se possibile
4. Commit: `git commit -m "Aggiungi: descrizione breve"`
5. Push: `git push origin feature/nome-funzione`
6. Apri una Pull Request

## Aree dove puoi contribuire

- **Nuovi modelli nel catalogo**: aggiorna `models/catalog.json`
- **Ottimizzazioni engine C**: miglioramenti al core in `core/`
- **Integrazioni**: Telegram bot, RAG, voce in `integrations/`
- **UI**: miglioramenti TUI o app desktop in `ui/`
- **Documentazione**: README, docs, esempi

## Linee guida

- Python 3.10+ con type hints dove possibile
- Gestione errori esplicita (no bare `except:`)
- Commenti in italiano o inglese, coerenti nel file
- Testare su almeno un OS prima della PR

## Segnalare bug

Apri una issue con:
- OS e versione
- Versione Python
- Hardware (RAM, GPU, disco)
- Output completo dell'errore
