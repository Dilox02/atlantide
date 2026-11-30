# Atlantide

Atlantide genera **dataset decisionali** da storie ramificate. Costruisce il racconto originale, le scelte ai bivi, le conseguenze alternative e gli esiti rispetto a obiettivi espliciti. L'interfaccia Django permette di esplorare ogni albero e confrontare le alternative. I dati si esportano in JSON oppure in JSONL con esempi per scelta, preferenza, causalità e altre attività.

![Atlantide e il racconto Il faro di Capo Bruma, con due continuazioni espanse e la mappa delle trame](narrative_generator/docs/images/bivio-atlantide.webp)

## Avvio

Dalla radice del repository, con Python 3.11 o successivo.

```bash
python -m pip install -r narrative_generator/requirements.txt
python -m narrative_generator serve
```

Apri la [mappa di Atlantide](http://127.0.0.1:8765/) e seleziona un punto per vedere l’anteprima del racconto. Il dimostrativo *Il faro di Capo Bruma* funziona senza modelli. L’[archivio](http://127.0.0.1:8765/racconti/) offre la vista in elenco. Il server di sviluppo ascolta solo su loopback.

La mappa e l’archivio mostrano 24 racconti per pagina. La ricerca per titolo copre tutto l’archivio. La cronologia mostra 10 run per pagina e la pagina di avanzamento mostra 25 job per pagina, con il conteggio del run intero.

In un bivio puoi aprire più scelte per confrontare le anteprime affiancate. Ogni scelta porta a una continuazione distinta. Con **Segui questo ramo** passi al testo completo.

Quando il modello genera un ramo, riceve per intero il testo dalla radice al bivio sul percorso corrente. Se il bivio appartiene a un ramo alternativo, il prefisso include i segmenti di quel ramo. La richiesta contiene anche lo stato al bivio, le regole e le azioni già disponibili. Il limite del backend determina quanto contesto può elaborare.

## Esporta storie e obiettivi

In [Archivio](http://127.0.0.1:8765/racconti/) premi **Scarica storie e obiettivi**. Il JSON raccoglie l’intero archivio, incluso il dimostrativo, e viene prodotto un racconto alla volta. Per ciascuno contiene il testo originale, i nodi con scelte e continuazioni, gli obiettivi in `goals` e gli esiti annotati in `outcomes`.

```bash
python -m narrative_generator export-stories --output storie.json
```

Se ometti `--output`, il file viene salvato in `data/narrative_generator/exports/storie.json`. Il comando `export --run-id …` crea invece esempi di addestramento in JSONL per il run indicato.

## Modello e valori predefiniti

In [Opzioni](http://127.0.0.1:8765/opzioni/) scegli LM Studio, Ollama, un server locale compatibile con OpenAI o la modalità OpenAI API. I parametri salvati si applicano ai nuovi `init` e `generate`. Con `--config` puoi selezionare uno YAML e con `--run-id` un identificatore esplicito. `resume` carica i parametri registrati per il run.

In [Categorie casuali](http://127.0.0.1:8765/opzioni/categorie/) puoi modificare le liste da cui il generatore estrae mondo, trama e personaggi. Inserisci una voce per riga. In un file YAML puoi impostare le stesse liste sotto `seed_catalog`. La configurazione del run conserva il catalogo utilizzato.

Con [Genera racconti](http://127.0.0.1:8765/generazione/) avvii il motore in background e segui le fasi fino alla pubblicazione. La pagina propone un racconto per volta e genera un nuovo seed quando lasci il campo vuoto. Se il server si interrompe, puoi riprendere il run dalla pagina della generazione o dalla CLI.

La chiave facoltativa viene salvata nella cartella dati locale in un file accessibile al proprietario. In alternativa è disponibile la variabile `OPENAI_API_KEY`. La modalità OpenAI usa l’endpoint ufficiale per generazione ed embedding e invia all’API i testi da elaborare.

```bash
python -m narrative_generator generate --run-id prova --count 1
```

La [configurazione pilota](narrative_generator/configs/pilot.yaml) usa LM Studio sulla porta 1234, Gemma per generare e giudicare, e Nomic per gli embedding. Include il catalogo esteso, fino a tre azioni per bivio, profondità 5 e 5.000 token per risposta. Nello YAML puoi impostare un secondo modello in `judge`.

```bash
python -m narrative_generator generate --config narrative_generator/configs/pilot.yaml --count 1
python -m narrative_generator resume --run-id gcnt_pilot_v1
python -m narrative_generator validate --run-id gcnt_pilot_v1
python -m narrative_generator stats --run-id gcnt_pilot_v1
python -m narrative_generator dedup audit --run-id gcnt_pilot_v1
python -m narrative_generator split --run-id gcnt_pilot_v1
python -m narrative_generator export --run-id gcnt_pilot_v1
```

`--count` imposta il totale dei job con indici da zero per il run. `init` li registra senza avviare il modello. `resume` riusa le risposte salvate e le alternative accettate, e ripubblica un eventuale albero già registrato nel ledger. Un job rifiutato dopo i tentativi configurati va in quarantena. `index rebuild` ricostruisce le proiezioni Qdrant dal ledger.

Il generatore e Django condividono `data/narrative_generator`. Imposta `ATLAS_DATA_DIR` oppure passa `--data-dir` prima del sottocomando per scegliere un’altra directory. Trovi i racconti canonici in `trees/`, i checksum in `manifests/` e le righe di addestramento in `exports/<run-id>/`.

## Formati per Ring NCA

Lo [schema JSON](narrative_generator/schemas/story_tree.schema.json) descrive il formato pubblico. Gli offset sono indici Unicode nel testo NFC. Il generatore crea l’originale per segmenti, lo congela e risolve i tagli con citazioni esatte. Il giudice controlla la coerenza narrativa e la posizione dei bivi. Il reducer verifica eventi, transizioni, risorse e condizioni dei goal prima della pubblicazione.

L’export predefinito include `memory`, `causality`, `decision` e `preference`. Gli esempi di memoria indicano se provengono da una domanda annotata o da una citazione con il nome di un personaggio da ricordare. Puoi aggiungere `planning` e `counterfactual` con `--tasks`. Per calcolare lunghezze e distanze di memoria con Ring NCA, installa la libreria `tokenizers` e passa a `--ring-tokenizer` la cartella del tuo `tokenizer.json`. Lo split 80/10/10 usa un hash stabile della famiglia e conserva le assegnazioni già pubblicate.

`import-rollouts` accetta traiettorie già registrate da Ring NCA. Ogni riga JSONL contiene `trace_id`, `tree_id`, `goal_id`, `path` (ID da radice a terminale), `checkpoint` e `snapshots` con le chiavi `h`, `R` e `M`. I percorsi dei file sono relativi alla cartella del manifest. L’import registra i loro checksum e deriva gli esiti dall’albero. Con `episode_id`, `trial` e `new_rule` annotati può produrre esempi di adattamento da prove successive. Produce anche esempi di autocorrezione quando il bivio osservato offre un percorso alternativo verificato.

```bash
python -m narrative_generator import-rollouts --run-id gcnt_pilot_v1 --input /percorso/tracce.jsonl
```

Le soglie di similarità sono i valori iniziali della specifica. Le fasce di revisione vengono registrate nella provenance e nell’audit. La calibrazione con coppie annotate, l’audit umano su larga scala e la misura dell’efficacia sul trainer richiedono un corpus pilota e rollout reali.

## Test

```bash
DJANGO_SETTINGS_MODULE=narrative_generator.web.settings python -m django test narrative_generator
```

I test usano un modello deterministico per verificare generazione, deduplicazione, checkpoint, riconciliazione dell’indice, export e navigazione Django.
