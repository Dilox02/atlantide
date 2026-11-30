# Atlantide

Atlantide generates **decision-making datasets** from branching Italian stories. It creates an original narrative, alternatives at decision points, and outcomes evaluated against explicit goals. Explore the resulting story trees in a Django interface, download the full archive as JSON, or produce task-specific JSONL for training and evaluation.

![Atlantide reads The Lighthouse of Cape Bruma, with two expanded continuations and the story map](narrative_generator/docs/images/bivio-atlantide.webp)

## Quick start

From the repository root, use Python 3.11 or later.

```bash
python -m pip install -r narrative_generator/requirements.txt
python -m narrative_generator serve
```

Open the [story map](http://127.0.0.1:8765/) and select a point to preview a story. The demo, *Il faro di Capo Bruma* (*The Lighthouse of Cape Bruma*), works without a model. The [archive](http://127.0.0.1:8765/racconti/) provides a searchable list. The interface and story examples are in Italian. The development server listens on loopback.

The map and archive show 24 stories per page. Title search covers the full archive. The generation history shows 10 runs per page, and the progress view shows 25 jobs per page while counting the entire run.

## Generate stories

In [Options](http://127.0.0.1:8765/opzioni/) (**Opzioni**), choose LM Studio, Ollama, a local OpenAI-compatible server, or the OpenAI API. Saved options apply to new runs from the web or CLI. Use `--config` to load a different YAML file or `--run-id` to set an explicit identifier. `resume` uses the configuration recorded for that run.

In [Random categories](http://127.0.0.1:8765/opzioni/categorie/) (**Categorie casuali**), edit the lists the generator samples to build worlds, plots, and characters. Enter one value per line. In YAML, set the lists under `seed_catalog`. Each run keeps its own copy of the catalog.

Open [Generate stories](http://127.0.0.1:8765/generazione/) (**Genera racconti**) to start a background run and follow its progress. The form starts with one story and chooses a fresh seed if the field is blank. You can resume an interrupted run from its progress page or the CLI.

The optional API key is stored in a local file readable by its owner. You can also set `OPENAI_API_KEY`. Selecting the OpenAI API mode sends story text for generation and embedding to OpenAI.

The [pilot configuration](narrative_generator/configs/pilot.yaml) uses LM Studio on port 1234, Gemma for generation and judging, and Nomic for embeddings. It includes the extended seed catalog, a depth of five decisions, up to three actions per decision, and a 5,000-token cap per response. You can configure a separate judge model under `judge`.

```bash
python -m narrative_generator generate --config narrative_generator/configs/pilot.yaml --count 1
python -m narrative_generator resume --run-id gcnt_pilot_v1
python -m narrative_generator validate --run-id gcnt_pilot_v1
python -m narrative_generator stats --run-id gcnt_pilot_v1
python -m narrative_generator dedup audit --run-id gcnt_pilot_v1
python -m narrative_generator split --run-id gcnt_pilot_v1
```

`--count` sets the total number of jobs in a run. `init` registers them for later generation. `resume` reuses saved responses and accepted branches and finishes publishing staged trees. Jobs that exhaust the configured attempts enter quarantine. `index rebuild` reconstructs the Qdrant index from the ledger.

The generator and Django share `data/narrative_generator`. Set `ATLAS_DATA_DIR` or pass `--data-dir` before the subcommand to select a different directory. This folder contains canonical trees in `trees/`, checksums in `manifests/`, and task exports in `exports/<run-id>/`.

## How branches are generated

Each branch request contains the complete text from the root to its decision point, including the earlier segments of an alternative path when applicable. The model also receives the world state at the decision point, the rules, and the actions already available. The backend's context window determines how much text it can process.

The generator builds and freezes the original story in segments, then resolves cut points using exact quotes. Offsets are Unicode character indices in NFC-normalized text. A judge checks narrative consistency and the positioning of decisions. The reducer validates events, state transitions, resources, and goal conditions before publication. At a decision point, expand individual choices to compare their previews, then use **Segui questo ramo** to read the full continuation.

See the [tree schema](narrative_generator/schemas/story_tree.schema.json) and the [complete demo tree](narrative_generator/samples/capo-bruma.json).

## Export a dataset

In the [archive](http://127.0.0.1:8765/racconti/), choose **Scarica storie e obiettivi** to download all published stories, including the demo. Each tree includes the original narrative, nodes with actions and continuations, `goals`, and annotated `outcomes`.

```bash
python -m narrative_generator export-stories --output stories.json
python -m narrative_generator export --run-id gcnt_pilot_v1
```

The complete JSON export streams one story at a time. Its default file is `data/narrative_generator/exports/storie.json`. The run-specific export writes JSONL for `memory`, `causality`, `decision`, and `preference`. Use `--tasks` to select tasks, including `planning` and `counterfactual`. Memory examples record whether they come from an annotated question or a masked character name. Install `tokenizers` and pass the folder containing your `tokenizer.json` to `--ring-tokenizer` to compute token lengths and distances for Ring NCA. The 80/10/10 split uses a stable hash of the story family and keeps published assignments reproducible.

## Import Ring NCA rollouts

`import-rollouts` reads existing trajectories. Each JSONL line includes `trace_id`, `tree_id`, `goal_id`, a root-to-terminal node `path`, a `checkpoint`, and `snapshots` with keys `h`, `R`, and `M`. Artifact paths are relative to the manifest directory. The import records checksums and derives outcomes from the tree. Add `episode_id`, `trial`, and `new_rule` to produce adaptation examples from successive attempts. A reviewed alternative at the same decision point can also yield a self-correction example.

```bash
python -m narrative_generator import-rollouts --run-id gcnt_pilot_v1 --input /path/to/traces.jsonl
```

Similarity thresholds are pilot values. Review bands are recorded in provenance and audit output. Calibration with annotated pairs, human review at scale, and measurements on a downstream trainer require a pilot corpus and real rollouts.

## Tests

```bash
DJANGO_SETTINGS_MODULE=narrative_generator.web.settings python -m django test narrative_generator
```

The suite uses a deterministic model to test generation, deduplication, checkpoints, index reconciliation, exports, and Django navigation.

## License

Atlantide is available under the [MIT License](LICENSE). The bundled DM Sans and Newsreader fonts retain their accompanying Open Font Licenses.
