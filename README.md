# structllm-advisory

A local retrieval system that answers questions about structured product data. It combines semantic retrieval, a language model served locally through Ollama, and a rule based check that verifies every answer against the source records. It runs on a single machine with no cloud dependency, and it is packaged as a Docker container with a small web interface.

The project started as an answer to a question that small teams keep asking:

> We have our own structured product data, and we want a language model to reason over it for search, comparisons, and recommendations. We have a modest budget and we would rather not depend on a cloud API. What is a sensible way to build this?

Instead of answering with a document, this repository answers with a system you can run.

## What it does

You ask a question in plain language, such as which brand has the best rated gentle cleanser, or find an affordable vitamin C serum. The system retrieves the most relevant product records, hands them to a local language model to write an answer, and then checks that answer against the records before returning it. If the model mentions a product or a price that is not in the retrieved data, the check catches it.

The system was developed on synthetic data and then tested on real data: 308 skincare products across three brands, CLINIQUE, The Ordinary, and Kiehl's, each with real customer ratings pulled from a public dataset.

## The pipeline

A question moves through five stages. Each stage is an independent component, and the pipeline module only connects them.

1. **User query.** A natural language question about the products.
2. **Retriever.** Finds the most relevant records. Dense embeddings match on meaning, so a phrase like high pressure maps to a numeric rating and affordable maps to a low price. See `src/structllm/rag.py`.
3. **Context.** The retrieved records are formatted and passed to the model. See `src/structllm/pipeline.py`.
4. **Language model.** A local model served by Ollama writes an answer grounded in the context. See `src/structllm/llm.py`.
5. **Judge.** Every product and price in the answer is checked against the records. See `src/structllm/judge.py`.

Retrieval and verification run on CPU. Only the language model needs Ollama.

## A rule that runs through the project

One idea guided most of the decisions here: measure the cheap option before paying for the expensive one.

Lexical search is measured before dense retrieval is adopted. A reranker was added, measured, and then kept out of the default path because it lowered precision on this data. The language model is checked by a fast deterministic judge before any heavier verification is considered. The write up of the reranker result is in `docs/06-reranker-case-study.md`, and it is worth reading, because the negative result taught more than a working feature would have.

## Repository layout

```
src/structllm/        the core package
  data_gen.py         generates the synthetic product dataset
  build_instructions.py  turns records into instruction examples
  rag.py              retrieval: lexical, dense, and a reranker
  finetune.py         QLoRA fine tuning of an open weight model
  evaluate.py         per task evaluation with honest metrics
  judge.py            rule based answer verification
  llm.py              client for a local Ollama server
  pipeline.py         wires retrieval, model, and judge into one flow
  adapters.py         maps a real product CSV into the internal shape
  cli.py              one entry point for the whole pipeline

examples/             runnable demonstrations
  compare_retrievers.py  lexical versus semantic retrieval
  rerank_demo.py      two stage retrieval with a reranker
  eval_rerank.py      measures the reranker effect with numbers
  real_data_demo.py   the full pipeline on the real skincare data
  end_to_end_demo.py  a self contained walkthrough, no GPU

docs/                 the written reasoning behind each decision
app.py                a Flask web interface with a question box
templates/index.html  the page served by app.py
Dockerfile            packages the system into a container
structllm_train_colab.ipynb  a notebook for a real training run
```

## Running it

The retrieval and evaluation loop needs only Python. The generation stage needs Ollama running locally.

Install the package and its dependencies:

```
pip install -e ".[dev]"
```

Generate the synthetic data and score the baseline. This runs in seconds with no GPU:

```
python -m structllm.cli pipeline
```

Start Ollama and pull a small model:

```
ollama pull qwen3:1.7b
```

Run the full pipeline on real data. First convert a product CSV, then run the demo:

```
python -m structllm.adapters product_info.csv --brands "CLINIQUE" "The Ordinary" "Kiehl's Since 1851"
python examples/real_data_demo.py
```

Or start the web interface and open it in a browser at http://localhost:5000:

```
python app.py
```

## Running with Docker

The container holds the code and dependencies. The language model stays on the host, which keeps the image small. Build the image and run it against the host Ollama:

```
docker build -t structllm .
docker run --rm --add-host=host.docker.internal:host-gateway structllm
```

## Requirements

The core pipeline is deliberately light. Retrieval adds sentence-transformers, and the web interface adds Flask. Training dependencies are separate and only needed if you run a fine tuning job. See `requirements.txt` and `requirements-train.txt`.

## Data

The synthetic data is generated from a seed and can be rebuilt at any time. The real skincare data comes from a public Sephora product dataset on Kaggle; the converted file used by the demos is `data/real/products.jsonl`. The large raw review files from that dataset are not included and are not needed to run the system.

## License

MIT. See `LICENSE`.
