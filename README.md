# Medical question answering: fine-tuning BERT, MobileBERT and RoBERTa on MedQuAD

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Muhammad-Hamza-Khan-03/Chatbot-for-Medical-Chekup-Assisstance/blob/main/notebooks/medical_qa_colab.ipynb)

A research codebase that fine-tunes three transformer models for extractive question answering on medical questions and compares them with exact match, BLEU and ROUGE. It uses Hugging Face Transformers through Simple Transformers, PyTorch, a YAML-configured training pipeline, Weights & Biases tracking, pytest, and a GitHub Actions job that runs the training notebook on a free Kaggle GPU every day. It was a university project; it is not a medical tool and gives no medical advice.

**Topics:** NLP · question answering · transformers · BERT · MobileBERT · RoBERTa · Hugging Face · Simple Transformers · PyTorch · fine-tuning · BLEU · ROUGE · model evaluation · Weights & Biases · MLOps · Kaggle · GitHub Actions · healthcare AI

## What it does

- Loads the [MedQuAD](https://github.com/abachaa/MedQuAD) dataset (16,407 question–answer pairs from NIH sources, with question types such as symptoms, treatment and susceptibility).
- Converts each pair into SQuAD format and splits 75/25 into train and test.
- Fine-tunes `bert-base-cased`, MobileBERT or RoBERTa with dropout 0.3 or 0.7 (1 epoch, learning rate 5e-5, batch 16).
- Scores predictions with exact match, BLEU (NLTK, with smoothing) and ROUGE-1, ROUGE-2 and ROUGE-L, and saves plots.
- Lets you explore the data with SQL through pandasql (`scripts/query_data.py`).

## Architecture

```mermaid
flowchart LR
  csv[("MedQuAD train.csv<br/>qtype, Question, Answer")] --> load["data_loader<br/>75/25 split"]
  load --> fmt["data_formatter<br/>SQuAD format"]
  cfg[("config/default_config.yaml")] --> train
  fmt --> train["model_trainer<br/>Simple Transformers<br/>BERT · MobileBERT · RoBERTa"]
  train --> ckpt[("models/checkpoints")]
  train -.-> wandb[("Weights & Biases")]
  ckpt --> eval["model_evaluator<br/>exact match, BLEU, ROUGE"]
  eval --> plots[("logs/plots")]
  gha["GitHub Actions<br/>daily"] --> kaggle["Kaggle GPU notebook"] --> train
```

## Try the chatbot in Colab

![Chatbot demo: two health questions answered with sources, and an off-topic question declined](docs/images/chatbot-demo.gif)

Open the notebook with the button above, pick a free **T4 GPU** (Runtime > Change runtime type), and run all cells. It installs the project, explores the data, fine-tunes BERT, scores it, and opens a chat app with a public link. In our test run on a free T4, training on 3,000 pairs took 4.1 minutes and the whole notebook finished in under 10 minutes. The demo above is a real recording of the chat app from that run: each reply shows its real steps (searching MedQuAD, then reading with BERT) before the answer streams in.

The training data hands the model the correct passage, so the chatbot adds a retrieval step (`src/demo/medical_chat.py`): TF-IDF finds the closest MedQuAD question, the fine-tuned model picks the answer from that passage, and every reply shows its source and a medical disclaimer. When nothing matches well, the bot says so instead of guessing.

![How the chatbot answers a question](docs/images/chatbot-architecture.png)

![MedQuAD questions by type](docs/images/dataset-question-types.png)

## Results (one training run each)

| Model | Dropout | Exact | Similar | Wrong | BLEU | ROUGE-1 F1 |
|---|---|---:|---:|---:|---:|---:|
| BERT | 0.3 | 760 | 3,136 | 206 | 0.572 | 0.459 |
| BERT | 0.7 | 759 | 3,135 | 208 | 0.574 | 0.470 |
| MobileBERT | 0.3 | 0 | 4,102 | 0 | 0.623 | 0.283 |
| MobileBERT | 0.7 | 0 | 4,102 | 0 | 0.619 | 0.318 |
| RoBERTa | 0.3 | 19 | 230 | 1 | 0.566 | 0.593 |

RoBERTa was trained on 1,000 samples and scored on 250, so its row is not comparable to the others. Full method and discussion: [Research.md](Research.md).

## What to watch for if you reuse this setup

- **The context is the answer.** `data_formatter.py` uses each gold answer as the passage and marks the whole passage as the answer span. At test time the model is also given the correct answer as context. This measures how well a model copies a span it is handed, not whether it can find an answer. A real medical QA system needs a retrieval step that supplies passages the model has not been told are correct, then extracts or generates the answer.
- **BLEU and ROUGE can disagree badly.** MobileBERT has the best BLEU and the worst ROUGE, with zero exact or wrong answers, which suggests it returns near-identical partial spans every time. Read a sample of predictions before trusting any single metric.
- **One epoch and one seed** per setting, so small differences (dropout 0.3 vs 0.7) are within noise.

## Tech stack

| Area | Tools |
|---|---|
| Models | Hugging Face Transformers, Simple Transformers `QuestionAnsweringModel`, PyTorch |
| Data | pandas, NumPy, scikit-learn (split), pandasql |
| Metrics | NLTK BLEU, `rouge` |
| Tracking | Weights & Biases (optional), Python logging |
| Config | YAML, command-line overrides |
| Automation | Makefile, GitHub Actions, Kaggle API (GPU kernel) |
| Testing | pytest |

## Run it

A CUDA GPU is recommended for training.

```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/Chatbot-for-Medical-Chekup-Assisstance.git
cd Chatbot-for-Medical-Chekup-Assisstance
python -m venv venv && source venv/bin/activate
make setup                                   # install + NLTK data
cp dataset/train.csv data/raw/train.csv
python scripts/run_pipeline.py --config config/default_config.yaml
python scripts/train.py --config config/default_config.yaml --model-type roberta --dropout 0.3
python scripts/query_data.py                 # SQL exploration of the dataset
make test
```

To run on a Kaggle GPU from GitHub Actions, add `KAGGLE_USERNAME` and `KAGGLE_KEY` as repository secrets; `.github/workflows/run_automation.yml` pushes `kaggle_notebook/` and starts it daily. More detail: [QUICKSTART.md](QUICKSTART.md).

## Project layout

```
src/data/          load CSV, split, convert to SQuAD format
src/models/        trainer and evaluator
src/config/        YAML config loading
src/utils/         logging and plots
src/demo/          chat demo: retrieval + answer extraction
src/pipeline.py    load → train → evaluate
scripts/           train, run_pipeline, query_data, example_usage
notebooks/         Colab notebook (end to end, with chat app)
config/            default_config.yaml
kaggle_notebook/   notebook and metadata for the Kaggle GPU run
tests/             data loader tests
Research.md        full write-up
```

## My role

University group project. I worked on data preparation, the fine-tuning runs and the shared evaluation code.

## What this project shows

- Fine-tuning and comparing transformer models with a config-driven, repeatable pipeline.
- Evaluating generated text with several metrics and spotting where they mislead.
- Running GPU training for free by scheduling Kaggle kernels from CI.

## Author

Muhammad Hamza Khan, Full-Stack AI Engineer, Lahore, Pakistan · [Portfolio](https://muhammadhamzakhan.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/) · [GitHub](https://github.com/Muhammad-Hamza-Khan-03)
