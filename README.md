# CS336 Spring 2025 Assignment 1: Basics

For a full description of the assignment, see the assignment handout at
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

### Environment

We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv#installation) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using

```sh
uv run <python_file_path>
```

and the environment will be automatically solved and activated when necessary.

### Run unit tests

```sh
uv run pytest
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

### Where to put new code

- `cs336_basics/` contains the implementation that tests and scripts import. The tokenizer and its training code share the text-splitting functions in `pretokenization.py`.
- `tests/` contains the course tests. Wire each new implementation into `tests/adapters.py` as you finish it.
- `scripts/` contains commands for experiments, such as `uv run python -m scripts.train_tinystories --help`.
- `notebooks/` contains exploratory notebooks and their small example inputs. Downloaded corpora and generated token IDs go in `data/`.

For Section 3, add these files in `cs336_basics/` as you reach the corresponding exercise:

| File | Contents |
| --- | --- |
| `layers.py` | Linear, Embedding, RMSNorm, SiLU, and SwiGLU |
| `nn_utils.py` | Softmax |
| `attention.py` | RoPE, scaled dot-product attention, and causal multi-head attention |
| `model.py` | Transformer block and the full language model |

Start by implementing Linear and connecting `run_linear` in `tests/adapters.py`. Run its test from the assignment root.

```sh
uv run pytest -q tests/test_model.py::test_linear
```

### Download data

Download the TinyStories data and a subsample of OpenWebText

```sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```
