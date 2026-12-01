# Scenario Compiler for LLM-Based Scenario Generation (ASAM OpenSCENARIO)

[![tests](https://github.com/majidjegarian/scenario-compiler-llm-based-scenario-generation/actions/workflows/tests.yml/badge.svg)](https://github.com/majidjegarian/scenario-compiler-llm-based-scenario-generation/actions/workflows/tests.yml)
[![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![paper: SII 2026](https://img.shields.io/badge/paper-SII%202026-b31b1b)](https://doi.org/10.1109/SII64115.2026.11404441)

[![PyTorch: DDP | FSDP](https://img.shields.io/badge/PyTorch-DDP%20%7C%20FSDP-EE4C2C?logo=pytorch&logoColor=white)](#fine-tuning)
[![fine-tuning: LoRA | PEFT | torchtune](https://img.shields.io/badge/fine--tuning-LoRA%20%7C%20PEFT%20%7C%20torchtune-FFD21E?logo=huggingface)](#fine-tuning)
[![vLLM: Llama 3.1 405B, multi-node](https://img.shields.io/badge/vLLM-Llama%203.1%20405B%2C%20multi--node-30A2FF)](#running-on-hpc-juwels-booster)
[![HPC: Slurm | 32× A100](https://img.shields.io/badge/HPC-Slurm%20%7C%2032%C3%97%20A100-76B900?logo=nvidia&logoColor=white)](#running-on-hpc-juwels-booster)
[![LLM: Llama 3.1 8B | 70B](https://img.shields.io/badge/LLM-Llama%203.1%208B%20%7C%2070B-0467DF?logo=meta&logoColor=white)](#results)
[![ASAM: OpenSCENARIO | OpenDRIVE](https://img.shields.io/badge/ASAM-OpenSCENARIO%20%7C%20OpenDRIVE-555)](#how-it-works)

Compiles a concrete driving scenario written in natural language into a schema-compliant ASAM OpenSCENARIO file, using schema-guided parsing and a fine-tuned LLM.

## Highlights

- **LLM system design.** The XSD drives a depth-first traversal, and the LLM only answers small questions that can be checked (how many, which alternative, which value). [How it works](#how-it-works)
- **Results.** 0% out-of-schema tags, compared with 42–74% for general-purpose LLMs up to 70B; the share of filled values rises from 43% to 96% in the completion step. [Results](#results)
- **Fine-tuning.** Llama 3.1 8B adapted with LoRA in torchtune, plus LoRA with DDP and full fine-tuning with FSDP in plain PyTorch, on a dataset of simulator-checked scenario descriptions. [Fine-tuning](#fine-tuning)
- **HPC.** Slurm jobs on the JUWELS Booster supercomputer: multi-node training over InfiniBand, Ollama spread over four A100 GPUs, and Llama-3.1-405B served with vLLM on 8 nodes (32 GPUs). [Running on HPC](#running-on-hpc-juwels-booster)
- **Engineering.** Installable package with a command line, benchmark scripts and evaluation metrics, unit tests that run without a model, CI, and a test that validates generated files against the official OpenSCENARIO schema. [Usage](#usage), [Tests](#tests)

## About the PhD thesis

This repository is a component of my PhD thesis at the Institute of Product Engineering (IPEK), Karlsruhe Institute of Technology (KIT). The thesis develops an end-to-end framework that uses large language models to turn a natural-language request, such as *"design a critical scenario at an intersection"*, into a simulation-ready driving scenario for validating automated vehicles. A chatbot passes the request to three modules. The **Scenario Designer** creates an abstract scenario with actors, behaviors and environment. The **Scenario Developer** refines it into a parameter-complete concrete scenario. The **Scenario Compiler** writes standard-compliant ASAM OpenSCENARIO (.xosc) and OpenDRIVE (.xodr) files. The Scenario Developer is an AI agent that combines chain-of-thought reasoning with retrieval: it derives a step-by-step guideline from the standard, queries the documentation whenever its knowledge is insufficient, and applies the guideline to the abstract scenario. Because the standard is retrieved rather than hard-coded, the framework can follow different standards and versions. The framework and the Scenario Developer are published at IAVVC 2025, and the Scenario Compiler at SII 2026 (see [Publications](#publications)).

![Framework overview](docs/images/framework_overview.png)

This repository contains the **Scenario Compiler**, the last module of the framework. It turns the concrete scenario from the Scenario Developer into an executable OpenSCENARIO file. It also contains the fine-tuning of the LLM used by the compiler and the scripts that run both on the JUWELS supercomputer. The retrieval subsystem used by the Scenario Developer is in [rag-pipeline-llm-based-scenario-generation](https://github.com/majidjegarian/rag-pipeline-llm-based-scenario-generation), and its evaluation in [rag-evaluation-pipeline-llm-based-scenario-generation](https://github.com/majidjegarian/rag-evaluation-pipeline-llm-based-scenario-generation). The Chatbot and Scenario Designer are in [scenario-designer-llm-based-scenario-generation](https://github.com/majidjegarian/scenario-designer-llm-based-scenario-generation). A related project, [AVVA](https://github.com/majidjegarian/avva-gamified-automated-vehicle-validation), collects critical scenarios from people playing a video game instead of generating them.

> **Why this repository is new:** the main thesis project is confidential and hosted on a private Git server. This repository and other components were prepared separately for public access, so their commit history starts recently.

## How it works

LLMs read loosely structured scenario text well, but they break the schema: they leave out required elements, invent tags and write values of the wrong type. A rule-based generator keeps the schema but cannot read free text. The compiler splits the work. The XSD decides the structure, and the LLM only answers small questions whose answers can be checked.

![Scenario Compiler architecture](docs/images/compiler_architecture.png)

The inputs are the XSD of the target standard and the concrete scenario; the output is the OpenSCENARIO file. The schema is read at run time, and the code has been run with the OpenSCENARIO 1.0 and 1.3.1 schemas.

### 1. Schema Analysis Layer

- **Parser** (`xsd_parser.py`) reads the XSD into ordered dictionaries that keep the declaration order.
- **Schema Tree Generator** (`schema_tree.py`) builds a tree of elements, attributes and enumeration values with their required flag and depth. Groups, sequences, choices and `xsd:all` are resolved. Each type is expanded once, which also stops recursive definitions such as `Condition → CompositeCondition → Condition`.
- **XSD Access Layer** (`SchemaIndex`) maps every keyword to its node, so an element is found in O(1) on average instead of by walking the tree.

```
$ python -m scenario_compiler tree --xsd schemas/OpenSCENARIO_1_3_1.xsd --element Vehicle
Vehicle (Level: 4, Required: True)
|-- ParameterDeclarations (Level: 5, Required: False)
|-- BoundingBox (Level: 5, Required: True)
|   |-- Center (Level: 6, Required: True)
|   |   |-- Attribute: x (Level: 7, Required: True)
|   |   |-- Attribute: y (Level: 7, Required: True)
|   |   +-- Attribute: z (Level: 7, Required: True)
|   +-- Dimensions (Level: 6, Required: True)
...
```

### 2. Scenario Interpretation Layer (Text-to-Code)

The **orchestrator** (`orchestrator.py`) walks the schema depth-first from the root element, with one handler per XSD construct: element, complexType, simpleType, sequence, choice, all, group, attribute and simpleContent. Attributes are handled before child elements, and sequences keep the schema order. Where the schema leaves a decision open, the orchestrator asks the LLM:

| Schema situation | Question | Accepted answer |
| --- | --- | --- |
| optional or repeated element | how many instances? | an integer within `minOccurs`..`maxOccurs` |
| `xsd:choice` | which alternative? | one of the offered names |
| optional attribute | is it in the scenario? | `y` or `n` |
| enumeration attribute | which value? | an enumeration value, a `$parameter` or `UNKNOWN` |
| attribute of a built-in type (Double, Int, DateTime, ...) | the value | the type's lexical pattern and range, a `$parameter` or `UNKNOWN` |

An invalid answer is re-asked with the original question and a correction. After three wrong-type answers the model is asked for its best estimate; if that also fails, the value becomes `UNKNOWN`. Structural questions fall back to a safe default (the minimum count, `n`, the first option) after ten attempts. The model only ever picks from names taken out of the XSD, so the output contains no out-of-schema tags. A stack of open elements prevents a choice from re-entering an element that is still open.

Hints add guidance to some decisions, for example that every entity needs a `Private` block with a `TeleportAction` in `Init` (hint files in `scenario_compiler/hints/`), or that `CatalogReference` is only chosen when the scenario names a catalog file.

The **LLM server** (`llm_server.py`) is a small TCP service in front of a local [Ollama](https://ollama.com/) model. It loads the concrete scenario once and prepends it, together with fixed extraction rules, to every question. Requests are stateless and processed in order; messages are UTF-8 text in 1024-byte chunks terminated by `<END>`. All questions and answers go to an interaction log.

The result is the *incomplete XML*: structurally valid, with `UNKNOWN` wherever the scenario gives no value.

### 3. Finalization Layer (Code Completion)

`completion.py` resolves the placeholders. The line-by-line strategies go through the file from top to bottom. Each prompt contains all lines processed so far and the current line, and the model returns one value that replaces only the value under revision. Tags are never added or removed.

| Strategy | What it does |
| --- | --- |
| `fill` (default) | replaces each `UNKNOWN` with a value from the scenario or one inferred from the context |
| `vet` | checks every value against the scenario and corrects it; unsupported values become `UNKNOWN` |
| `vet+fill` | `vet`, then `fill` |
| `global` | sends the whole file at once; the model edits values and marks each change with an XML comment |

Answers are cleaned (one line, no quotes, XML-escaped), and answers with more than one word are re-asked.

Example from the paper: a vehicle whose bounding-box centre and steering limits are not given in the concrete scenario.

```xml
<!-- after Text-to-Code -->
<Vehicle name="Ego" vehicleCategory="car">
   <BoundingBox>
      <Center x="UNKNOWN" y="UNKNOWN" z="UNKNOWN"/>
      <Dimensions width="2.0" length="4.5" height="1.6"/>
   </BoundingBox>
   <Performance maxSpeed="69.44" maxAcceleration="10.0" maxDeceleration="10.0"/>
   <Axles>
      <FrontAxle maxSteering="UNKNOWN" .../>
      <RearAxle maxSteering="UNKNOWN" .../>
   </Axles>
</Vehicle>

<!-- after Code Completion -->
      <Center x="1.4" y="0.0" z="0.8"/>
      <FrontAxle maxSteering="0.5" .../>
      <RearAxle maxSteering="0.0" .../>
```

## Results

The evaluation in the thesis uses 50 structurally distinct Safety Pool scenarios. For each case, the controlled concrete scenario is the compiler input and the validated, simulation-tested OpenSCENARIO file is the ground truth. General-purpose LLMs, given the same concrete scenario, wrote the complete file in a single pass without schema guidance. Averages per scenario:

| Method | Tags | Values | Out-of-schema tags |
| --- | --- | --- | --- |
| Ground truth | 298 | 240 | 0% |
| **Scenario Compiler** | **381** | **294** | **0%** |
| Llama-3.1 70B | 90 | 74 | 42% |
| DeepSeek-R1 70B | 93 | 20 | 63% |
| Llama-3.1 8B | 67 | 41 | 73% |
| Mistral 7B Instruct | 54 | 27 | 74% |

The baselines write far fewer tags than the ground truth, and 42–74% of their tags are not defined in the XSD. The compiler writes no out-of-schema tags. It writes more tags than the ground truth because the schema traversal adds further schema-valid elements.

Text-to-Code fills 43% of the required values; Code Completion raises this to 96%.

Section-wise semantic scores, estimated by an LLM judge on a 0–1 scale:

| Section | Coverage | Missing | Contradiction | Hallucination |
| --- | --- | --- | --- | --- |
| FileHeader | 1.00 | 0.00 | 0.00 | 0.00 |
| Entities | 0.55 | 0.46 | 0.00 | 0.00 |
| Storyboard: Init | 0.80 | 0.20 | 0.06 | 0.06 |
| Storyboard: Story | 0.75 | 0.25 | 0.07 | 0.06 |
| Storyboard: StopTrigger | 1.00 | 0.00 | 0.00 | 0.00 |

Errors are mostly omissions rather than contradictions. Not every generated file runs in a simulator. The main causes are information from the concrete scenario that does not reach the XML, too many element instances from Text-to-Code (which leave many `UNKNOWN` values), and spatial or temporal values that the completion step cannot infer precisely. The SII 2026 paper reports the same comparison from an earlier run.

## Fine-tuning

The compiler uses Llama 3.1 8B adapted with LoRA to OpenSCENARIO and OpenDRIVE.

**Dataset.** No public dataset aligns scenario descriptions with OpenSCENARIO and OpenDRIVE files, so one was built from simulation-ready scenarios of the Safety Pool database: 60 structurally unique scenarios and 1,800 parameterized variants. For each scenario, a base LLM wrote a concrete scenario description from the `.xosc` and `.xodr` files, following a template derived from the Scenario Developer. Every description was then checked in the esmini simulator and corrected by hand. The dataset is not included because the Safety Pool files may not be redistributed.

![Dataset construction](docs/images/dataset_construction.png)

`build_dataset.py` turns the description/xosc/xodr triples into instruction datasets (JSON and CSV, Alpaca columns), one for `.xosc` and one for `.xodr`:

```sh
python -m fine_tuning.build_dataset data/annotated-dataset data/datasets
```

**Training runs.** The same task was trained with different frameworks and hardware:

| Run | Framework | Hardware | Files |
| --- | --- | --- | --- |
| LoRA, setup test on alpaca-cleaned | torchtune, single device | local workstation, 1× RTX 4090 | `torchtune/llama3_1_8b_lora_single_device.yaml` |
| LoRA on the xosc and xodr datasets (JSON and CSV) | torchtune, distributed | JUWELS, 1 node × 4 A100 | `torchtune/llama3_1_8b_lora_distributed.yaml`, `slurm/torchtune_lora.sbatch` |
| LoRA with DistributedDataParallel | PyTorch, PEFT | JUWELS, 2 nodes × 4 A100 | `pytorch/train.py --strategy ddp-lora` |
| Full fine-tuning with FSDP | PyTorch FSDP | JUWELS, 2 nodes × 4 A100 | `pytorch/train.py --strategy fsdp-full` |
| Base model vs. adapter outputs | transformers, PEFT | GPU or CPU | `pytorch/generate.py` |

LoRA settings: rank 8, alpha 16, no dropout, adapters on `q_proj` and `v_proj`; AdamW with learning rate 3e-4 and weight decay 0.01, cosine schedule with 100 warm-up steps, bf16 and activation checkpointing. The `.xosc` model was trained for 10 epochs with gradient accumulation 16, the `.xodr` model for 50 epochs without accumulation. In the `.xodr` run the mean training loss per epoch fell from 1.10 to 0.05:

![Training loss of the .xodr run](docs/images/training_loss.png)

On JUWELS the jobs run in the environment prepared under [Running on HPC](#running-on-hpc-juwels-booster):

```sh
# torchtune, one node with 4 GPUs (extra arguments are torchtune overrides)
export BASE_MODEL=$PROJECT/models/Llama-3.1-8B DATA_DIR=data/datasets FT_ENV=$PROJECT/$USER/envs/finetune
TARGET=xosc FORMAT=json sbatch fine_tuning/slurm/torchtune_lora.sbatch
TARGET=xodr sbatch fine_tuning/slurm/torchtune_lora.sbatch epochs=50 gradient_accumulation_steps=1

# plain PyTorch on 2 nodes x 4 GPUs
STRATEGY=fsdp-full sbatch fine_tuning/slurm/pytorch_multinode.sbatch --data data/datasets/xosc_dataset.json --epochs 10 --bf16

# compare the base model with an adapter
python -m fine_tuning.pytorch.generate --model $BASE_MODEL --adapter checkpoints/model-best \
  --target xosc --inputs data/annotated-dataset/description --out outputs/xosc
```

The PyTorch training builds each example as prompt plus target in one sequence and computes the loss on the target only. To use a fine-tuned checkpoint in the compiler, import the merged model into Ollama with [fine_tuning/ollama/Modelfile](fine_tuning/ollama/Modelfile) and pass its name with `--model`.

## Running on HPC (JUWELS Booster)

The benchmarks, the fine-tuning and the large-model inference ran on the JUWELS Booster module at the Jülich Supercomputing Centre (JSC). A Booster node has four NVIDIA A100 GPUs with 40 GB each (NVLink), 48 CPU cores (2× AMD EPYC 7402) and four InfiniBand HDR200 adapters.

| Job | Script | Resources | Runs |
| --- | --- | --- | --- |
| Compiler benchmark | `hpc/juwels/compiler_benchmark.sbatch` | 1 node, 4 GPUs | Ollama server and the generation or completion loop |
| LoRA fine-tuning | `fine_tuning/slurm/torchtune_lora.sbatch` | 1 node, 4 GPUs | torchtune `lora_finetune_distributed` |
| PyTorch fine-tuning | `fine_tuning/slurm/pytorch_multinode.sbatch` | 2 nodes, 8 GPUs | DDP with LoRA, or FSDP full fine-tuning |
| 405B inference | `hpc/juwels/vllm_multinode.sbatch` | 8 nodes, 32 GPUs | vLLM serving Llama-3.1-405B |

Compute nodes have no internet access, so environments and models are prepared on a login node:

```sh
jutil env activate -p <project>        # sets $PROJECT, $SCRATCH and the Slurm account
bash hpc/juwels/setup.sh "llama3.1:latest llama3.1:70b"    # venv, Ollama binary, models
bash fine_tuning/setup_env.sh "$PROJECT/$USER/envs/finetune"
bash hpc/juwels/vllm_env.sh
```

Jobs are submitted from the repository root:

```sh
sbatch hpc/juwels/compiler_benchmark.sbatch generation scenarios/ results/gen
sbatch hpc/juwels/compiler_benchmark.sbatch completion results/gen scenarios/
```

Configuration details:

- **Storage.** `$HOME` has a small quota. The Ollama binary and models (`OLLAMA_MODELS`), Python environments, model weights and checkpoints are kept in project or scratch storage (`hpc/juwels/env.sh`).
- **Offline compute nodes.** Jobs set `HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE` and `TRANSFORMERS_OFFLINE`. Weights & Biases logs in offline mode, and `fine_tuning/slurm/wandb_sync.sh` uploads the runs from a login node.
- **Ollama on a GPU node.** One Ollama server per node with `CUDA_VISIBLE_DEVICES=0,1,2,3` and `OLLAMA_SCHED_SPREAD=1`, so a 70B model is spread over all four GPUs. The compiler's LLM server runs next to it. `nvidia-smi` writes GPU utilization and memory every 5 s to a CSV file.
- **Multi-node rendezvous.** The first node of the allocation is the rendezvous host. On JSC systems the hostname with the suffix `i` resolves to the InfiniBand interface; `MASTER_ADDR` is set to that address, and `NCCL_SOCKET_IFNAME=ib0` and `GLOO_SOCKET_IFNAME=ib0` keep NCCL and Gloo on InfiniBand. `srun --cpu_bind=none` starts one `torchrun_jsc` agent per node (JSC's patched torchrun) with c10d rendezvous, `--nproc_per_node=gpu` and `is_host` set on node 0. `SRUN_CPUS_PER_TASK` passes the 48 cores of a task on to `srun`.
- **DDP and FSDP.** `--strategy ddp-lora` keeps a full model copy on every GPU and trains LoRA adapters only. `--strategy fsdp-full` trains all 8B parameters, sharded per `LlamaDecoderLayer` across 8 GPUs, optionally in bf16 mixed precision. The process group uses Gloo for CPU tensors and NCCL for GPU tensors; for saving, the full state dict is gathered on rank 0 with CPU offload.
- **vLLM on 8 nodes.** Llama-3.1-405B in fp16 (about 810 GB of weights) is served on 32 A100s: tensor parallelism 4 inside a node over NVLink and pipeline parallelism 8 across nodes over InfiniBand. Rank 0 exposes the OpenAI-compatible API on port 8000, the other ranks run headless. The job waits for `/health`, sends a test request and stops all ranks through a shared stop file. The environment uses the JSC module stack (`Stages/2024`, Python 3.11.3, CUDA 12).
- **Partitions.** `booster` for full runs, `develbooster` for short tests.

## Repository layout

```
scenario_compiler/   schema analysis, orchestrator, LLM server, completion, metrics, command line
  hints/             hint files for structure prompts
scripts/             benchmark loops for generation and completion
hpc/juwels/          environment, setup and batch jobs for JUWELS Booster (compiler benchmark, vLLM 405B)
fine_tuning/         dataset builder, torchtune configs, PyTorch DDP/FSDP training, inference, batch jobs
examples/            example concrete scenario
schemas/             place for the ASAM XSD files (not included)
tests/               unit tests with a small test schema and a scripted LLM
```

## Setup

Requires Python 3.10 or later (tested with 3.12) and [Ollama](https://ollama.com/).

```sh
git clone https://github.com/majidjegarian/scenario-compiler-llm-based-scenario-generation.git
cd scenario-compiler-llm-based-scenario-generation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
ollama pull llama3.1:latest
```

The OpenSCENARIO XSD is not included because it is copyright ASAM e.V. Download it from [asam.net](https://www.asam.net/standards/detail/openscenario-xml/) and save it as `schemas/OpenSCENARIO_1_3_1.xsd` (see [schemas/README.md](schemas/README.md)).

## Usage

### Compile a scenario

```sh
python -m scenario_compiler run \
  --xsd schemas/OpenSCENARIO_1_3_1.xsd \
  --scenario examples/cut_in_motorway.txt \
  --model llama3.1:latest \
  --out results/cut_in_motorway.xosc
```

This starts the LLM server, writes `cut_in_motorway.incomplete.xosc`, stops the server, runs the completion and writes `cut_in_motorway.xosc`. Questions and answers are logged to `cut_in_motorway.log`. After `pip install -e .` the same commands are available as `scenario-compiler`.

### Step by step

```sh
# terminal 1: LLM server for one scenario
python -m scenario_compiler serve --scenario examples/cut_in_motorway.txt --model llama3.1:latest

# terminal 2: Text-to-Code, then Code Completion
python -m scenario_compiler generate --xsd schemas/OpenSCENARIO_1_3_1.xsd --out incomplete.xosc --log run.log
python -m scenario_compiler complete --scenario examples/cut_in_motorway.txt --xml incomplete.xosc \
  --out final.xosc --strategy fill --diff
```

### Inspect and evaluate

```sh
python -m scenario_compiler tree --xsd schemas/OpenSCENARIO_1_3_1.xsd --element Storyboard
python -m scenario_compiler metrics results/ --xsd schemas/OpenSCENARIO_1_3_1.xsd
```

`metrics` reports per file and on average the number of tags, attribute values, `UNKNOWN` values, the share of filled values, and tags that are not declared in the XSD. Tags are found with a regular expression, so output of baseline LLMs that is not well-formed XML can be scored too.

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | `llama3.1:latest` | Ollama model; pass the fine-tuned model here |
| `--completion-model` | `--model` | model for Code Completion (`run`) |
| `--strategy` | `fill` | completion strategy |
| `--max-invalid` | 3 | wrong-type answers before the model is asked for a best estimate |
| `--max-retries` | 10 | re-asks before a structural default is used |
| `--temperature` | model default | sampling temperature |
| `--host`, `--port` | `127.0.0.1`, `65432` | LLM server address |

Each command prints its options with `--help`.

### Benchmark

```sh
MODELS="llama3.1:latest llama3.1:70b" REPEATS=10 XSD=schemas/OpenSCENARIO_1_3_1.xsd \
  scripts/benchmark_generation.sh scenarios/ results/gen
scripts/benchmark_completion.sh results/gen scenarios/
python -m scenario_compiler metrics results/gen --xsd schemas/OpenSCENARIO_1_3_1.xsd
```

Every scenario (`.txt` or `.json`) is compiled several times per model to capture the run-to-run variance of the LLM. Results are stored as `<model>/<format>/<scenario>/NN.incomplete.xosc`, `NN.xosc` and `NN.log`.

## Tests

```sh
pip install xmlschema    # optional; enables the schema validation tests
python -m unittest
```

The tests need no Ollama server or model; a scripted LLM answers the questions. They cover the schema tree, type checks, the orchestrator (repeated elements, choices, recursion guard, retries, validity against a small test schema), the socket protocol, the completion strategies, the metrics and the fine-tuning data preparation. If `OSC_XSD` points to an OpenSCENARIO XSD, one more test checks that a generated file validates against it.

## Publications

The thesis framework is described in the following papers. If you use this work, please cite them.

- M. Jegarian, S. Hanifehbakkheyrabadi, J. Freyer, K. Bause and T. Düser, "Integrating RAG and Reasoning for the Realization of a Concrete Driving Scenario within an LLM-Based Framework," *2025 IEEE International Automated Vehicle Validation Conference (IAVVC)*, 2025. [doi:10.1109/IAVVC61942.2025.11219551](https://doi.org/10.1109/IAVVC61942.2025.11219551)
- M. Jegarian, A. K. Esfahani, K. Bause and T. Düser, "A LLM-Assisted Compiler for Generating Standard-Compliant Driving Scenarios from Natural Language," *2026 IEEE/SICE International Symposium on System Integration (SII)*, pp. 1161–1167, 2026. [doi:10.1109/SII64115.2026.11404441](https://doi.org/10.1109/SII64115.2026.11404441)

```bibtex
@inproceedings{jegarian2025rag,
  title     = {Integrating RAG and Reasoning for the Realization of a Concrete Driving Scenario within an LLM-Based Framework},
  author    = {Jegarian, Majid and Hanifehbakkheyrabadi, Shahrzad and Freyer, Jonas and Bause, Katharina and D{\"u}ser, Tobias},
  booktitle = {2025 IEEE International Automated Vehicle Validation Conference (IAVVC)},
  pages     = {1--8},
  year      = {2025},
  doi       = {10.1109/IAVVC61942.2025.11219551}
}

@inproceedings{jegarian2026compiler,
  title     = {A LLM-Assisted Compiler for Generating Standard-Compliant Driving Scenarios from Natural Language},
  author    = {Jegarian, Majid and Esfahani, Amir K. and Bause, Katharina and D{\"u}ser, Tobias},
  booktitle = {2026 IEEE/SICE International Symposium on System Integration (SII)},
  pages     = {1161--1167},
  year      = {2026},
  doi       = {10.1109/SII64115.2026.11404441}
}
```

## Acknowledgments

I would like to acknowledge my PhD supervisor, [Univ.-Prof. Dr.-Ing. Tobias Düser](https://www.ipek.kit.edu/21_10602.php), for his guidance and support. I also thank Amir K. Esfahani for his contributions to this project as my student research assistant (HiWi). 

The computing time was provided by the Gauss Centre for Supercomputing e.V. ([www.gauss-centre.eu](https://www.gauss-centre.eu)) through the John von Neumann Institute for Computing (NIC) on the GCS Supercomputer JUWELS at the Jülich Supercomputing Centre (JSC).

## License

The code is released under the [MIT License](LICENSE). The ASAM OpenSCENARIO schema is not included (copyright ASAM e.V.), and neither are the Safety Pool scenarios or the dataset derived from them.
