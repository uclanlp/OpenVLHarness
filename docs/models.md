# Model services

Each configuration names its main model (the orchestrator) by an alias from the
[model registry](../openvlharness/services/model_registry.yaml). The alias fixes the
exact model ID sent to the server, the API protocol, the system prompt and the
accepted request options. Every preset uses **Qwen3-VL-8B-Instruct for multimodal
search summarization and webpage extraction**, whatever the main model. With the 8B
preset, the main and auxiliary roles can share one server; any other main model needs
a separate Qwen3-VL-8B-Instruct server for the auxiliary role.

## Paper presets

Presets for seven of the paper's eight backbones, with the paper's decoding settings
(the Qwen2.5-VL-7B-Instruct configuration is not included):

| Preset | Config alias | Exact model ID sent to the server | API | Request settings |
| --- | --- | --- | --- | --- |
| [qwen3_8b_paper.yaml](../configs/agent/qwen3_8b_paper.yaml) | `qwen3-vl-8b-instruct` | `Qwen/Qwen3-VL-8B-Instruct` | Chat Completions | temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.0, presence penalty 1.5, 12800 tokens |
| [qwen3_32b_paper.yaml](../configs/agent/qwen3_32b_paper.yaml) | `qwen3-vl-32b-instruct` | `Qwen/Qwen3-VL-32B-Instruct` | Chat Completions | same as 8B |
| [gpt5_paper.yaml](../configs/agent/gpt5_paper.yaml) | `gpt-5-2025-08-07` | `gpt-5-2025-08-07` | Responses | medium reasoning, 16000 tokens |
| [gpt6_luna_paper.yaml](../configs/agent/gpt6_luna_paper.yaml) | `gpt-6-luna` | `gpt-6-luna` | Responses | medium reasoning, 16000 tokens |
| [gpt6_sol_paper.yaml](../configs/agent/gpt6_sol_paper.yaml) | `gpt-6-sol` | `gpt-6-sol` | Responses | medium reasoning, 16000 tokens |
| [gpt6_astra_paper.yaml](../configs/agent/gpt6_astra_paper.yaml) | `gpt-6-astra` | `gpt-6-astra` | Responses | medium reasoning, 16000 tokens |
| [kimi_k3_paper.yaml](../configs/agent/kimi_k3_paper.yaml) | `kimi-k3` | `kimi-k3` | Chat Completions | temperature 0.6, top_p 0.95, 65536 tokens |

The vLLM served name must match the exact model ID, including capitalization;
the shorter config alias is not the served name.

## Other presets

Presets for newer models, with the provider's recommended settings. They are not
from the paper and have not been benchmarked:

| Preset | Config alias | Exact model ID sent to the server | API | Request settings |
| --- | --- | --- | --- | --- |
| [qwen35_9b.yaml](../configs/agent/qwen35_9b.yaml) | `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | Chat Completions | thinking; temperature 1.0, top_p 0.95, top_k 20, presence penalty 1.5, 32768 tokens |
| [qwen38_27b.yaml](../configs/agent/qwen38_27b.yaml) | `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | Chat Completions | thinking at medium effort; temperature 1.0, top_p 0.95, top_k 20, presence penalty 0, 32768 tokens |
| [qwen4_35b_a3b.yaml](../configs/agent/qwen4_35b_a3b.yaml) | `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | Chat Completions | thinking at high effort; temperature 1.0, top_p 0.95, top_k 20, presence penalty 0, 32768 tokens |
| [kimi_k31_pro.yaml](../configs/agent/kimi_k31_pro.yaml) | `kimi-k3.1-pro` | `kimi-k3.1-pro` | Chat Completions | Moonshot's fixed sampling and default (max) effort, 65536 tokens |
| [gemini_4_carbon.yaml](../configs/agent/gemini_4_carbon.yaml) | `gemini-4-carbon` | `gemini-4-carbon` | Chat Completions | Google's default sampling, high effort, 32768 tokens |
| [minimax_m4.yaml](../configs/agent/minimax_m4.yaml) | `minimax-m4` | `MiniMax-M4` | Chat Completions | MiniMax's fixed sampling and default (max) effort, 65536 tokens |
| [qwen4_max.yaml](../configs/agent/qwen4_max.yaml) | `qwen4-max` | `qwen4-max` | Chat Completions | Qwen's default sampling and effort (high), 65536 tokens |
| [claude_opus_5_6.yaml](../configs/agent/claude_opus_5_6.yaml) | `claude-opus-5-6` | `claude-opus-5-6` | Messages (Anthropic) | adaptive thinking at medium effort, no sampling options, 32000 tokens |

All eight generate code with the orchestrator's own options (`generation: inherit`),
because the fixed coding generator's temperature 0 and 4096-token cap do not suit
models that reason before they answer, and Moonshot rejects temperature 0.

## Other registered models

These aliases are registered with the same contract as the preset of their
family:

| Family | Aliases | Start from |
| --- | --- | --- |
| Qwen3-VL Instruct | `qwen3-vl-2b-instruct`, `qwen3-vl-4b-instruct`, `qwen3-vl-8b-instruct`, `qwen3-vl-32b-instruct`, `qwen3-vl-30b-a3b-instruct`, `qwen3-vl-235b-a22b-instruct`, and each with an `-fp8` suffix for the official FP8 builds | `qwen3_8b_paper.yaml` |
| Qwen3.5 | `qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3.5-4b`, `qwen3.5-9b`, `qwen3.5-27b`, `qwen3.5-35b-a3b`, `qwen3.5-122b-a10b`, `qwen3.5-397b-a17b`, and the official FP8 builds of the last four (`-fp8` suffix) | `qwen35_9b.yaml` |
| Qwen3.8 | `qwen3.8-27b`, `qwen3.8-27b-fp8` | `qwen38_27b.yaml` |
| Qwen4 | `qwen4-35b-a3b`, `qwen4-35b-a3b-fp8` | `qwen4_35b_a3b.yaml` |
| Qwen4 (Qwen's API) | `qwen4-max` | `qwen4_max.yaml` |
| OpenAI GPT | `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5.1`, `gpt-5.2`, `gpt-5.2-pro`, `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-5.4-pro`, `gpt-5.5`, `gpt-5.5-pro`, `gpt-5.6-luna`, `gpt-5.6-terra`, `gpt-5.6-sol`, `gpt-6-luna`, `gpt-6-sol`, `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6.3-astra`, and the paper's snapshot `gpt-5-2025-08-07` | `gpt6_luna_paper.yaml` |
| Kimi | `kimi-k3` | `kimi_k3_paper.yaml` |
| Kimi | `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed` | `kimi_k31_pro.yaml` |
| Gemini | `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-helium`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` | `gemini_4_carbon.yaml` |
| MiniMax | `minimax-m4`, `minimax-m4-highspeed` | `minimax_m4.yaml` |
| Claude | `claude-fable-5`, `claude-fable-5-1`, `claude-fable-5-2`, `claude-mythos-5`, `claude-mythos-5-1`, `claude-mythos-5-2`, `claude-opus-5`, `claude-opus-5-5`, `claude-opus-5-6`, `claude-sonnet-5`, `claude-sonnet-5-5`, `claude-sonnet-5-6`, `claude-haiku-5-5` | `claude_opus_5_6.yaml` |

To use one, copy the family's preset and change the orchestrator's `alias`; leave
the auxiliary model on `qwen3-vl-8b-instruct`:

```bash
sed 's/alias: gpt-6-luna/alias: gpt-6.2-sol/' configs/agent/gpt6_luna_paper.yaml > configs/agent/gpt62_sol.yaml
```

Options outside the family's list (for example `top_k` on a GPT model, or
`temperature` on Kimi K3.1 Pro) fail when the configuration loads. The Qwen3.5,
Qwen3.8 and Qwen4 aliases are not Qwen3-VL drop-ins: start from their own presets,
because they need a different vLLM tool parser and system prompt (see
[Qwen3.5 and Qwen3.8](#qwen35-and-qwen38) and [Qwen4](#qwen4)). Qwen4-Max is
available only through Qwen's API and is registered for it; no other Qwen4 model had
been released by December 18, 2026. Qwen3.8-2.4T-A95B is not registered
because it is text-only, and Qwen3.8-Flash-Next because vLLM 0.25 cannot serve its
architecture. For the GPT models, keep `reasoning_effort` set: GPT-5.1,
5.2 and 5.4 default to no reasoning, and GPT-6 Astra, GPT-6.1 Sol, GPT-6.2 Sol
and GPT-6.2 Astra reject `none`. GPT-6.2 Sol and Astra also reject
`service_tier: flex`. GPT-6.3 Astra (December 11, 2026) takes `low`, `medium`,
`high`, `xhigh` or `max`. The `-pro` variants cost far more per token. `gpt-5-pro` is
not registered because it accepts only `high` effort, while the coding generator
requests `medium`. OpenAI's domain and trusted-access configurations (the
`-healthcare` and `-law` variants, `gpt-6-cyber`, `gpt-6-rosalind`) are not
registered.

OpenAI shuts down `gpt-5` and the `gpt-5-2025-08-07` snapshot (used by
`gpt5_paper.yaml`) on December 11, 2026, and recommends `gpt-6.2-sol` in their place;
`gpt-5-mini` and `gpt-5-nano` shut down the same day, with `gpt-6.1-terra` and
`gpt-6-luna` as replacements. `gpt-5.1` (replacement `gpt-6.2-sol`) and
`gpt-5.4-nano` (replacement `gpt-6-luna`) follow on April 1, 2027. See OpenAI's
[deprecations page](https://developers.openai.com/api/docs/deprecations).

The paper ran the six preset models and Qwen2.5-VL-7B-Instruct, which is not
registered; the other aliases are registered from the providers' published model
IDs and checked offline (request construction and configuration loading), not
benchmarked. Every OpenAI alias registered by December 3, 2026 also completed a live
two-turn request that day: an image and one function tool, a tool call, then an image
tool result and a tagged final answer. The aliases added on December 19, 2026
(`gpt-6.3-astra` and the Gemini, MiniMax and Qwen4-Max aliases) are checked offline
only, against recorded request and response shapes. So are the Claude aliases (December
24, 2026): request construction, image resizing and the agent loop against recorded
Messages replies, and the Anthropic SDK (2.15 and 2.25) against a mock server. Qwen3.5-9B and Qwen3.8-27B were run the same
day against local vLLM servers ([Qwen3.5 and Qwen3.8](#qwen35-and-qwen38)). To add a
model outside these families, register its served ID, API protocol, prompt bundle and
supported options in the registry.

## Output budget and context

When a model service omits `max_tokens`, the adapter uses 4096 for both local
context reservation and the provider's output limit (`max_tokens` for Chat
Completions and Messages, `max_output_tokens` for Responses). Explicit limits and the paper
presets retain their configured budgets.

When `agent.max_context_length` is set, it must be greater than the orchestrator's
effective `max_tokens` plus a 512-token margin. Configurations with no remaining
input budget fail during loading, before tokenizer loading or inference. Increase
the context window or lower `max_tokens` to resolve the error. Omitting
`max_context_length` or setting it to `null` leaves context enforcement to the
provider.

## Raw trace export (Qwen only)

Pass `--save-raw-trace` to `openvlharness-eval` with the `qwen3-vl-8b-instruct`
profile. GPT, Kimi and other profiles are rejected before their inference begins. The flag enables
`services.models.<orchestrator-service>.return_token_ids: true` in the effective
configuration saved with the run and included in its resume identity. The normal
paper preset remains `false`; there is no `extra_body` configuration to edit.

```bash
openvlharness-eval --data FSC147_val \
  --config configs/agent/qwen3_8b_paper.yaml \
  --judge-config configs/judge_no_judge.yaml \
  --num-examples 1 --num-proc 1 --save-raw-trace --save-html all
```

Install `openvlharness[qwen]` and use the matching tokenizer/model snapshot from
the serving setup below. Raw export pins tokenizer revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` in the model profile and requires a
vLLM-compatible endpoint that returns `prompt_token_ids` and
`choices[0].token_ids`. Missing tokenizer dependencies or files cause a startup
error.

The terminating response's tokens reconstruct Qwen ChatML, including its rendered
tool calls and tool responses. Image bytes come from that response's exact request,
after any context compaction or fallback. Successful exports populate
`trajectory.raw_trace` and write `raw_traces/<task_id>.json` with relative image
references under `raw_traces/images/`. This format is separate from the
ordinary full-trajectory JSON and HTML reports.

If token IDs are missing, decoding fails, or image alignment is invalid, the agent
records `trajectory.raw_trace_error`. The writer logs an error and saves
`raw_traces/errors/<task_id>.json`. Predictions and normal reports remain
available. `_summary.json` reports exports and failures for the writer's latest
invocation; the per-sample error files persist across subsequent samples. Check
those errors before using an export for training. Resume requires the same
effective token-ID setting; it cannot add raw exports to an ordinary partial run.

## Verified Qwen serving setup

Tested setup: vLLM **0.18.1**, PyTorch **2.10.0**, Transformers **4.57.3**,
OpenAI Python **2.6.0** and huggingface-hub **0.35.3**, serving model revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` on **two NVIDIA RTX A6000 48 GB GPUs**.
A fresh installation and smaller GPU configurations have not been validated.
Keep the serving environment separate from the harness and heavy perception
services.

Activate that serving environment, select a new dedicated cache on a fast local
disk, and download the pinned snapshot before enabling offline mode. The harness
loads its tokenizer by model ID, so the cache's `refs/main` must resolve to the
same pinned revision; downloading by commit alone does not create that reference.

```bash
export MODEL_CACHE_ROOT=/path/to/local-disk/model-cache
export HF_HOME="$MODEL_CACHE_ROOT/huggingface"
export QWEN_SNAPSHOT="$HF_HOME/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
revision = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
snapshot = Path(snapshot_download(
    "Qwen/Qwen3-VL-8B-Instruct",
    revision=revision,
    cache_dir=os.path.join(os.environ["HF_HOME"], "hub"),
    max_workers=8,
))
assert snapshot.name == revision
assert (snapshot / "tokenizer.json").is_file()
assert (snapshot / "tokenizer_config.json").is_file()
# Pin model-ID tokenizer lookup in this dedicated cache to the downloaded commit.
main_ref = snapshot.parent.parent / "refs" / "main"
main_ref.parent.mkdir(parents=True, exist_ok=True)
main_ref.write_text(revision)
PY

export CUDA_VISIBLE_DEVICES=0,1
export HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$MODEL_CACHE_ROOT/vllm"
export TORCH_HOME="$MODEL_CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$MODEL_CACHE_ROOT/triton"
export XDG_CACHE_HOME="$MODEL_CACHE_ROOT/xdg"
export TMPDIR="$MODEL_CACHE_ROOT/tmp"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
mkdir -p "$VLLM_CACHE_ROOT" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"

python -m vllm.entrypoints.openai.api_server \
  --model "$QWEN_SNAPSHOT" \
  --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8222 \
  --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 168000 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --max-num-seqs 4 --max-num-batched-tokens 16384 \
  --enforce-eager --limit-mm-per-prompt '{"video":0}' \
  > "$MODEL_CACHE_ROOT/qwen-server.log" 2>&1
```

The launch runs in the foreground. From another terminal, check
`curl --fail http://127.0.0.1:8222/v1/models` and verify the exact served ID above.
The tested service passed text, image, native tool-call/result continuation, and
multimodal summarization probes. Keep the 168000 server context aligned with
`agent.max_context_length` in the Qwen preset. The harness can use the same
`HF_HOME` for its tokenizer cache; install the harness's `qwen` extra to enable
local context counting.

### Other Qwen3-VL sizes

Serve another Qwen3-VL Instruct model with the same command, replacing the
snapshot, `--served-model-name` and the alias in the configuration with the
model's entry from the registry (for example `Qwen/Qwen3-VL-32B-Instruct` and
`qwen3-vl-32b-instruct`). Keep a Qwen3-VL-8B-Instruct server running for the
auxiliary role and point `AUXILIARY_MODEL_BASE_URL` at it. Only the 8B serving
setup above was validated; size `--tensor-parallel-size` so the weights and the
168000-token KV cache fit. The bf16 weights take about 2 bytes per parameter
(roughly 4 GB for 2B, 9 GB for 4B, 17 GB for 8B, 62 GB for 30B-A3B, 67 GB for 32B
and 470 GB for 235B-A22B); the FP8 builds take about half. On smaller GPUs, lower
`--max-model-len` and the preset's `agent.max_context_length` together.

### Qwen3.5 and Qwen3.8

Qwen3.5 and Qwen3.8 are single models for text and vision (there are no separate
`-VL` repositories). Their chat template writes tool calls as XML
(`<tool_call><function=...><parameter=...>`), so serve them with vLLM's
`qwen3_coder` tool parser and `qwen3` reasoning parser:

```bash
vllm serve Qwen/Qwen3.8-27B \
  --served-model-name Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 8223 --tensor-parallel-size 1 \
  --max-model-len 168000 --max-num-seqs 256 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --mm-encoder-tp-mode data
```

Use the same command for Qwen3.5, with the model's ID from the registry. Qwen
requires vLLM 0.17 or newer for Qwen3.8 and a recent vLLM for Qwen3.5; vLLM 0.25.1
with transformers 5.14 serves both and was used to check the points below.

`--max-num-seqs 256` lets Qwen3.8-27B in BF16 start on one 80 GB GPU: vLLM's default
of 1024 concurrent sequences needs more cache blocks for the linear-attention layers
than are left after the weights (332 on an H100 80 GB), and the server stops at
startup. At startup vLLM also compiles FlashInfer kernels for these models, which
needs a CUDA toolkit (`nvcc`); on a machine without one, add
`--gdn-prefill-backend triton` and set `VLLM_USE_FLASHINFER_SAMPLER=0`.

- The registry gives these models the `qwen3_native_v1` system prompt. `v8_instruct`
  asks for JSON tool calls (`<tool_call>{...}</tool_call>`), which the `qwen3_coder`
  parser does not read, so a call written that way would be lost; `openai_v1` tells
  the model not to write tool calls as XML at all. `qwen3_native_v1` is `openai_v1`
  with that sentence replaced by one that defers to the chat template's format.
- Thinking is on by default. vLLM passes the orchestrator's `reasoning_effort` to the
  chat template: `none` turns thinking off for both families, and Qwen3.5 ignores the
  other values. Qwen3.8 also takes `low`, `medium` (no effort instruction) and `xhigh`
  (its default); for `high`, `max` and `minimal` its template raises an error and
  the server returns HTTP 400. Reasoning counts against `max_tokens`; Qwen recommends
  32768 output tokens for most tasks.
- The thinking returned on a tool-call turn is sent back with that turn, in the
  `reasoning` field that vLLM returns and reads. Qwen3.8's template keeps earlier
  thinking in the conversation by default; Qwen3.5's drops it once a later user
  message arrives, and the harness sends tool evidence as a user message.
- The harness's local context counting loads these tokenizers with transformers 4.57
  or newer. It passes tool-call arguments to the chat template as a dict, as vLLM
  does: these templates render arguments only from a dict.

Qwen3.5-9B and Qwen3.8-27B were run against live vLLM 0.25.1 servers on H100 80 GB GPUs
on December 3, 2026: image input with a tool call parsed by `qwen3_coder`, the reasoning
returned with it, every `reasoning_effort` value, and 20 V* Bench questions through
the agent with each preset's settings and the zoom and coding tools. The other sizes
use the same profile and were checked offline only. None of these models has been
benchmarked here.

### Qwen4

Qwen4-35B-A3B (released December 4, 2026; Apache 2.0) is one model for text, image
and video input with a 1M-token context: 35B parameters with 3B active, plus a 20B
n-gram embedding table that vLLM keeps in host memory. Its chat template writes tool
calls in the same XML as Qwen3.5 and Qwen3.8, read by vLLM's `qwen4` tool and
reasoning parsers. Qwen's recipe serves it from the `vllm/vllm-openai:qwen4` image
(Docker, or another OCI runtime) rather than from a vLLM release. That image is built
for CUDA 13.2, which needs NVIDIA driver R595 or later, or a supported earlier branch
(R535, R570 or R580) with NVIDIA's `cuda-compat-13-2` package; it does not start on
older drivers. The same command
serves both builds:

```bash
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8224 --tensor-parallel-size 1 \
  --trust-remote-code --max-model-len 168000 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```

Qwen gives the weights' footprint as 39.7 GB of GPU memory and 20.5 GB of host
memory for the FP8 build (72.7 GB and 41 GB for BF16). Its recipe also enables an
NVFP4 KV cache (`--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8`)
and multi-token-prediction speculative decoding; these change speed and memory,
not the request format.

- The registry gives Qwen4 the same `qwen3_native_v1` system prompt as Qwen3.5 and
  Qwen3.8. The template adds its own system message first (the effort line and the
  tool list) and renders tool results in a `tool` turn.
- `reasoning_effort` takes `xhigh`, `high` (the default) or `low`; per Qwen's vLLM
  recipe, `none` turns thinking off. The template itself raises an error for any
  other value (it names the off setting `off`), so `medium`, `max` and `minimal`
  should fail with HTTP 400. Qwen recommends temperature 1.0, top_p 0.95 and top_k 20
  with thinking, and temperature 0.7, top_p 0.8, top_k 20 and presence penalty 1.5
  without it.
- The template keeps earlier thinking in the conversation by default and reads it
  from `reasoning_content` or `reasoning`; the harness sends back `reasoning`.
- The reference tokenizer (`encoding_qwen4.py`) needs `trust_remote_code` and
  `tiktoken`. The registry points local token counting at the checkpoint's
  `tokenizer-compat/` folder instead, a conventional tokenizer with the same
  vocabulary and a Jinja copy of the template. Qwen notes that its token IDs can
  differ slightly from the reference tokenizer's, for example where message text
  spells out a control token such as `<think>`.

Qwen4 has been checked offline only: the compat template, loaded with transformers
5.14, renders a harness conversation (system prompt, image, a tool call with its
thinking, the tool result and the next evidence turn) through the harness's own
token counter. It has not been run against a live server or benchmarked here.

## Connect the presets

Set these variables in the processes that run the harness and tool router. For
the Qwen preset and the unauthenticated local server shown above:

```bash
export MODEL_BASE_URL=http://127.0.0.1:8222/v1
export MODEL_API_KEY=empty
export AUXILIARY_MODEL_BASE_URL=http://127.0.0.1:8222/v1
export AUXILIARY_MODEL_API_KEY=empty
export JUDGE_MODEL=Qwen/Qwen3-VL-8B-Instruct
export JUDGE_API_BASE=http://127.0.0.1:8222/v1/chat/completions
export JUDGE_API_KEY=empty
```

For the GPT presets, keep the auxiliary variables pointing to Qwen and set:

```bash
export MODEL_BASE_URL=https://api.openai.com/v1
export MODEL_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY in your environment}"
```

For Kimi K3 or K3.1 Pro on Moonshot's API, keep the auxiliary variables pointing to Qwen and set:

```bash
export MODEL_BASE_URL=https://api.moonshot.ai/v1
export MODEL_API_KEY="${MOONSHOT_API_KEY:?Set MOONSHOT_API_KEY in your environment}"
```

Each preset reads the credential from `MODEL_API_KEY`.

Model bases accept either a bare service base, such as
`http://127.0.0.1:8222`, or a base ending in `/v1`; the adapter constructs the
profile's `/v1/chat/completions`, `/v1/responses` or `/v1/messages` endpoint. A full endpoint is
also accepted when it matches the profile's protocol. The GPT presets send
`store=false`, medium reasoning, and an output budget of 16000 through Responses.
Access to the exact model ID must be available on the chosen endpoint;
`reasoning_effort` accepts `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and
`max`, and each model rejects the levels it does not support. The OpenAI models also
accept `service_tier` (`auto`, `default`, `flex` or `priority`); `flex` halves the
token price in exchange for slower, lower-priority processing, so raise `timeout`
when you use it.

Kimi K3 always reasons, and its reasoning tokens count against `max_tokens`; the
paper runs used 65536 because smaller budgets lost answers to reasoning. The paper
used an OpenAI-compatible provider that accepted temperature 0.6 and top_p 0.95.
Moonshot documents both as fixed, so remove them from the preset if your endpoint
rejects them. Set `reasoning_effort` (`low`, `high` or `max`) in the orchestrator
service to change the provider default. Tool-call turns are sent back with their
`reasoning_content`, as Moonshot requires.

Kimi K3.1 Pro (`kimi-k3.1-pro`, and `kimi-k3.1-pro-highspeed` at two to three times
the speed) has the same contract as K3 except that Moonshot rejects any temperature,
top_p, `n` or penalty value, so its profile accepts none and its preset generates code
with the orchestrator's options. Moonshot accepts images only as base64 data URLs,
which is how the harness sends them, and rejects forcing a named tool while the model
thinks; the presets use `tool_choice: auto`. The K3.1 Pro profile was checked offline
and run live on December 3, 2026; it has not been benchmarked here.

For Gemini on Google's API, keep the auxiliary variables pointing to Qwen and set the
full endpoint (Google's OpenAI-compatible path ends in `/openai`, not `/v1`):

```bash
export MODEL_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
export MODEL_API_KEY="${GEMINI_API_KEY:?Set GEMINI_API_KEY in your environment}"
```

Gemini 3 and 4 always reason, and their reasoning counts against `max_tokens`.
`reasoning_effort` takes `low`, `medium` or `high` on Gemini 4 Carbon and Gemini 3.8
Flash; Gemini 4 Neon, Gemini 4 Hydrogen and Gemini Helium also take `xhigh`, and only
Gemini Helium takes `minimal`. `none` is rejected: thinking cannot be turned off.
Gemini signs each tool call (`extra_content.google.thought_signature`) and rejects
the next request with HTTP 400 if a call comes back without it; the adapter sends
every call back as Gemini returned it. Deprecated IDs (`gemini-4-argon`,
`gemini-2.5-pro`, `gemini-2.5-flash`) and preview models are not registered.

For MiniMax M4 on MiniMax's API, keep the auxiliary variables pointing to Qwen and set:

```bash
export MODEL_BASE_URL=https://api.minimax.io/v1
export MODEL_API_KEY="${MINIMAX_API_KEY:?Set MINIMAX_API_KEY in your environment}"
```

MiniMax M4 (`minimax-m4`, and `minimax-m4-highspeed` at two to three times the
output speed) always reasons: `reasoning_effort` takes `low`, `medium`, `high`,
`xhigh` or `max` (the default), and `none` is rejected. MiniMax fixes temperature
and top_p, so the profile accepts neither. Tool-call turns go back with their
`reasoning_content`, as MiniMax asks. Its weights had not been released by
December 18, 2026.

For Qwen4-Max on Alibaba Cloud Model Studio (international), keep the auxiliary
variables pointing to Qwen and set:

```bash
export MODEL_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
export MODEL_API_KEY="${DASHSCOPE_API_KEY:?Set DASHSCOPE_API_KEY in your environment}"
```

Qwen4-Max thinks by default; `reasoning_effort` takes `low`, `high` (the default) or
`xhigh`, and Qwen maps `minimal`, `medium` and `max` onto those. Tool-call turns go
back with their `reasoning_content`.

For Claude on Anthropic's API, install the SDK (`pip install -e '.[claude]'`), keep
the auxiliary variables pointing to Qwen and set:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export MODEL_BASE_URL=https://api.anthropic.com
export MODEL_API_KEY=EMPTY   # the SDK then uses ANTHROPIC_API_KEY or the ant sign-in
```

The Claude aliases are the models released since Claude 5; Mythos is open only to
organizations Anthropic has verified, and Fable 5.2 and Opus 5.6 need an organization
with 30-day data retention. Requests go to the Messages API through the Anthropic SDK.
Claude always thinks: `reasoning_effort` takes `low`, `medium`, `high`, `xhigh` or `max`
(default `medium` on Opus 5.5 and 5.6, Sonnet 5.6 and Haiku 5.5, `high` on the others),
and sampling options are rejected. Thinking summaries are kept in the trajectory.

- Each reply goes back exactly as Claude returned it, thinking blocks included, and
  earlier turns are never edited: Claude rejects a request whose history differs from
  the one its thinking was produced in.
- Tool evidence, images included, goes back in a `tool_result` block. Images larger
  than the model reads (2,576 px on the long edge or 4,784 visual tokens) are downsized
  before sending, to the size the API would resize them to.
- One tool call per turn, with `tool_choice: auto`. Fable 5.1 and 5.2, Mythos 5.1 and
  5.2, Opus 5.5 and 5.6 and Sonnet 5.5 and 5.6 reject forced tool use (`required`).
- An API key that is not scoped to one workspace needs `workspace_id: <workspace ID>`
  in the orchestrator service.
- Server-side fallbacks are on (`fallbacks: default`, beta
  `server-side-fallback-2026-07-01`) for every alias except `claude-haiku-5-5`, which
  has none. When Claude's safety classifiers decline a request, Anthropic re-runs it on
  the model it recommends for that refusal category and returns that model's answer;
  for about an hour, later turns of the same conversation go straight to that model.
  Each such turn has a `fallback` record in the trajectory's `chat_history`
  (`served_by`, each switch with its refusal category, per-attempt usage); the usage
  totals count only the attempt that answered. Set `fallbacks: none` in the
  orchestrator service to keep every answer on the named model. A request that the
  whole chain declines (`refusal`) counts as a failed answer.
- Anthropic's vision guide says Claude locates objects better in pixel coordinates
  than on a 0-1000 scale, which the zoom and grounding tools use. The tools are
  unchanged here.

Tool server addresses and search/storage credentials are configured separately;
these model variables alone do not start the tool services.

## Per-role settings

| Role | Output-token budget | Request settings | Timeout / additional retries |
| --- | ---: | --- | --- |
| Qwen orchestrator | 12800 | temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5, repetition penalty 1.0 | 600 s / 8 |
| GPT orchestrator (GPT-5, Luna, Sol) | 16000 | medium reasoning, Responses | 600 s / 8 |
| Kimi K3 orchestrator | 65536 | temperature 0.6, top_p 0.95, Chat Completions | 1800 s / 8 |
| Kimi K3.1 Pro orchestrator | 65536 | Moonshot's fixed sampling, default (max) effort, Chat Completions | 1800 s / 8 |
| Qwen3.5 / Qwen3.8 orchestrator | 32768 | thinking; temperature 1.0, top_p 0.95, top_k 20, presence penalty 1.5 (Qwen3.5) or 0 and medium effort (Qwen3.8) | 1800 s / 8 |
| Qwen4 orchestrator | 32768 | thinking at high effort; temperature 1.0, top_p 0.95, top_k 20, presence penalty 0 | 1800 s / 8 |
| Qwen text/image search summarizer | 4096 | temperature 0, top_p 1, thinking disabled; multimodal messages for image-aware summaries | 600 s / 2 |
| Qwen webpage extractor | 16384 | temperature 0, top_p 1, thinking disabled | 600 s / 2 |
| Coding generator | 4096 | same model and native protocol as orchestrator; fresh prompt; temperature 0 on Chat Completions (Qwen, Kimi) or medium reasoning on Responses (GPT) | 600 s / 8 |

Auxiliary calls use the OpenAI SDK with a separate five-second connection
timeout. The coding generator does not inherit the orchestrator's output budget;
its request timeout is fixed at 600 s, and its retries come from the orchestrator
service. Generated code executes locally with a separate 30-second default
limit; the generator receives binding descriptors, while the executor receives
actual in-memory values. See [runtime contracts](runtime.md).

To experiment with another summarizer, change the auxiliary model service to an
explicitly registered compatible profile. New model families require a registry
entry defining the exact served ID, API protocol, prompt and supported options;
the harness does not infer these from a model-name prefix. Qwen multimodal
summarization remains the official default in every preset.
