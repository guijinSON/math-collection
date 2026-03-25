#!/usr/bin/env python3
"""
Offline batch classification for math problems using vLLM.generate.

What this does
- Reads problems from CSV, JSONL, or Parquet without using any online inference API.
- Formats prompts with each model family's native chat template.
- Supports GPT OSS via Harmony token rendering, DeepSeek V3, Qwen3, and generic chat models.
- Saves one Parquet shard per processed batch into output_dir/data/.
- Optionally uploads each shard to a Hugging Face dataset repo immediately after saving.

Typical usage
python classify_questions_vllm.py \
  --input-path /path/to/problems.csv \
  --text-column problem \
  --model deepseek-ai/DeepSeek-V3.1 \
  --output-dir ./runs/classify_deepseek \
  --repo-id amphora/math-collection \
  --split-name metadata \
  --batch-size 10000 \
  --tensor-parallel-size 8

Notes
- This script intentionally uses LLM.generate, not LLM.chat.
- For GPT OSS, openai-harmony is the correct native formatter and parser for offline direct sampling.
- For DeepSeek and Qwen, reasoning parsing is done with model-aware best-effort parsing of think blocks.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

try:
    from openai_harmony import (
        Conversation,
        DeveloperContent,
        HarmonyEncodingName,
        Message,
        ReasoningEffort,
        Role,
        SystemContent,
        load_harmony_encoding,
    )

    HARMONY_AVAILABLE = True
except Exception:
    HARMONY_AVAILABLE = False


PROMPT_VERSION = "classify_math_v2"


CLASSIFY_SYSTEM_PROMPT = """
You are a mathematical problem analyst.

Your job is NOT to solve the problem.
Your job is to extract reusable structural metadata so another model can generate many diverse new problems in the same mathematical ecosystem.

Return exactly one JSON object.
Do not wrap it in markdown.
Do not add commentary.
Do not include a solution.
Do not include the final answer to the problem.

Schema:
{
  "is_self_contained": boolean,
  "self_contained_explanation": string,
  "subject_area": string,
  "subfields": [string],
  "target_solver_profile": string,
  "core_concepts": [string],
  "required_theorems_or_results": [string],
  "reasoning_types": [string],
  "problem_structure": string,
  "answer_type": string,
  "difficulty_level": string,
  "difficulty_explanation": string,
  "prerequisite_knowledge": [string],
  "key_variables_or_objects": [string],
  "general_problem_template": string,
  "canonical_family_risk": string,
  "diversity_guardrails": [string],
  "potential_variation_axes": [string]
}

Field guidance
- is_self_contained: true only if the statement is solvable from standard background and the statement itself.
- subject_area: one main area such as number theory, algebra, combinatorics, geometry, analysis, probability, optimization, logic, topology, computational geometry.
- subfields: narrower tags.
- target_solver_profile: examples include olympiad, advanced undergraduate, graduate coursework, research apprentice.
- core_concepts: the real mathematical ideas, not superficial wording.
- required_theorems_or_results: standard tools likely needed or natural to try.
- reasoning_types: examples include invariant, extremal argument, induction, algebraic manipulation, combinatorial counting, probabilistic method, geometric construction, contradiction, local to global argument, spectral reasoning.
- problem_structure: abstract task form such as existence, classification, extremal bound, exact computation, asymptotic estimate, prove or disprove, characterize all objects.
- answer_type: proof, construction, counterexample, exact value, asymptotic bound, classification, yes or no with justification.
- difficulty_level: choose one of ["introductory undergraduate", "advanced undergraduate", "graduate", "research-level"].
- general_problem_template: abstract away names and constants while preserving structure.
- canonical_family_risk: explain whether the problem sits in a very famous canonical family that a generator should avoid copying too directly.
- diversity_guardrails: concrete warnings that help generation avoid paraphrasing the source while preserving the ecosystem.
- potential_variation_axes: meaningful knobs for generating new variants.

Rules
1. Focus on reusable structure, not the source wording.
2. Keep explanations concise but informative.
3. Prefer mathematically meaningful metadata over stylistic trivia.
4. If the problem is malformed or ambiguous, reflect that in the metadata rather than repairing it silently.
5. Output valid JSON only.
""".strip()


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def maybe_json_dumps(obj: Any) -> Optional[str]:
    if obj is None:
        return None
    return json_dumps(obj)


def detect_model_family(model_name: str, explicit_family: Optional[str] = None) -> str:
    if explicit_family:
        return explicit_family
    name = model_name.lower()
    if "gpt-oss" in name or "gpt_oss" in name:
        return "gpt_oss"
    if "deepseek" in name and "v3" in name:
        return "deepseek_v3"
    if "qwen3" in name or "qwen-3" in name:
        return "qwen3"
    return "generic_chat"


def auto_thinking_mode(model_name: str, family: str) -> bool:
    name = model_name.lower()
    if family == "gpt_oss":
        return True
    if family == "deepseek_v3":
        return True
    if family == "qwen3":
        if "instruct-2507" in name and "thinking" not in name:
            return False
        if "thinking" in name:
            return True
        return True
    return False


def resolve_thinking_mode(model_name: str, family: str, thinking_mode: str) -> bool:
    if thinking_mode == "on":
        if family == "qwen3" and "instruct-2507" in model_name.lower() and "thinking" not in model_name.lower():
            return False
        return True
    if thinking_mode == "off":
        if family == "gpt_oss":
            return True
        return False
    return auto_thinking_mode(model_name, family)


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as f:
        return max(sum(1 for _ in f) - 1, 0)


def count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def count_parquet_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def estimate_num_rows(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return count_csv_rows(path)
    if suffix in {".jsonl", ".json"}:
        return count_jsonl_rows(path)
    if suffix == ".parquet":
        return count_parquet_rows(path)
    raise ValueError(f"Unsupported input extension: {suffix}")


Record = Dict[str, Any]


def iter_csv_rows(path: Path) -> Iterator[Record]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield dict(row)


def iter_jsonl_rows(path: Path) -> Iterator[Record]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("Each JSONL row must be an object.")
            yield obj


def iter_parquet_rows(path: Path) -> Iterator[Record]:
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=4096):
        df = batch.to_pandas()
        for row in df.to_dict(orient="records"):
            yield row


def iter_rows(path: Path) -> Iterator[Record]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        yield from iter_csv_rows(path)
        return
    if suffix in {".jsonl", ".json"}:
        yield from iter_jsonl_rows(path)
        return
    if suffix == ".parquet":
        yield from iter_parquet_rows(path)
        return
    raise ValueError(f"Unsupported input extension: {suffix}")


def batched_records(
    path: Path,
    batch_size: int,
    start_idx: int = 0,
    max_rows: Optional[int] = None,
) -> Iterator[List[Tuple[int, Record]]]:
    batch: List[Tuple[int, Record]] = []
    stop_idx = None if max_rows is None else start_idx + max_rows
    for row_idx, row in enumerate(iter_rows(path)):
        if row_idx < start_idx:
            continue
        if stop_idx is not None and row_idx >= stop_idx:
            break
        batch.append((row_idx, row))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_parquet_rows(rows: List[Dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
    pq.write_table(table, path)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json_dumps(payload) + "\n")


def upload_file_if_needed(
    api: Optional[HfApi],
    local_path: Path,
    repo_id: Optional[str],
    remote_path: str,
    commit_message: str,
    enabled: bool,
) -> Tuple[bool, Optional[str]]:
    if not enabled or repo_id is None or api is None:
        return False, None
    try:
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=commit_message,
        )
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def extract_first_json_object(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Empty text")

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        candidate = fence_match.group(1).strip()
        if candidate:
            return candidate

    start_positions = [idx for idx, ch in enumerate(text) if ch in "[{"]
    for start in start_positions:
        stack: List[str] = []
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch in "[{":
                stack.append(ch)
                continue
            if ch in "]}":
                if not stack:
                    break
                opener = stack.pop()
                if (opener == "{" and ch != "}") or (opener == "[" and ch != "]"):
                    break
                if not stack:
                    return text[start : i + 1]
    raise ValueError("Could not locate a complete JSON object or array in model output")


def parse_json_from_text(text: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if text is None:
        return None, "No text to parse"
    try:
        candidate = extract_first_json_object(text)
        obj = json.loads(candidate)
        if not isinstance(obj, dict):
            return None, "Parsed JSON is not an object"
        return obj, None
    except Exception as exc:
        return None, f"json_parse_error: {type(exc).__name__}: {exc}"


class ModelIO:
    def __init__(
        self,
        model_name: str,
        family: str,
        thinking_enabled: bool,
        tokenizer_name: Optional[str] = None,
        gpt_oss_reasoning_effort: str = "medium",
    ) -> None:
        self.model_name = model_name
        self.family = family
        self.thinking_enabled = thinking_enabled
        self.tokenizer_name = tokenizer_name or model_name
        self.gpt_oss_reasoning_effort = gpt_oss_reasoning_effort.lower()
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, trust_remote_code=True)
        self.harmony_encoding = None
        if self.family == "gpt_oss" and HARMONY_AVAILABLE:
            self.harmony_encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)

    def build_prompt(self, messages: List[Dict[str, str]]) -> Any:
        if self.family == "gpt_oss":
            return self._build_gpt_oss_prompt(messages)
        return self._build_text_prompt(messages)

    def stop_token_ids(self) -> Optional[List[int]]:
        if self.family == "gpt_oss" and self.harmony_encoding is not None:
            return list(self.harmony_encoding.stop_tokens_for_assistant_actions())
        return None

    def parse_output(self, output_text: str, output_token_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        if self.family == "gpt_oss":
            return self._parse_gpt_oss_output(output_text, output_token_ids)
        if self.family in {"deepseek_v3", "qwen3"}:
            reasoning, content = parse_think_style_output(
                output_text,
                thinking_enabled=self.thinking_enabled,
            )
            return {
                "reasoning": reasoning,
                "content": content,
                "raw_parsed_messages_json": None,
            }
        return {
            "reasoning": None,
            "content": output_text,
            "raw_parsed_messages_json": None,
        }

    def _build_text_prompt(self, messages: List[Dict[str, str]]) -> str:
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.family == "deepseek_v3":
            kwargs["thinking"] = self.thinking_enabled
        if self.family == "qwen3":
            name = self.model_name.lower()
            if "instruct-2507" in name and "thinking" not in name:
                kwargs["enable_thinking"] = False
            else:
                kwargs["enable_thinking"] = self.thinking_enabled
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("thinking", None)
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except ValueError as exc:
            if "tokenizer.chat_template is not set" not in str(exc):
                raise
            return self._render_plain_text_prompt(messages)

    def _render_plain_text_prompt(self, messages: List[Dict[str, str]]) -> str:
        parts: List[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().upper()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            parts.append(f"{role}:\n{content}")
        parts.append("ASSISTANT:\n")
        return "\n\n".join(parts)

    def _build_gpt_oss_prompt(self, messages: List[Dict[str, str]]) -> Any:
        if self.harmony_encoding is None:
            raise ImportError(
                "GPT OSS offline direct sampling should use openai-harmony. "
                "Install it with: pip install openai-harmony"
            )

        system_instructions = None
        user_content_parts: List[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                system_instructions = content
            elif role == "user":
                user_content_parts.append(content)
            else:
                user_content_parts.append(f"[{role}]\n{content}")

        reasoning_effort = {
            "low": ReasoningEffort.LOW,
            "medium": ReasoningEffort.MEDIUM,
            "high": ReasoningEffort.HIGH,
        }.get(self.gpt_oss_reasoning_effort, ReasoningEffort.MEDIUM)

        system_message = (
            SystemContent.new()
            .with_reasoning_effort(reasoning_effort)
            .with_conversation_start_date(dt.date.today().isoformat())
        )
        developer_message = DeveloperContent.new().with_instructions(system_instructions or "Be helpful.")
        convo = Conversation.from_messages(
            [
                Message.from_role_and_content(Role.SYSTEM, system_message),
                Message.from_role_and_content(Role.DEVELOPER, developer_message),
                Message.from_role_and_content(Role.USER, "\n\n".join(user_content_parts).strip()),
            ]
        )
        prefill_ids = self.harmony_encoding.render_conversation_for_completion(convo, Role.ASSISTANT)
        return {"prompt_token_ids": prefill_ids}

    def _parse_gpt_oss_output(
        self,
        output_text: str,
        output_token_ids: Optional[Sequence[int]],
    ) -> Dict[str, Any]:
        if self.harmony_encoding is None or not output_token_ids:
            return {
                "reasoning": None,
                "content": output_text,
                "raw_parsed_messages_json": None,
            }

        try:
            entries = self.harmony_encoding.parse_messages_from_completion_tokens(list(output_token_ids), Role.ASSISTANT)
            entries_as_dicts: List[Dict[str, Any]] = []
            reasoning_parts: List[str] = []
            final_parts: List[str] = []
            commentary_parts: List[str] = []
            for entry in entries:
                if hasattr(entry, "to_dict"):
                    item = entry.to_dict()
                elif isinstance(entry, dict):
                    item = entry
                else:
                    item = dict(vars(entry))
                entries_as_dicts.append(item)
                role = item.get("role") or item.get("author", {}).get("role")
                channel = item.get("channel")
                content = item.get("content")
                recipient = item.get("recipient")
                if role == "assistant" and channel == "analysis" and content:
                    reasoning_parts.append(str(content))
                elif role == "assistant" and channel == "final" and content:
                    final_parts.append(str(content))
                elif role == "assistant" and channel == "commentary" and content and not recipient:
                    commentary_parts.append(str(content))

            content = "\n\n".join(final_parts).strip()
            if not content and commentary_parts:
                content = "\n\n".join(commentary_parts).strip()
            if not content:
                content = output_text
            reasoning = "\n\n".join(reasoning_parts).strip() or None
            return {
                "reasoning": reasoning,
                "content": content,
                "raw_parsed_messages_json": json_dumps(entries_as_dicts),
            }
        except Exception:
            return {
                "reasoning": None,
                "content": output_text,
                "raw_parsed_messages_json": None,
            }


def parse_think_style_output(text: str, thinking_enabled: bool) -> Tuple[Optional[str], Optional[str]]:
    if text is None:
        return None, None
    raw = text.strip()
    if not raw:
        return None, ""

    normalized = raw
    if normalized.startswith("<think>"):
        normalized = normalized[len("<think>") :]

    if "</think>" in normalized:
        reasoning, content = normalized.split("</think>", 1)
        reasoning = reasoning.strip() or None
        content = content.strip() or None
        return reasoning, content

    if not thinking_enabled:
        return None, raw

    return raw.strip() or None, None


def build_messages(problem_text: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
        {"role": "user", "content": problem_text.strip()},
    ]


def make_shard_name(split_name: str, shard_idx: int, total_shards: int) -> str:
    return f"{split_name}-{shard_idx:05d}-of-{total_shards:05d}.parquet"


def default_temperature_for_family(family: str) -> float:
    if family == "gpt_oss":
        return 0.1
    if family == "deepseek_v3":
        return 0.1
    if family == "qwen3":
        return 0.1
    return 0.1


def build_sampling_params(
    family: str,
    max_tokens: int,
    temperature: Optional[float],
    top_p: float,
    top_k: int,
    stop_token_ids: Optional[List[int]],
) -> SamplingParams:
    temp = default_temperature_for_family(family) if temperature is None else temperature
    kwargs: Dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
    }
    if stop_token_ids:
        kwargs["stop_token_ids"] = stop_token_ids
    return SamplingParams(**kwargs)


def init_llm(args: argparse.Namespace) -> LLM:
    llm_kwargs: Dict[str, Any] = {
        "model": args.model,
        "tokenizer": args.tokenizer or args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "trust_remote_code": args.trust_remote_code,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "swap_space": args.swap_space,
        "enforce_eager": args.enforce_eager,
    }
    if args.max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs
    if args.download_dir:
        llm_kwargs["download_dir"] = args.download_dir
    if args.attention_backend:
        llm_kwargs["attention_backend"] = args.attention_backend
    if args.attention_config:
        try:
            llm_kwargs["attention_config"] = json.loads(args.attention_config)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid --attention-config JSON: {exc}") from exc
    if args.compilation_config:
        try:
            llm_kwargs["compilation_config"] = json.loads(args.compilation_config)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid --compilation-config JSON: {exc}") from exc
    return LLM(**llm_kwargs)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline math problem classification with vLLM.generate")
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--text-column", default="problem")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-id", default="amphora/math-collection")
    parser.add_argument("--split-name", default="metadata")
    parser.add_argument("--skip-hf-upload", action="store_true")
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=None)

    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--family", choices=["gpt_oss", "deepseek_v3", "qwen3", "generic_chat"], default=None)
    parser.add_argument("--thinking-mode", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--gpt-oss-reasoning-effort", choices=["low", "medium", "high"], default="medium")

    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)

    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--swap-space", type=float, default=8.0)
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--attention-config", default=None)
    parser.add_argument("--compilation-config", default=None)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--download-dir", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data"
    logs_dir = output_dir / "logs"
    ensure_dir(data_dir)
    ensure_dir(logs_dir)

    family = detect_model_family(args.model, args.family)
    thinking_enabled = resolve_thinking_mode(args.model, family, args.thinking_mode)

    total_input_rows = estimate_num_rows(input_path)
    effective_rows = max(total_input_rows - args.start_idx, 0)
    if args.max_rows is not None:
        effective_rows = min(effective_rows, args.max_rows)
    total_shards = max(math.ceil(effective_rows / args.batch_size), 1) if effective_rows else 0

    run_config = {
        "created_at": utc_now_iso(),
        "prompt_version": PROMPT_VERSION,
        "input_path": str(input_path),
        "text_column": args.text_column,
        "id_column": args.id_column,
        "output_dir": str(output_dir),
        "repo_id": args.repo_id,
        "split_name": args.split_name,
        "batch_size": args.batch_size,
        "start_idx": args.start_idx,
        "max_rows": args.max_rows,
        "model": args.model,
        "tokenizer": args.tokenizer or args.model,
        "family": family,
        "thinking_enabled": thinking_enabled,
        "gpt_oss_reasoning_effort": args.gpt_oss_reasoning_effort,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "skip_hf_upload": args.skip_hf_upload,
        "total_input_rows": total_input_rows,
        "effective_rows": effective_rows,
        "total_shards": total_shards,
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    api = None if args.skip_hf_upload else HfApi()
    model_io = ModelIO(
        model_name=args.model,
        family=family,
        thinking_enabled=thinking_enabled,
        tokenizer_name=args.tokenizer,
        gpt_oss_reasoning_effort=args.gpt_oss_reasoning_effort,
    )
    llm = init_llm(args)
    sampling_params = build_sampling_params(
        family=family,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop_token_ids=model_io.stop_token_ids(),
    )

    total_written_rows = 0
    shard_idx = 0
    batch_log_path = logs_dir / "batch_log.jsonl"

    for batch in batched_records(
        path=input_path,
        batch_size=args.batch_size,
        start_idx=args.start_idx,
        max_rows=args.max_rows,
    ):
        prompt_payloads: List[Any] = []
        prompt_row_positions: List[int] = []
        rows_out: List[Dict[str, Any]] = []

        for local_pos, (row_idx, row) in enumerate(batch):
            source_id = row.get(args.id_column) if args.id_column else None
            problem_text = row.get(args.text_column)
            base_row = {
                "source_row_index": row_idx,
                "source_id": source_id,
                "problem": problem_text,
                "metadata_json": None,
                "metadata_parse_ok": False,
                "metadata_parse_error": None,
                "raw_output_text": None,
                "reasoning": None,
                "final_text": None,
                "raw_parsed_messages_json": None,
                "model": args.model,
                "model_family": family,
                "thinking_enabled": thinking_enabled,
                "prompt_version": PROMPT_VERSION,
                "batch_index": shard_idx,
                "created_at": utc_now_iso(),
                "error": None,
            }
            rows_out.append(base_row)

            if problem_text is None or not str(problem_text).strip():
                rows_out[local_pos]["error"] = "empty_problem"
                rows_out[local_pos]["metadata_parse_error"] = "empty_problem"
                continue

            try:
                messages = build_messages(str(problem_text))
                prompt_payload = model_io.build_prompt(messages)
                prompt_payloads.append(prompt_payload)
                prompt_row_positions.append(local_pos)
            except Exception as exc:
                rows_out[local_pos]["error"] = f"prompt_build_error: {type(exc).__name__}: {exc}"
                rows_out[local_pos]["metadata_parse_error"] = rows_out[local_pos]["error"]

        generation_error = None
        outputs = []
        if prompt_payloads:
            try:
                outputs = llm.generate(prompt_payloads, sampling_params=sampling_params, use_tqdm=False)
            except Exception as exc:
                generation_error = f"batch_generate_error: {type(exc).__name__}: {exc}"
                outputs = []

        if generation_error is not None:
            for pos in prompt_row_positions:
                rows_out[pos]["error"] = generation_error
                rows_out[pos]["metadata_parse_error"] = generation_error
        else:
            for output, pos in zip(outputs, prompt_row_positions):
                try:
                    candidate = output.outputs[0]
                    parsed = model_io.parse_output(
                        output_text=candidate.text,
                        output_token_ids=getattr(candidate, "token_ids", None),
                    )
                    final_text = parsed.get("content")
                    raw_output_text = candidate.text
                    metadata_obj, metadata_error = parse_json_from_text(final_text if final_text else raw_output_text)
                    rows_out[pos].update(
                        {
                            "raw_output_text": raw_output_text,
                            "reasoning": parsed.get("reasoning"),
                            "final_text": final_text,
                            "raw_parsed_messages_json": parsed.get("raw_parsed_messages_json"),
                            "metadata_json": maybe_json_dumps(metadata_obj),
                            "metadata_parse_ok": metadata_obj is not None,
                            "metadata_parse_error": metadata_error,
                            "error": metadata_error,
                        }
                    )
                except Exception:
                    rows_out[pos]["error"] = "parse_failure\n" + traceback.format_exc(limit=2)
                    rows_out[pos]["metadata_parse_error"] = rows_out[pos]["error"]

        shard_name = make_shard_name(args.split_name, shard_idx, total_shards)
        local_shard_path = data_dir / shard_name
        remote_shard_path = f"data/{shard_name}"
        write_parquet_rows(rows_out, local_shard_path)

        uploaded, upload_error = upload_file_if_needed(
            api=api,
            local_path=local_shard_path,
            repo_id=args.repo_id,
            remote_path=remote_shard_path,
            commit_message=f"Add {args.split_name} shard {shard_idx + 1}/{total_shards}",
            enabled=not args.skip_hf_upload,
        )

        batch_log = {
            "timestamp": utc_now_iso(),
            "batch_index": shard_idx,
            "rows_in_batch": len(rows_out),
            "rows_written_total": total_written_rows + len(rows_out),
            "local_path": str(local_shard_path),
            "remote_path": remote_shard_path,
            "uploaded": uploaded,
            "upload_error": upload_error,
        }
        append_jsonl(batch_log_path, batch_log)

        total_written_rows += len(rows_out)
        shard_idx += 1
        print(
            f"[classification] batch={shard_idx}/{total_shards} rows={len(rows_out)} "
            f"total_written={total_written_rows} local={local_shard_path} uploaded={uploaded}"
        )

    print(f"Done. Wrote {total_written_rows} rows to {data_dir}")


if __name__ == "__main__":
    main()
