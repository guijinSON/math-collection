#!/usr/bin/env python3
"""
Offline batch question generation and judging for math problems using vLLM.generate.

What this does
- Reads metadata rows from CSV, JSONL, or Parquet.
- Builds many diverse generation prompts from the metadata only.
- Uses native chat formatting per model family while still calling LLM.generate.
- Saves one Parquet shard per processed output batch into output_dir/data/.
- Optionally uploads each shard to a Hugging Face dataset repo after every batch.
- Optionally runs an integrated LLM judge prompt that scores difficulty and quality axes.

Typical usage
python generate_questions_vllm.py \
  --input-path ./runs/classify_deepseek/data/metadata-00000-of-00120.parquet \
  --metadata-column metadata_json \
  --problem-column problem \
  --model deepseek-ai/DeepSeek-V3.1 \
  --output-dir ./runs/generate_deepseek \
  --repo-id amphora/math-collection \
  --split-name variants \
  --batch-size 10000 \
  --num-seeds 3 \
  --samples-per-seed 2 \
  --tensor-parallel-size 8

Notes
- This script intentionally uses LLM.generate, not LLM.chat.
- The judge prompt is built into this file so you still only need two files total.
- The default remote split is variants to avoid clobbering an existing train split.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import random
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


GEN_PROMPT_VERSION = "math_variant_gen_v3"
JUDGE_PROMPT_VERSION = "math_variant_judge_v1"


GENERATOR_SYSTEM_PROMPT = """
You are a mathematical problem generator.

You are not rewriting the source problem.
You are creating a diverse sibling problem from metadata only.
The goal is to build a large pool of high quality variants that live in the same mathematical ecosystem while avoiding paraphrase and avoiding the most canonical formulation.

Rules
1. Generate exactly one new self contained problem.
2. Preserve the deep subject matter, conceptual flavor, and approximate solver level.
3. Change at least three major surface decisions whenever natural.
4. Avoid copying the likely original setup.
5. Avoid obvious textbook clichés if the metadata points to a famous canonical family.
6. Do not provide a solution.
7. Do not mention the metadata.
8. Return only the problem statement.
""".strip()


QUESTION_STYLE_LIBRARY: Dict[str, Dict[str, Any]] = {
    "proof": {
        "style_instruction": "Write the task as a clean theorem style claim to prove.",
        "answer_mode": "formal proof",
        "task_shape": "single claim to prove",
        "preferred_question_cues": ["Prove", "Show that"],
    },
    "prove_or_disprove": {
        "style_instruction": "Write the task as a sharp statement that must be validated or refuted.",
        "answer_mode": "proof or counterexample",
        "task_shape": "single claim to validate or refute",
        "preferred_question_cues": ["Prove or disprove", "Decide whether"],
    },
    "computation": {
        "style_instruction": "Write the task so the solver must determine an exact quantity, formula, or expression.",
        "answer_mode": "exact value or formula",
        "task_shape": "determine a concrete mathematical answer",
        "preferred_question_cues": ["Compute", "Determine", "Find"],
    },
    "asymptotic_bound": {
        "style_instruction": "Write the task as an asymptotic or bounding problem.",
        "answer_mode": "asymptotic estimate or bound with justification",
        "task_shape": "derive a meaningful bound",
        "preferred_question_cues": ["Determine", "Show that", "Obtain"],
    },
    "min_max": {
        "style_instruction": "Write the task as an extremal question over a natural family of objects.",
        "answer_mode": "extremal value or tight bound",
        "task_shape": "maximize or minimize a quantity",
        "preferred_question_cues": ["Determine", "Find", "What is the minimum", "What is the maximum"],
    },
    "existence": {
        "style_instruction": "Write the task as an existence or nonexistence problem.",
        "answer_mode": "existence proof or impossibility argument",
        "task_shape": "decide whether such an object exists",
        "preferred_question_cues": ["Does there exist", "Show that there exists", "Show that no such object exists"],
    },
    "characterization": {
        "style_instruction": "Write the task as a classification or characterization problem.",
        "answer_mode": "necessary and sufficient conditions or complete description",
        "task_shape": "characterize all objects or all cases",
        "preferred_question_cues": ["Characterize", "Classify", "Determine when"],
    },
    "construction": {
        "style_instruction": "Write the task as an explicit construction problem with a mathematically meaningful target.",
        "answer_mode": "construction with proof",
        "task_shape": "construct an object satisfying precise constraints",
        "preferred_question_cues": ["Construct", "Give an example of", "Exhibit"],
    },
}


TRANSFORMATION_LIBRARY = [
    "replace the most obvious object class by a nearby but less canonical one",
    "change the task form, for example from exact computation to characterization or from existence to extremal bound",
    "change the parameter regime, scaling, or dimensional setting while keeping the same ecosystem",
    "switch between deterministic and probabilistic framing if that is natural",
    "re-express the same conceptual tension through a different invariant or quantity",
    "move away from the standard textbook normalization or notation",
    "alter the constraint pattern so the same core idea appears in a fresh way",
    "replace a very famous canonical family by a structurally related but less overused family",
    "change the ambient space, metric, alphabet, or combinatorial ground set when natural",
    "invert the direction of the central implication or optimize the dual quantity when natural",
    "force the same core reasoning to appear through a different representation setup",
]


JUDGE_SYSTEM_PROMPT = """
You are an expert mathematical problem judge.
You are evaluating the problem statement only.
Do not solve the problem.
Do not provide a solution outline.
Return exactly one JSON object and nothing else.

Scoring rules
- All scores are integers from 1 to 10.
- For the difficulty axes, 10 means harder on that axis.
- For the perfectness axes, 10 means better on that axis.
- Calibrate overall_difficulty on the user's custom scale where a typical IMO level problem is around 3, not 8 or 9.

Difficulty axes and direction
- A1_prerequisite_specificity: 10 if solving requires niche facts, folklore, or narrow specialized tricks.
- A2_domain_recognition: 10 if it is not obvious what area or viewpoint the problem belongs to.
- A3_object_unfamiliarity: 10 if the objects, definitions, or constraints are unusual for the target solver.
- A4_representation_setup: 10 if meaningful progress needs a non-obvious substitution, invariant, encoding, normalization, or model.
- A5_first_foothold_visibility: 10 if there is no obvious productive first move or toy case.
- D2_dead_end_surface: 10 if many plausible but wrong approaches naturally arise.
- D3_key_leap_size: 10 if the winning idea is far from the most natural first attempts.
- D5_method_novelty: 10 if the correct method feels far outside standard repertoire.
- C1_technical_length: 10 if many nontrivial steps remain after the main idea is known.
- C2_computation_burden: 10 if there is heavy algebra, estimation, symbolic cleanup, or exact manipulation.

Perfectness axes and direction
- P1_well_posedness_unambiguity: 10 if the statement has a single clean interpretation with no hidden assumptions.
- P2_solver_fit_self_containedness: 10 if the statement is well matched to the intended solver and defines anything nonstandard.
- P3_purity_of_difficulty: 10 if the challenge is mathematical rather than caused by wording clutter or accidental pathology.
- P4_fair_concealment: 10 if the key idea is hidden fairly rather than arbitrarily obscured or leaked.
- P5_naturalness_of_core: 10 if the intended solution feels motivated and coherent rather than gimmicky.
- P6_payoff_finish_quality: 10 if the ending feels clean and satisfying.

Output schema
{
  "difficulty_axes": {
    "A1_prerequisite_specificity": int,
    "A2_domain_recognition": int,
    "A3_object_unfamiliarity": int,
    "A4_representation_setup": int,
    "A5_first_foothold_visibility": int,
    "D2_dead_end_surface": int,
    "D3_key_leap_size": int,
    "D5_method_novelty": int,
    "C1_technical_length": int,
    "C2_computation_burden": int
  },
  "perfectness_axes": {
    "P1_well_posedness_unambiguity": int,
    "P2_solver_fit_self_containedness": int,
    "P3_purity_of_difficulty": int,
    "P4_fair_concealment": int,
    "P5_naturalness_of_core": int,
    "P6_payoff_finish_quality": int
  },
  "overall_difficulty": int,
  "overall_perfectness": int,
  "difficulty_summary": string,
  "quality_summary": string,
  "red_flags": [string]
}
""".strip()


JUDGE_DIFFICULTY_KEYS = [
    "A1_prerequisite_specificity",
    "A2_domain_recognition",
    "A3_object_unfamiliarity",
    "A4_representation_setup",
    "A5_first_foothold_visibility",
    "D2_dead_end_surface",
    "D3_key_leap_size",
    "D5_method_novelty",
    "C1_technical_length",
    "C2_computation_burden",
]

JUDGE_PERFECTNESS_KEYS = [
    "P1_well_posedness_unambiguity",
    "P2_solver_fit_self_containedness",
    "P3_purity_of_difficulty",
    "P4_fair_concealment",
    "P5_naturalness_of_core",
    "P6_payoff_finish_quality",
]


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
            reasoning, content = parse_think_style_output(output_text, thinking_enabled=self.thinking_enabled)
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


class RuntimeBundle:
    def __init__(
        self,
        model_name: str,
        tokenizer_name: Optional[str],
        family: str,
        thinking_enabled: bool,
        max_tokens: int,
        temperature: Optional[float],
        top_p: float,
        top_k: int,
        tensor_parallel_size: int,
        dtype: str,
        trust_remote_code: bool,
        gpu_memory_utilization: float,
        max_model_len: Optional[int],
        max_num_seqs: Optional[int],
        swap_space: float,
        enforce_eager: bool,
        download_dir: Optional[str],
        gpt_oss_reasoning_effort: str,
        llm: Optional[LLM] = None,
    ) -> None:
        self.model_name = model_name
        self.family = family
        self.thinking_enabled = thinking_enabled
        self.model_io = ModelIO(
            model_name=model_name,
            family=family,
            thinking_enabled=thinking_enabled,
            tokenizer_name=tokenizer_name,
            gpt_oss_reasoning_effort=gpt_oss_reasoning_effort,
        )
        llm_kwargs: Dict[str, Any] = {
            "model": model_name,
            "tokenizer": tokenizer_name or model_name,
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": dtype,
            "trust_remote_code": trust_remote_code,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "swap_space": swap_space,
            "enforce_eager": enforce_eager,
        }
        if max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = max_num_seqs
        if download_dir:
            llm_kwargs["download_dir"] = download_dir
        self.llm = llm if llm is not None else LLM(**llm_kwargs)
        self.sampling_params = self._build_sampling_params(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    def _build_sampling_params(
        self,
        max_tokens: int,
        temperature: Optional[float],
        top_p: float,
        top_k: int,
    ) -> SamplingParams:
        temp = default_temperature_for_family(self.family) if temperature is None else temperature
        kwargs: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
        }
        stop_token_ids = self.model_io.stop_token_ids()
        if stop_token_ids:
            kwargs["stop_token_ids"] = stop_token_ids
        return SamplingParams(**kwargs)

    def generate(self, prompt_payloads: List[Any]) -> List[Any]:
        return self.llm.generate(prompt_payloads, sampling_params=self.sampling_params, use_tqdm=False)


def default_temperature_for_family(family: str) -> float:
    if family == "qwen3":
        return 0.8
    if family == "deepseek_v3":
        return 0.8
    if family == "gpt_oss":
        return 0.8
    return 0.8


def choose_value(row: Dict[str, Any], explicit_column: Optional[str], candidates: List[str]) -> Any:
    if explicit_column is not None:
        return row.get(explicit_column)
    for key in candidates:
        if key in row:
            return row.get(key)
    return None


def choose_column_name(row: Dict[str, Any], explicit_column: Optional[str], candidates: List[str]) -> Optional[str]:
    if explicit_column is not None:
        return explicit_column
    for key in candidates:
        if key in row:
            return key
    return None


def sample_question_style(rng: random.Random) -> Dict[str, Any]:
    question_style = rng.choice(list(QUESTION_STYLE_LIBRARY.keys()))
    profile = QUESTION_STYLE_LIBRARY[question_style]
    return {
        "question_style": question_style,
        "style_instruction": profile["style_instruction"],
        "answer_mode": profile["answer_mode"],
        "task_shape": profile["task_shape"],
        "preferred_question_cues": profile["preferred_question_cues"],
    }


def sample_mechanical_options(rng: random.Random, style_info: Dict[str, Any]) -> Dict[str, Any]:
    target_sentence_count = rng.choice([4, 5, 6, 7, 8])
    target_length_words = rng.choice([90, 110, 130, 150, 180])
    target_length_words_hi = target_length_words + rng.choice([20, 30, 40])
    notation_density = rng.choice(["light", "moderate", "moderately high"])
    explicit_setup = rng.choice(["yes", "no"])
    explicit_question_cue = rng.choice(["yes", "no"])
    formality_level = rng.choice(["formal", "very formal", "seminar style formal"])
    constraint_sharpness = rng.choice(["moderate", "high"])
    asymptotic_framing = rng.choice(["yes", "no"])
    hiddenness_target = rng.choice(["moderate", "high"])

    style = style_info["question_style"]
    if style == "computation":
        target_type_policy = "prefer an exact expression, count, or concrete derived value"
    elif style == "min_max":
        target_type_policy = "prefer a minimum, maximum, or extremal characterization"
    elif style == "prove_or_disprove":
        target_type_policy = "prefer a sharp mathematically meaningful claim"
    elif style == "existence":
        target_type_policy = "prefer an existence or impossibility statement"
    elif style == "characterization":
        target_type_policy = "prefer necessary and sufficient conditions when natural"
    elif style == "construction":
        target_type_policy = "prefer an explicit construction target with a clean verification burden"
    else:
        target_type_policy = "prefer a natural mathematically precise target"

    return {
        "target_sentence_count": target_sentence_count,
        "target_length_words": target_length_words,
        "target_length_words_hi": target_length_words_hi,
        "notation_density": notation_density,
        "explicit_setup": explicit_setup,
        "explicit_question_cue": explicit_question_cue,
        "formality_level": formality_level,
        "constraint_sharpness": constraint_sharpness,
        "asymptotic_framing": asymptotic_framing,
        "hiddenness_target": hiddenness_target,
        "target_type_policy": target_type_policy,
    }


def sample_transformations(rng: random.Random) -> List[str]:
    k = rng.choice([2, 3, 3, 4])
    return rng.sample(TRANSFORMATION_LIBRARY, k=k)


def sample_metadata_seed(
    metadata: Dict[str, Any],
    rng: random.Random,
    list_drop_prob: float,
    scalar_drop_prob: float,
) -> Dict[str, Any]:
    priority_keys = [
        "subject_area",
        "subfields",
        "target_solver_profile",
        "core_concepts",
        "required_theorems_or_results",
        "reasoning_types",
        "problem_structure",
        "answer_type",
        "difficulty_level",
        "prerequisite_knowledge",
        "key_variables_or_objects",
        "general_problem_template",
        "canonical_family_risk",
        "diversity_guardrails",
        "potential_variation_axes",
    ]
    out: Dict[str, Any] = {}
    for key in priority_keys:
        if key not in metadata:
            continue
        value = metadata[key]
        if isinstance(value, list):
            if not value:
                continue
            kept = [item for item in value if rng.random() > list_drop_prob]
            if not kept:
                kept = [rng.choice(value)]
            out[key] = kept
        else:
            if rng.random() > scalar_drop_prob or key in {"subject_area", "problem_structure", "difficulty_level"}:
                out[key] = value
    return out


def build_generation_prompt(
    sampled_seed: Dict[str, Any],
    style_info: Dict[str, Any],
    mechanical_options: Dict[str, Any],
    transformations: List[str],
) -> str:
    preferred_cues = ", ".join(style_info["preferred_question_cues"])
    seed_json = json.dumps(sampled_seed, indent=2, ensure_ascii=False)

    return (
        "Generate exactly one new self contained mathematical problem from the metadata seed below.\n\n"
        "Main objective\n"
        "- Produce a diverse sibling problem, not a rewrite and not a guessed original.\n"
        "- Preserve the mathematical ecosystem, conceptual flavor, reasoning style, and approximate difficulty.\n"
        "- Change at least three major surface decisions if natural.\n\n"
        "Diversity moves to enforce\n"
        + "\n".join(f"- {move}" for move in transformations)
        + "\n\n"
        "Style target\n"
        f"- Selected question style: {style_info['question_style']}\n"
        f"- Style instruction: {style_info['style_instruction']}\n"
        f"- Required answer mode: {style_info['answer_mode']}\n"
        f"- Final task shape: {style_info['task_shape']}\n"
        f"- Preferred question cues: {preferred_cues}\n\n"
        "Mechanical preferences\n"
        f"- Expected length: {mechanical_options['target_length_words']} to {mechanical_options['target_length_words_hi']} words\n"
        f"- Number of sentences: about {mechanical_options['target_sentence_count']}\n"
        f"- Notation density: {mechanical_options['notation_density']}\n"
        f"- Explicit setup block: {mechanical_options['explicit_setup']}\n"
        f"- Explicit question cue: {mechanical_options['explicit_question_cue']}\n"
        f"- Formality level: {mechanical_options['formality_level']}\n"
        f"- Constraint sharpness: {mechanical_options['constraint_sharpness']}\n"
        f"- Asymptotic or structural framing encouraged: {mechanical_options['asymptotic_framing']}\n"
        f"- Hiddenness target: {mechanical_options['hiddenness_target']}\n"
        f"- Target type policy: {mechanical_options['target_type_policy']}\n\n"
        "Hard constraints\n"
        "- Do not mention or reference any source problem.\n"
        "- Do not ask for a solution.\n"
        "- End with one mathematically precise task.\n"
        "- Make the statement coherent, self contained, and natural.\n"
        "- If the seed suggests a famous canonical family, move away from the most obvious version while staying in the same ecosystem.\n\n"
        "Metadata seed\n"
        f"{seed_json}\n"
    )


def make_generation_bundle(
    metadata_obj: Dict[str, Any],
    random_seed: int,
    list_drop_prob: float,
    scalar_drop_prob: float,
) -> Dict[str, Any]:
    rng = random.Random(random_seed)
    sampled_seed = sample_metadata_seed(
        metadata=metadata_obj,
        rng=rng,
        list_drop_prob=list_drop_prob,
        scalar_drop_prob=scalar_drop_prob,
    )
    style_info = sample_question_style(rng)
    mechanical_options = sample_mechanical_options(rng, style_info)
    transformations = sample_transformations(rng)
    final_prompt = build_generation_prompt(
        sampled_seed=sampled_seed,
        style_info=style_info,
        mechanical_options=mechanical_options,
        transformations=transformations,
    )
    return {
        "sampled_seed": sampled_seed,
        "style_info": style_info,
        "mechanical_options": mechanical_options,
        "transformations": transformations,
        "final_prompt": final_prompt,
    }


def build_generation_messages(prompt_text: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text},
    ]


def build_judge_messages(problem_text: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": problem_text.strip()},
    ]


def make_shard_name(split_name: str, shard_idx: int, total_shards: int) -> str:
    return f"{split_name}-{shard_idx:05d}-of-{total_shards:05d}.parquet"


def coerce_generated_problem(
    parsed_content: Optional[str],
    raw_text: Optional[str],
    family: str,
    thinking_enabled: bool,
) -> Optional[str]:
    if parsed_content and parsed_content.strip():
        return parsed_content.strip()
    if raw_text is None:
        return None
    text = raw_text.strip()
    if not text:
        return None
    if family in {"deepseek_v3", "qwen3"} and thinking_enabled:
        if "</think>" not in text:
            return None
        _, content = parse_think_style_output(text, thinking_enabled=True)
        return content.strip() if content else None
    return text


def flatten_judge_json(judge_obj: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    if not judge_obj:
        for key in JUDGE_DIFFICULTY_KEYS + JUDGE_PERFECTNESS_KEYS:
            flat[key] = None
        flat["overall_difficulty"] = None
        flat["overall_perfectness"] = None
        flat["difficulty_summary"] = None
        flat["quality_summary"] = None
        flat["red_flags_json"] = None
        return flat

    difficulty_axes = judge_obj.get("difficulty_axes") or {}
    perfectness_axes = judge_obj.get("perfectness_axes") or {}
    for key in JUDGE_DIFFICULTY_KEYS:
        flat[key] = difficulty_axes.get(key)
    for key in JUDGE_PERFECTNESS_KEYS:
        flat[key] = perfectness_axes.get(key)
    flat["overall_difficulty"] = judge_obj.get("overall_difficulty")
    flat["overall_perfectness"] = judge_obj.get("overall_perfectness")
    flat["difficulty_summary"] = judge_obj.get("difficulty_summary")
    flat["quality_summary"] = judge_obj.get("quality_summary")
    flat["red_flags_json"] = maybe_json_dumps(judge_obj.get("red_flags"))
    return flat


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline math problem generation and judging with vLLM.generate")
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--metadata-column", default=None)
    parser.add_argument("--problem-column", default=None)
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-id", default="amphora/math-collection")
    parser.add_argument("--split-name", default="variants")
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
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)

    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--swap-space", type=float, default=8.0)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--download-dir", default=None)

    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--samples-per-seed", type=int, default=3)
    parser.add_argument("--list-drop-prob", type=float, default=0.35)
    parser.add_argument("--scalar-drop-prob", type=float, default=0.10)

    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-tokenizer", default=None)
    parser.add_argument("--judge-family", choices=["gpt_oss", "deepseek_v3", "qwen3", "generic_chat"], default=None)
    parser.add_argument("--judge-thinking-mode", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--judge-gpt-oss-reasoning-effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--judge-max-tokens", type=int, default=1024)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-top-p", type=float, default=1.0)
    parser.add_argument("--judge-top-k", type=int, default=-1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data"
    logs_dir = output_dir / "logs"
    ensure_dir(data_dir)
    ensure_dir(logs_dir)

    generation_family = detect_model_family(args.model, args.family)
    generation_thinking = resolve_thinking_mode(args.model, generation_family, args.thinking_mode)
    judge_model = args.judge_model or args.model
    judge_tokenizer = args.judge_tokenizer or args.tokenizer
    judge_family = detect_model_family(judge_model, args.judge_family)
    judge_thinking = resolve_thinking_mode(judge_model, judge_family, args.judge_thinking_mode)

    total_input_rows = estimate_num_rows(input_path)
    effective_rows = max(total_input_rows - args.start_idx, 0)
    if args.max_rows is not None:
        effective_rows = min(effective_rows, args.max_rows)
    variants_per_row = args.num_seeds * args.samples_per_seed
    total_output_rows = effective_rows * variants_per_row
    total_shards = max(math.ceil(total_output_rows / args.batch_size), 1) if total_output_rows else 0

    run_config = {
        "created_at": utc_now_iso(),
        "gen_prompt_version": GEN_PROMPT_VERSION,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "input_path": str(input_path),
        "metadata_column": args.metadata_column,
        "problem_column": args.problem_column,
        "id_column": args.id_column,
        "output_dir": str(output_dir),
        "repo_id": args.repo_id,
        "split_name": args.split_name,
        "batch_size": args.batch_size,
        "start_idx": args.start_idx,
        "max_rows": args.max_rows,
        "variants_per_row": variants_per_row,
        "base_seed": args.base_seed,
        "num_seeds": args.num_seeds,
        "samples_per_seed": args.samples_per_seed,
        "list_drop_prob": args.list_drop_prob,
        "scalar_drop_prob": args.scalar_drop_prob,
        "generation_model": args.model,
        "generation_tokenizer": args.tokenizer or args.model,
        "generation_family": generation_family,
        "generation_thinking": generation_thinking,
        "generation_max_tokens": args.max_tokens,
        "generation_temperature": args.temperature,
        "generation_top_p": args.top_p,
        "generation_top_k": args.top_k,
        "judge_enabled": not args.skip_judge,
        "judge_model": judge_model,
        "judge_tokenizer": judge_tokenizer or judge_model,
        "judge_family": judge_family,
        "judge_thinking": judge_thinking,
        "judge_max_tokens": args.judge_max_tokens,
        "judge_temperature": args.judge_temperature,
        "judge_top_p": args.judge_top_p,
        "judge_top_k": args.judge_top_k,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "skip_hf_upload": args.skip_hf_upload,
        "total_input_rows": total_input_rows,
        "effective_rows": effective_rows,
        "total_output_rows": total_output_rows,
        "total_shards": total_shards,
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    api = None if args.skip_hf_upload else HfApi()

    generation_runtime = RuntimeBundle(
        model_name=args.model,
        tokenizer_name=args.tokenizer,
        family=generation_family,
        thinking_enabled=generation_thinking,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        swap_space=args.swap_space,
        enforce_eager=args.enforce_eager,
        download_dir=args.download_dir,
        gpt_oss_reasoning_effort=args.gpt_oss_reasoning_effort,
    )

    judge_runtime: Optional[RuntimeBundle] = None
    if not args.skip_judge:
        share_generation_engine = (
            judge_model == args.model
            and (judge_tokenizer or judge_model) == (args.tokenizer or args.model)
        )
        judge_runtime = RuntimeBundle(
            model_name=judge_model,
            tokenizer_name=judge_tokenizer,
            family=judge_family,
            thinking_enabled=judge_thinking,
            max_tokens=args.judge_max_tokens,
            temperature=args.judge_temperature,
            top_p=args.judge_top_p,
            top_k=args.judge_top_k,
            tensor_parallel_size=args.tensor_parallel_size,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            swap_space=args.swap_space,
            enforce_eager=args.enforce_eager,
            download_dir=args.download_dir,
            gpt_oss_reasoning_effort=args.judge_gpt_oss_reasoning_effort,
            llm=generation_runtime.llm if share_generation_engine else None,
        )

    batch_log_path = logs_dir / "batch_log.jsonl"
    output_buffer: List[Dict[str, Any]] = []
    shard_idx = 0
    total_written_rows = 0
    stop_idx = None if args.max_rows is None else args.start_idx + args.max_rows

    def flush_output_buffer() -> None:
        nonlocal output_buffer, shard_idx, total_written_rows
        if not output_buffer:
            return
        shard_name = make_shard_name(args.split_name, shard_idx, total_shards)
        local_shard_path = data_dir / shard_name
        remote_shard_path = f"data/{shard_name}"
        write_parquet_rows(output_buffer, local_shard_path)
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
            "rows_in_batch": len(output_buffer),
            "rows_written_total": total_written_rows + len(output_buffer),
            "local_path": str(local_shard_path),
            "remote_path": remote_shard_path,
            "uploaded": uploaded,
            "upload_error": upload_error,
        }
        append_jsonl(batch_log_path, batch_log)
        total_written_rows += len(output_buffer)
        shard_idx += 1
        print(
            f"[generation] batch={shard_idx}/{total_shards} rows={len(output_buffer)} "
            f"total_written={total_written_rows} local={local_shard_path} uploaded={uploaded}"
        )
        output_buffer = []

    def process_output_batch(batch_specs: List[Dict[str, Any]]) -> None:
        nonlocal output_buffer
        rows_out: List[Dict[str, Any]] = []
        gen_prompt_payloads: List[Any] = []
        gen_positions: List[int] = []

        for spec in batch_specs:
            row = {
                "source_row_index": spec["source_row_index"],
                "source_id": spec["source_id"],
                "source_problem": spec["source_problem"],
                "source_metadata_json": spec["source_metadata_json"],
                "seed_group_index": spec["seed_group_index"],
                "sample_index": spec["sample_index"],
                "variant_index": spec["variant_index"],
                "prompt_seed": spec["prompt_seed"],
                "generation_prompt": spec.get("generation_prompt"),
                "sampled_seed_json": spec.get("sampled_seed_json"),
                "style_info_json": spec.get("style_info_json"),
                "mechanical_options_json": spec.get("mechanical_options_json"),
                "transformations_json": spec.get("transformations_json"),
                "generated_problem": None,
                "generation_raw_output_text": None,
                "generation_reasoning": None,
                "generation_raw_parsed_messages_json": None,
                "generation_error": spec.get("generation_error"),
                "judge_raw_output_text": None,
                "judge_reasoning": None,
                "judge_raw_parsed_messages_json": None,
                "judge_json": None,
                "judge_parse_ok": False,
                "judge_parse_error": None,
                "judge_error": None,
                "generation_model": args.model,
                "generation_model_family": generation_family,
                "generation_thinking_enabled": generation_thinking,
                "generation_prompt_version": GEN_PROMPT_VERSION,
                "judge_model": judge_model if not args.skip_judge else None,
                "judge_model_family": judge_family if not args.skip_judge else None,
                "judge_thinking_enabled": judge_thinking if not args.skip_judge else None,
                "judge_prompt_version": JUDGE_PROMPT_VERSION if not args.skip_judge else None,
                "created_at": utc_now_iso(),
            }
            row.update(flatten_judge_json(None))
            rows_out.append(row)

            if spec.get("generation_prompt_payload") is not None:
                gen_prompt_payloads.append(spec["generation_prompt_payload"])
                gen_positions.append(len(rows_out) - 1)

        gen_outputs = []
        generation_batch_error = None
        if gen_prompt_payloads:
            try:
                gen_outputs = generation_runtime.generate(gen_prompt_payloads)
            except Exception as exc:
                generation_batch_error = f"generation_batch_error: {type(exc).__name__}: {exc}"

        if generation_batch_error is not None:
            for pos in gen_positions:
                rows_out[pos]["generation_error"] = generation_batch_error
        else:
            for output, pos in zip(gen_outputs, gen_positions):
                try:
                    candidate = output.outputs[0]
                    parsed = generation_runtime.model_io.parse_output(
                        output_text=candidate.text,
                        output_token_ids=getattr(candidate, "token_ids", None),
                    )
                    generated_problem = coerce_generated_problem(
                        parsed_content=parsed.get("content"),
                        raw_text=candidate.text,
                        family=generation_family,
                        thinking_enabled=generation_thinking,
                    )
                    rows_out[pos].update(
                        {
                            "generated_problem": generated_problem,
                            "generation_raw_output_text": candidate.text,
                            "generation_reasoning": parsed.get("reasoning"),
                            "generation_raw_parsed_messages_json": parsed.get("raw_parsed_messages_json"),
                            "generation_error": None if generated_problem else "empty_or_unparsed_generation",
                        }
                    )
                except Exception:
                    rows_out[pos]["generation_error"] = "generation_parse_failure\n" + traceback.format_exc(limit=2)

        if not args.skip_judge and judge_runtime is not None:
            judge_prompt_payloads: List[Any] = []
            judge_positions: List[int] = []
            for pos, row in enumerate(rows_out):
                problem_text = row.get("generated_problem")
                if not problem_text:
                    row["judge_error"] = "skipped_no_generated_problem"
                    continue
                try:
                    judge_messages = build_judge_messages(problem_text)
                    judge_payload = judge_runtime.model_io.build_prompt(judge_messages)
                    judge_prompt_payloads.append(judge_payload)
                    judge_positions.append(pos)
                except Exception as exc:
                    row["judge_error"] = f"judge_prompt_build_error: {type(exc).__name__}: {exc}"

            judge_outputs = []
            judge_batch_error = None
            if judge_prompt_payloads:
                try:
                    judge_outputs = judge_runtime.generate(judge_prompt_payloads)
                except Exception as exc:
                    judge_batch_error = f"judge_batch_error: {type(exc).__name__}: {exc}"

            if judge_batch_error is not None:
                for pos in judge_positions:
                    rows_out[pos]["judge_error"] = judge_batch_error
            else:
                for output, pos in zip(judge_outputs, judge_positions):
                    try:
                        candidate = output.outputs[0]
                        parsed = judge_runtime.model_io.parse_output(
                            output_text=candidate.text,
                            output_token_ids=getattr(candidate, "token_ids", None),
                        )
                        judge_obj, judge_parse_error = parse_json_from_text(parsed.get("content") or candidate.text)
                        rows_out[pos].update(
                            {
                                "judge_raw_output_text": candidate.text,
                                "judge_reasoning": parsed.get("reasoning"),
                                "judge_raw_parsed_messages_json": parsed.get("raw_parsed_messages_json"),
                                "judge_json": maybe_json_dumps(judge_obj),
                                "judge_parse_ok": judge_obj is not None,
                                "judge_parse_error": judge_parse_error,
                                "judge_error": judge_parse_error,
                            }
                        )
                        rows_out[pos].update(flatten_judge_json(judge_obj))
                    except Exception:
                        rows_out[pos]["judge_error"] = "judge_parse_failure\n" + traceback.format_exc(limit=2)
                        rows_out[pos]["judge_parse_error"] = rows_out[pos]["judge_error"]

        output_buffer.extend(rows_out)
        if len(output_buffer) >= args.batch_size:
            flush_output_buffer()

    batch_specs: List[Dict[str, Any]] = []
    source_problem_candidates = ["problem", "source_problem", "question"]
    metadata_candidates = ["metadata_json", "generation", "metadata"]

    for source_row_index, source_row in enumerate(iter_rows(input_path)):
        if source_row_index < args.start_idx:
            continue
        if stop_idx is not None and source_row_index >= stop_idx:
            break

        source_id = choose_value(source_row, args.id_column, [args.id_column] if args.id_column else ["id", "source_id"])
        source_problem = choose_value(source_row, args.problem_column, source_problem_candidates)
        metadata_text = choose_value(source_row, args.metadata_column, metadata_candidates)

        metadata_obj = None
        metadata_error = None
        if metadata_text is None or not str(metadata_text).strip():
            metadata_error = "missing_metadata"
        else:
            metadata_obj, metadata_error = parse_json_from_text(str(metadata_text))

        variant_index = 0
        for seed_group_index in range(args.num_seeds):
            for sample_index in range(args.samples_per_seed):
                prompt_seed = args.base_seed + source_row_index * variants_per_row + variant_index
                spec: Dict[str, Any] = {
                    "source_row_index": source_row_index,
                    "source_id": source_id,
                    "source_problem": source_problem,
                    "source_metadata_json": str(metadata_text) if metadata_text is not None else None,
                    "seed_group_index": seed_group_index,
                    "sample_index": sample_index,
                    "variant_index": variant_index,
                    "prompt_seed": prompt_seed,
                    "generation_prompt": None,
                    "sampled_seed_json": None,
                    "style_info_json": None,
                    "mechanical_options_json": None,
                    "transformations_json": None,
                    "generation_prompt_payload": None,
                    "generation_error": metadata_error,
                }

                if metadata_obj is not None:
                    try:
                        bundle = make_generation_bundle(
                            metadata_obj=metadata_obj,
                            random_seed=prompt_seed,
                            list_drop_prob=args.list_drop_prob,
                            scalar_drop_prob=args.scalar_drop_prob,
                        )
                        generation_messages = build_generation_messages(bundle["final_prompt"])
                        prompt_payload = generation_runtime.model_io.build_prompt(generation_messages)
                        spec.update(
                            {
                                "generation_prompt": bundle["final_prompt"],
                                "sampled_seed_json": maybe_json_dumps(bundle["sampled_seed"]),
                                "style_info_json": maybe_json_dumps(bundle["style_info"]),
                                "mechanical_options_json": maybe_json_dumps(bundle["mechanical_options"]),
                                "transformations_json": maybe_json_dumps(bundle["transformations"]),
                                "generation_prompt_payload": prompt_payload,
                                "generation_error": None,
                            }
                        )
                    except Exception as exc:
                        spec["generation_error"] = f"generation_prompt_build_error: {type(exc).__name__}: {exc}"

                batch_specs.append(spec)
                variant_index += 1
                if len(batch_specs) >= args.batch_size:
                    process_output_batch(batch_specs)
                    batch_specs = []

    if batch_specs:
        process_output_batch(batch_specs)
    flush_output_buffer()

    print(f"Done. Wrote {total_written_rows} rows to {data_dir}")


if __name__ == "__main__":
    main()
