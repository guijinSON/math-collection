
#!/usr/bin/env python3
"""
Offline batch question judging for math problems using vLLM.generate.

What this does
- Reads generated question rows from CSV, JSONL, or Parquet.
- Judges one problem statement per row with the custom difficulty and perfectness rubric.
- Uses native chat formatting per model family while still calling LLM.generate.
- Saves one Parquet shard per processed output batch into output_dir/data/.
- Optionally uploads each shard to a Hugging Face dataset repo after every batch.

Typical usage
python judge_questions_vllm.py \
  --input-path ./runs/generate_deepseek/data/variants-00000-of-00120.parquet \
  --problem-column generated_problem \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --output-dir ./runs/judge_qwen \
  --repo-id amphora/math-collection \
  --split-name variants_judged \
  --batch-size 10000 \
  --tensor-parallel-size 8

Notes
- This script intentionally uses LLM.generate, not LLM.chat.
- It preserves all input columns and appends judge columns.
- The default remote split is variants_judged to avoid overwriting raw generations.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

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


JUDGE_PROMPT_VERSION = "math_variant_judge_v1"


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

    fence_start = text.find("```")
    if fence_start != -1:
        fence_end = text.find("```", fence_start + 3)
        if fence_end != -1:
            fenced = text[fence_start + 3 : fence_end].strip()
            if fenced.lower().startswith("json"):
                fenced = fenced[4:].strip()
            if fenced:
                return fenced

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
        self.llm = LLM(**llm_kwargs)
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
        return 0.0
    if family == "deepseek_v3":
        return 0.0
    if family == "gpt_oss":
        return 0.0
    return 0.0


def choose_value(row: Dict[str, Any], explicit_column: Optional[str], candidates: List[str]) -> Any:
    if explicit_column is not None:
        return row.get(explicit_column)
    for key in candidates:
        if key in row:
            return row.get(key)
    return None


def build_judge_messages(problem_text: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": problem_text.strip()},
    ]


def make_shard_name(split_name: str, shard_idx: int, total_shards: int) -> str:
    return f"{split_name}-{shard_idx:05d}-of-{total_shards:05d}.parquet"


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
    parser = argparse.ArgumentParser(description="Offline math problem judging with vLLM.generate")
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--problem-column", default=None)
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-id", default="amphora/math-collection")
    parser.add_argument("--split-name", default="variants_judged")
    parser.add_argument("--skip-hf-upload", action="store_true")
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=None)

    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--family", choices=["gpt_oss", "deepseek_v3", "qwen3", "generic_chat"], default=None)
    parser.add_argument("--thinking-mode", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--gpt-oss-reasoning-effort", choices=["low", "medium", "high"], default="medium")

    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)

    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--swap-space", type=float, default=8.0)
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

    judge_family = detect_model_family(args.model, args.family)
    judge_thinking = resolve_thinking_mode(args.model, judge_family, args.thinking_mode)

    total_input_rows = estimate_num_rows(input_path)
    effective_rows = max(total_input_rows - args.start_idx, 0)
    if args.max_rows is not None:
        effective_rows = min(effective_rows, args.max_rows)
    total_output_rows = effective_rows
    total_shards = max(math.ceil(total_output_rows / args.batch_size), 1) if total_output_rows else 0

    run_config = {
        "judge_created_at": utc_now_iso(),
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "input_path": str(input_path),
        "problem_column": args.problem_column,
        "id_column": args.id_column,
        "output_dir": str(output_dir),
        "repo_id": args.repo_id,
        "split_name": args.split_name,
        "batch_size": args.batch_size,
        "start_idx": args.start_idx,
        "max_rows": args.max_rows,
        "judge_model": args.model,
        "judge_tokenizer": args.tokenizer or args.model,
        "judge_family": judge_family,
        "judge_thinking": judge_thinking,
        "judge_max_tokens": args.max_tokens,
        "judge_temperature": args.temperature,
        "judge_top_p": args.top_p,
        "judge_top_k": args.top_k,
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

    judge_runtime = RuntimeBundle(
        model_name=args.model,
        tokenizer_name=args.tokenizer,
        family=judge_family,
        thinking_enabled=judge_thinking,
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
            f"[judge] batch={shard_idx}/{total_shards} rows={len(output_buffer)} "
            f"total_written={total_written_rows} local={local_shard_path} uploaded={uploaded}"
        )
        output_buffer = []

    def process_output_batch(batch_specs: List[Dict[str, Any]]) -> None:
        nonlocal output_buffer
        rows_out: List[Dict[str, Any]] = []
        judge_prompt_payloads: List[Any] = []
        judge_positions: List[int] = []

        for spec in batch_specs:
            row = dict(spec["input_row"])
            row.update(
                {
                    "judge_source_column": spec.get("judge_source_column"),
                    "judge_problem_text": spec.get("judge_problem_text"),
                    "judge_raw_output_text": None,
                    "judge_reasoning": None,
                    "judge_raw_parsed_messages_json": None,
                    "judge_json": None,
                    "judge_parse_ok": False,
                    "judge_parse_error": None,
                    "judge_error": spec.get("judge_error"),
                    "judge_model": args.model,
                    "judge_model_family": judge_family,
                    "judge_thinking_enabled": judge_thinking,
                    "judge_prompt_version": JUDGE_PROMPT_VERSION,
                    "judge_created_at": utc_now_iso(),
                }
            )
            row.update(flatten_judge_json(None))
            rows_out.append(row)

            if spec.get("judge_prompt_payload") is not None:
                judge_prompt_payloads.append(spec["judge_prompt_payload"])
                judge_positions.append(len(rows_out) - 1)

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
                except Exception as exc:
                    rows_out[pos]["judge_error"] = f"judge_parse_failure: {type(exc).__name__}: {exc}"
                    rows_out[pos]["judge_parse_error"] = rows_out[pos]["judge_error"]

        output_buffer.extend(rows_out)
        if len(output_buffer) >= args.batch_size:
            flush_output_buffer()

    batch_specs: List[Dict[str, Any]] = []
    problem_candidates = ["generated_problem", "problem", "source_problem", "question", "prompt"]

    for row_index, input_row in enumerate(iter_rows(input_path)):
        if row_index < args.start_idx:
            continue
        if stop_idx is not None and row_index >= stop_idx:
            break

        raw_problem = choose_value(input_row, args.problem_column, problem_candidates)
        problem_text = None if raw_problem is None else str(raw_problem).strip()
        problem_column = args.problem_column
        if problem_column is None:
            for key in problem_candidates:
                if key in input_row:
                    problem_column = key
                    break

        spec: Dict[str, Any] = {
            "input_row": input_row,
            "judge_source_column": problem_column,
            "judge_problem_text": problem_text if problem_text else None,
            "judge_prompt_payload": None,
            "judge_error": None,
        }

        if not problem_text:
            spec["judge_error"] = "missing_problem_text"
        else:
            try:
                judge_messages = build_judge_messages(problem_text)
                spec["judge_prompt_payload"] = judge_runtime.model_io.build_prompt(judge_messages)
            except Exception as exc:
                spec["judge_error"] = f"judge_prompt_build_error: {type(exc).__name__}: {exc}"

        batch_specs.append(spec)
        if len(batch_specs) >= args.batch_size:
            process_output_batch(batch_specs)
            batch_specs = []

    if batch_specs:
        process_output_batch(batch_specs)
    flush_output_buffer()

    print(f"Done. Wrote {total_written_rows} rows to {data_dir}")


if __name__ == "__main__":
    main()
