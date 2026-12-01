import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


DEFAULT_TASKS = {"lift", "stack", "nudge", "drop"}


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse strict or fenced JSON from an assistant turn."""
    raw = text.strip()
    if raw.startswith("```"):
        lines = [line for line in raw.splitlines() if not line.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(raw[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def is_valid_chunk_payload(payload: Dict[str, Any]) -> bool:
    """Validate action-chunk schema and step limits."""
    chunk = payload.get("chunk")
    if not isinstance(chunk, list) or len(chunk) == 0:
        return False

    total_steps = 0
    for entry in chunk:
        if not isinstance(entry, list) or len(entry) != 8:
            return False
        dx, dy, dz, drx, dry, drz, grip, repeat = entry
        nums = [dx, dy, dz, drx, dry, drz, grip]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in nums):
            return False
        if not all(-1.0 <= float(v) <= 1.0 for v in nums):
            return False
        if not isinstance(repeat, int) or isinstance(repeat, bool) or not (1 <= repeat <= 30):
            return False
        total_steps += repeat

    if total_steps > 30:
        return False

    reason = payload.get("reason")
    if reason is not None and not isinstance(reason, str):
        return False

    return True


def parse_success_ratio(val: Any) -> Optional[Tuple[int, int]]:
    """Parse strings like '3/3' or '2/2' into (passed, total)."""
    if not isinstance(val, str) or "/" not in val:
        return None
    left, right = val.strip().split("/", 1)
    try:
        return int(left), int(right)
    except ValueError:
        return None


def load_verified_groups(json_paths: List[Path]) -> Set[Tuple[Path, str, str]]:
    """
    Scan summary_*.json files and return (parent_dir, task_lower, condition_lower)
    for groups with 100% pass rate (passed > 0 and passed == total).
    """
    verified: Set[Tuple[Path, str, str]] = set()
    for path in json_paths:
        if not path.name.startswith("summary_"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue

        task = str(data.get("task", "")).strip().lower()
        condition = str(data.get("condition", "")).strip().lower()
        ratio = parse_success_ratio(data.get("success"))
        if task and condition and ratio is not None:
            passed, total = ratio
            if passed > 0 and passed == total:
                verified.add((path.parent.resolve(), task, condition))
    return verified


def extract_pairs_from_messages(
    messages: List[Dict[str, Any]],
    task: str,
    condition: str,
    seed: Any,
    source_file: str,
    require_valid_calib: bool = False,
) -> List[Dict[str, Any]]:
    """Pair each (state prompt + prior context) with the next valid assistant JSON reply."""
    records: List[Dict[str, Any]] = []
    history_so_far: List[Dict[str, str]] = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            continue

        if role == "assistant":
            parsed = extract_json_object(content)
            if parsed is not None and is_valid_chunk_payload(parsed):
                calib = parsed.get("calibration")
                calib_val = calib.get("cm_per_unit_step") if isinstance(calib, dict) else None
                if require_valid_calib and (
                    calib_val is None
                    or not isinstance(calib_val, (int, float))
                    or isinstance(calib_val, bool)
                    or calib_val <= 0
                ):
                    history_so_far.append({"role": role, "content": content})
                    continue

                last_user_obs = ""
                for prev in reversed(history_so_far):
                    if prev["role"] == "user":
                        last_user_obs = prev["content"]
                        break

                records.append(
                    {
                        "task": task,
                        "condition": condition,
                        "seed": seed,
                        "source_file": source_file,
                        "prompt": last_user_obs,
                        "messages": list(history_so_far),
                        "target": {
                            "calibration": calib if isinstance(calib, dict) else {"cm_per_unit_step": None},
                            "chunk": parsed["chunk"],
                            "reason": parsed.get("reason", ""),
                        },
                    }
                )

        history_so_far.append({"role": role, "content": content})

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified self-calibrated rollouts to SFT JSONL.")
    parser.add_argument("--input-dir", type=Path, default=Path("experiments"), help="Directory containing run JSON files.")
    parser.add_argument("--output", type=Path, default=Path("sft_robot_control.jsonl"), help="Output JSONL path.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["Lift", "Stack", "Nudge", "Drop"],
        help="Allowed task names (case-insensitive).",
    )
    parser.add_argument(
        "--include-all-conditions",
        action="store_true",
        help="Include plain/protocol/scale conditions in addition to selfcal.",
    )
    parser.add_argument(
        "--include-slick",
        action="store_true",
        help="Include slick disturbance episodes if their summary passed.",
    )
    parser.add_argument(
        "--require-positive-calib",
        action="store_true",
        help="Drop examples where calibration.cm_per_unit_step is null or <= 0.",
    )
    args = parser.parse_args()

    allowed_tasks = {t.lower() for t in args.tasks}
    json_paths = sorted(Path(p) for p in glob.glob(str(args.input_dir / "**" / "*.json"), recursive=True))
    verified_groups = load_verified_groups(json_paths)

    exported = 0
    files_used = 0
    task_counts: Dict[str, int] = {}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out_f:
        for path in json_paths:
            if path.name.startswith("summary_"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue

            task = str(data.get("task", "")).strip()
            condition = str(data.get("condition", "")).strip()
            task_lower = task.lower()
            cond_lower = condition.lower()

            if task_lower not in allowed_tasks:
                continue
            if not args.include_all_conditions and "selfcal" not in cond_lower:
                continue
            if not args.include_slick and ("slick" in path.stem.lower() or "slick" in cond_lower):
                continue

            # Must match a 100%-passing summary group in the same folder
            if (path.parent.resolve(), task_lower, cond_lower) not in verified_groups:
                continue

            messages = data.get("messages")
            if not isinstance(messages, list):
                continue

            pairs = extract_pairs_from_messages(
                messages=messages,
                task=task,
                condition=condition,
                seed=data.get("seed"),
                source_file=str(path),
                require_valid_calib=args.require_positive_calib,
            )
            if not pairs:
                continue

            files_used += 1
            for rec in pairs:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                exported += 1
                task_counts[task] = task_counts.get(task, 0) + 1

    print(f"Scanned {len(json_paths)} JSON files | Verified groups: {len(verified_groups)} | Used {files_used} episode files")
    print(f"Exported {exported} SFT examples to {args.output}")
    print("Per-task counts:", task_counts)


if __name__ == "__main__":
    main()
