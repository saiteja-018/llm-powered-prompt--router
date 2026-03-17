"""Run all sample test messages through the router and save a report."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from router import PromptRouterService


def main() -> None:
    root = Path(__file__).resolve().parent
    input_path = root / "sample_test_messages.txt"
    output_path = root / "sample_batch_report.md"

    service = PromptRouterService()

    messages = [line.strip() for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows = []
    for idx, msg in enumerate(messages, start=1):
        result = service.handle_message(msg)
        preview = result.final_response.replace("\n", " ").strip()
        if len(preview) > 180:
            preview = preview[:180] + "..."
        rows.append((idx, msg, result.intent, f"{result.confidence:.2f}", preview))

    lines = []
    lines.append("# Sample Batch Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Total messages: {len(rows)}")
    lines.append("")
    lines.append("| # | Message | Intent | Confidence | Final Response Preview |")
    lines.append("|---|---|---|---:|---|")

    for idx, msg, intent, conf, preview in rows:
        safe_msg = msg.replace("|", "\\|")
        safe_preview = preview.replace("|", "\\|")
        lines.append(f"| {idx} | {safe_msg} | {intent} | {conf} | {safe_preview} |")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report: {output_path}")


if __name__ == "__main__":
    main()
