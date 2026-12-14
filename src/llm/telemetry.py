"""Per-stage telemetry formatting and accumulation helpers."""

from __future__ import annotations

from src.models import RunTelemetry, StageTelemetry

KNOWN_TELEMETRY_STAGES: tuple[str, ...] = (
    "bootstrap",
    "architect",
    "editorial",
    "writer",
    "critic",
    "reviser",
    "summary",
    "continuity",
    "consolidation",
    "global_reviewer",
    "publishing",
    "overall_reviewer",
)


def format_telemetry_summary(telemetry: RunTelemetry) -> str:
    """Formats a concise multi-line telemetry summary for logs and docs."""
    lines = [
        "=== Run Telemetry Summary ===",
        (
            f"Total calls: {telemetry.total_calls} | "
            f"Tokens: {telemetry.total_tokens:,} "
            f"(in={telemetry.total_input_tokens:,}, "
            f"out={telemetry.total_output_tokens:,}, "
            f"reasoning={telemetry.total_reasoning_tokens:,}) | "
            f"Cost: ${telemetry.total_cost:.4f} | "
            f"LLM time: {telemetry.total_duration_seconds:.1f}s"
        ),
        (
            f"Critic outcomes: "
            f"{telemetry.critic_counters.get('approvals', 0)} approved "
            f"({telemetry.critic_counters.get('auto_approvals', 0)} "
            f"minor-only auto-approved), "
            f"{telemetry.critic_counters.get('revisions', 0)} revision(s)"
        ),
    ]
    for stage_name in sorted(telemetry.stages):
        bucket = telemetry.stages[stage_name]
        lines.append(
            f"  - {stage_name}: calls={bucket.calls}, "
            f"tokens={bucket.total_tokens:,} "
            f"(in={bucket.input_tokens:,}, out={bucket.output_tokens:,}, "
            f"reason={bucket.reasoning_tokens:,}), "
            f"cost=${bucket.cost:.4f}, "
            f"time={bucket.duration_seconds:.1f}s"
        )
    return "\n".join(lines)


__all__ = [
    "KNOWN_TELEMETRY_STAGES",
    "RunTelemetry",
    "StageTelemetry",
    "format_telemetry_summary",
]
