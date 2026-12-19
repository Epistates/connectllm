"""Regenerate the support evidence table or validate it against actual Cargo output."""
import argparse
import datetime
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/support.md"
# Operation declarations are reviewed, evidence links resolve to actual tests.
ROWS = [
    ("OpenAI Chat", "Tools and parallel deltas", "Usage reads", "Yes", "Chat lines",
     "chat_stream_parallel_tool_calls_sharing_index_zero_are_told_apart_by_id", "live_openai_chat_stream"),
    ("OpenAI Responses", "Reasoning ID, compaction, logprobs", "Prompt key", "Via Chat", "Responses lines",
     "responses_stream_carries_reasoning_id_compaction_and_logprobs", "live_openai_responses_chat"),
    ("Anthropic", "Signed, empty and redacted thinking", "TTL breakpoints", "—", "Messages",
     "a_streamed_response_replays_with_empty_thinking_and_its_order_intact", "live_anthropic_messages_chat"),
    ("Gemini Generate", "Thought signatures, tools", "Usage reads", "Yes", "Inline",
     "gemini_signatures_survive_the_engine_round_trip", "live_gemini_generate_chat"),
    ("Gemini Interactions", "Thought parts, stored steps", "Provider-managed", "—", "—",
     "interactions_unary_response_decodes_and_replays", None),
    ("Vertex", "Gemini dialect", "Usage reads", "Yes", "GCS",
     "vertex_predict_embeddings_and_bedrock_cache_and_reasoning_conformance", "live_vertex_generate_chat"),
    ("Bedrock Converse", "Reasoning, binary stream tools", "Cache points", "Selected models", "S3",
     "bedrock_binary_eventstream_crc32_decode_reasoning_tools_usage_and_merging", "live_bedrock_converse_chat"),
    ("Azure OpenAI", "Deployment-dependent", "Deployment-dependent", "Chat adapter", "Check deployment",
     "rerank_adapter_azure_openai_and_provider_presets_work", "live_azure_openai_chat"),
    ("Bedrock InvokeModel", "Claude Messages, binary stream", "Claude breakpoints", "Via Converse", "Via Converse",
     "a_streaming_call_posts_to_invoke_with_response_stream", None),
    ("Ollama", "Tool selection warnings", "Runtime-specific", "Yes", "Local spool",
     "ollama_chat_warns_about_tool_choice_and_logprobs", "live_ollama_local_chat"),
    ("LM Studio", "Native reasoning and tools", "Runtime-specific", "Via compatibility API", "Local spool",
     "lmstudio_native_chat_request_response_and_stream_decoder", "live_lmstudio_native_api"),
    ("llama.cpp", "Chat adapter, slots and router", "Runtime-specific", "Model-dependent", "Local spool",
     "local_runtimes_rerank_raw_transport_and_llamacpp_slots_and_router_fallback", None),
    ("vLLM", "Chat adapter, lifecycle", "Runtime-specific", "Model-dependent", "Local spool",
     "llamacpp_and_vllm_lifecycle_parsers", None),
]
CONTRACTS = {
    "Provider manifest": "sdk_plugin_and_manifest_enforce_declared_models_before_dispatch",
    "Automatic prompt hints": "auto_keys_respect_existing_preferences_and_privacy",
    "Billed cache writes": "explicit_writes_need_repeat_permission_and_savings",
    "Concurrent reuse": "concurrent_misses_share_only_a_successful_settled_response",
    "Native restart and invalidation": "native_cache_restarts_and_revision_changes_invalidate",
    "Embedding cache": "embedding_cache_respects_retention_and_dimensions",
    "Application equivalence": "semantic_reuse_requires_explicit_consent_and_separates_exact_entries",
    "Background budget": "queued_work_keeps_budget_until_completion_across_restart",
    "Fallback charge": "unlisted_iteration_uses_the_operator_rate_on_response_and_receipt",
    "Fallback quote": "a_budget_requires_a_quote_for_every_refusal_fallback",
    "Local headroom": "local_first_leaves_room_for_the_requested_generation",
    "Response cache": "opted_in_cache_is_per_key_and_hits_are_free",
    "Stream error usage": "translated_stream_bills_error_usage_before_delivery",
    "Stream clock": "stream_timing_includes_header_delay",
    "Cooldown": "midstream_rate_limit_cools_following_dispatch",
    "VCR": "vcr_records_and_replays_unary_and_paced_stream_without_upstream",
    "Strict translation": "a_strict_call_is_refused_instead_of_changing_the_setting",
    "Cache TTL": "anthropic_usage_splits_cache_ttls_and_reads_thinking_tokens",
    "OpenAI MCP approvals": "hosted_tool_and_mcp_items_become_opaque_blocks_and_approvals_finish_as_tool_calls",
    "Anthropic MCP": "mcp_servers_reach_anthropic_with_one_toolset_each",
    "Batch": "anthropic_and_openai_batch_builders_and_zdr_preflight",
    "Gemini batch": "gemini_batch_submit_status_cancel_and_stream_inlined_responses",
    "Stream cancellation": "gateway_anthropic_sse_tracks_thinking_tool_and_text_blocks_and_cancels_on_drop",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--age", action="store_true")
    parser.add_argument("--live", choices=[row[-1] for row in ROWS if row[-1]],
                        help="Run one opt-in provider smoke test. Hosted calls can incur costs.")
    args = parser.parse_args()
    if args.age:
        source = (ROOT/"crates/connectllm-engine/src/catalog.rs").read_text()
        reviewed = datetime.date.fromisoformat(re.search(r'CATALOG_REVIEWED: &str = "([^"]+)"', source)[1])
        days = (datetime.datetime.now(datetime.timezone.utc).date() - reviewed).days
        if not 0 <= days <= 120:
            raise SystemExit(f"Catalog review age {days} days, check source prices and review date")
    passed = set()
    if args.log:
        log = re.sub(r"\x1b\[[0-9;]*m", "", args.log.read_text())
        passed = {name.split("::")[-1] for name in re.findall(r"^test (\S+) \.\.\. ok$", log, re.M)}
    index = {}
    for path in (ROOT/"crates").rglob("*.rs"):
        for line, text in enumerate(path.read_text().splitlines(), 1):
            if match := re.match(r"\s*(?:async )?fn (\w+)\(", text):
                index[match[1]] = f"../{path.relative_to(ROOT)}#L{line}"

    def link(name, label, live=False):
        if args.log and not live and name not in passed:
            raise SystemExit(f"Missing passing offline test for {name}")
        return f"[{label}]({index[name]})"

    lines = [
        "<!-- conformance -->",
        "## Protocol coverage and evidence",
        "",
        "All rows support chat and streaming. Each offline link names a representative test.",
        "Live links lead to opt-in smoke tests. A live result depends on the deployment and test date.",
        "A dash means the adapter has no such operation. See the detailed limits below.",
        "",
        "| Adapter | Fidelity example | Caching | Embeddings | Batch | Offline | Live |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for *cells, test, live in ROWS:
        lines.append("| " + " | ".join(cells + [link(test, "Test"), link(live, "Smoke", True) if live else "—"]) + " |")
    lines.extend(["", " · ".join(link(test, label) for label, test in CONTRACTS.items()),
                  "", "Regenerate with `python3 scripts/conformance.py --write`. CI checks linked offline tests against the all-features run.",
                  "<!-- /conformance -->"])
    doc = DOC.read_text()
    table = "\n".join(lines)
    if doc.count("<!-- conformance -->") != 1 or doc.count("<!-- /conformance -->") != 1:
        raise SystemExit("Missing or duplicated conformance table markers")
    updated = re.sub(r"<!-- conformance -->.*?<!-- /conformance -->", lambda _: table, doc, flags=re.S)
    if args.write:
        DOC.write_text(updated)
    elif updated != DOC.read_text():
        raise SystemExit("Stale support matrix, run python3 scripts/conformance.py --write")
    if args.live:
        command = ["cargo", "test", "--locked", "-p", "connectllm-engine", "--all-features",
                   "--test", "live_smoke", "--", "--ignored", "--exact", args.live,
                   "--nocapture", "--color", "never"]
        completed = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        day = datetime.datetime.now(datetime.timezone.utc).date()
        if completed.returncode or "1 passed" not in completed.stdout:
            raise SystemExit(f"{day} UTC {args.live} failed. Run the selected test locally for diagnostics.")
        if "SKIP:" in completed.stdout:
            raise SystemExit(f"{day} UTC {args.live} skipped. Check provider configuration.")
        print(f"{day} UTC {args.live} passed")


if __name__ == "__main__":
    main()
