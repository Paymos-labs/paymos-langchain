# Changelog

## [Unreleased]

## [1.0.0] - 2026-12-05

- Initial release of `paymos-langchain` built on top of `paymos-sdk`.
- Add `PaymosAgentTools` with key-scoped separation between Payment (`pk_*`) and Payout (`rk_*`) clients and automatic single-client prefix classification.
- Add least-privilege `PaymosToolPermissions` gating withdrawals, refunds, cancellations, and channel moderation behind explicit opt-in flags.
- Add per-scope sandbox simulation auto-detection (`pk_test_*` enables payment simulators only; `rk_test_*` enables withdrawal simulation only).
- Add strict runtime argument validation for all 25 Paymos Merchant API operations and secret redaction (`sanitize_error_message`) for API secrets, `sk_*`, `rk_*`, `whsec_*`, `HMAC-SHA256`, and `Bearer` tokens.
- Add OpenAI Chat Completions (`to_openai_tools`) and Responses API (`to_openai_responses_tools`) schema exporters.
- Add `PaymosToolkit` compatible with `langchain-core` (`BaseToolkit` and `StructuredTool`) as well as custom `tool_builder` adapters.
