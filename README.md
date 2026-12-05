# paymos-langchain

Official Python AI agent tools and LangChain toolkit for the [Paymos](https://paymos.io) Merchant API, built on top of [`paymos-sdk`](https://github.com/Paymos-labs/python-sdk).

Give LangChain, LangGraph, OpenAI Agents, CrewAI, or custom Python tool loops safe, key-scoped access to Paymos invoices, static per-customer payment channels, deposit feeds, server-calculated refunds, balances, and payouts.

## Why Paymos for AI Agents

- **Key-scope isolation (`pk_*` vs `rk_*`):** Paymos separates Payment API keys (`pk_live_*` / `pk_test_*`) from Payout API keys (`rk_live_*` / `rk_test_*`). `paymos-langchain` enforces the same boundary locally before any HTTP request is signed.
- **Least-privilege by default:** Money-moving and destructive actions (`create_withdrawal`, `cancel_withdrawal`, `create_refund`, `cancel_invoice`, `block_payment_channel`, `unblock_payment_channel`) are disabled unless explicitly opted in through `PaymosToolPermissions`.
- **Per-scope sandbox auto-detection:** Test keys (`pk_test_*` and `rk_test_*`) automatically unlock only the matching sandbox simulation tools. Live keys (`pk_live_*` and `rk_live_*`) expose zero simulation tools by default.
- **Secret redaction in tool errors:** `PaymosAgentTools` catches SDK errors and redacts configured `api_secret` values as well as `sk_*`, `rk_*`, `whsec_*`, `HMAC-SHA256`, and `Bearer` credentials before returning error text to an LLM.
- **Transparent Paymos economics:** Accept **USDT, USDC, USD1, DAI** (stablecoins) and **XAUT** (gold-backed asset) across **13 deposit networks** and **11 payout networks** (NEAR and Sui are deposit-only). Standard incoming processing fee is **1.0%** (configurable `0–100%` pass-through to the payer; **0.3%** Enterprise rate on request), with **0% Paymos withdrawal commission** (subsidized network fee only) and automated AML screening in Production. Withdrawal address whitelisting is **off by default** (opt-in by the merchant Owner; live API payouts use a Payout key IP allowlist while the whitelist is off).

## Installation

Framework-agnostic install (OpenAI function calling, OpenAI Agents SDK, CrewAI, custom runtimes — zero LangChain dependency required):

```bash
pip install paymos-langchain
```

With LangChain `BaseToolkit` and `StructuredTool` support:

```bash
pip install "paymos-langchain[langchain]"
```

Requires Python 3.10+ and `paymos-sdk>=1.0.0`.

## Quickstart

### 1. LangChain (`PaymosToolkit`)

```python
import os
from paymos import Paymos
from paymos_langchain import PaymosToolkit, PaymosToolPermissions

payment_client = Paymos(
    api_key=os.environ["PAYMOS_PAYMENT_API_KEY"],   # pk_live_... or pk_test_...
    api_secret=os.environ["PAYMOS_PAYMENT_API_SECRET"],
)
payout_client = Paymos(
    api_key=os.environ["PAYMOS_PAYOUT_API_KEY"],     # rk_live_... or rk_test_...
    api_secret=os.environ["PAYMOS_PAYOUT_API_SECRET"],
)

toolkit = PaymosToolkit(
    payment_client=payment_client,
    payout_client=payout_client,
    permissions=PaymosToolPermissions(
        allow_refunds=False,
        allow_withdrawals=False,
        allow_cancellations=False,
        allow_channel_moderation=False,
    ),
)

tools = toolkit.get_tools()  # 15 safe default StructuredTool instances
```

### 2. Single-Key Setup (Payment-Only or Payout-Only)

Pass a single `client=` to automatically classify it by `client.api_key` prefix (`pk_*` -> Payment scope, `rk_*` -> Payout scope):

```python
from paymos import Paymos
from paymos_langchain import PaymosAgentTools

payment_only = PaymosAgentTools(
    client=Paymos("pk_live_...", "sk_live_..."),
)
# Exposes 12 safe Payment + shared tools (excludes balances and withdrawals)

payout_only = PaymosAgentTools(
    client=Paymos("rk_live_...", "sk_live_..."),
)
# Exposes 4 safe Payout + shared tools:
# ["get_server_time", "get_balances", "get_withdrawal", "list_withdrawals"]
```

If you use a custom non-prefixed key in tests, pass `key_scope="payment"` or `key_scope="payout"`.

### 3. OpenAI Function Calling / Agents SDK

```python
import json
from paymos import Paymos
from paymos_langchain import PaymosAgentTools

agent_tools = PaymosAgentTools(
    payment_client=Paymos("pk_test_...", "sk_test_..."),
)

# OpenAI Chat Completions format:
chat_tools = agent_tools.to_openai_tools()

# OpenAI Responses API / Agents SDK flat format:
responses_tools = agent_tools.to_openai_responses_tools()

# Dispatch a model tool call (accepts dict or raw JSON string):
result = agent_tools.execute_tool(
    "create_invoice",
    {
        "project_id": "prj_...",
        "amount": "25.00",
        "currency": "USD",
        "external_order_id": "order_1001",
    },
)
print(json.dumps(result))
```

### 4. Custom Adapter Seam (`tool_builder`)

`PaymosToolkit.get_tools(tool_builder=...)` lets you plug into CrewAI, AutoGen, or your own tool class without installing `langchain-core`:

```python
custom_tools = toolkit.get_tools(
    tool_builder=lambda spec, fn: {
        "name": spec.name,
        "description": spec.description,
        "parameters": spec.parameters,
        "run": fn,
    }
)
```

## Security Model & Permissions

| `PaymosToolPermissions` flag | Default | Tools unlocked (when matching client is configured) |
|---|---|---|
| `allow_withdrawals` | `False` | `create_withdrawal`, `cancel_withdrawal` (requires `payout_client`) |
| `allow_refunds` | `False` | `create_refund` (requires `payment_client`) |
| `allow_cancellations` | `False` | `cancel_invoice` (requires `payment_client`) |
| `allow_channel_moderation` | `False` | `block_payment_channel`, `unblock_payment_channel` (requires `payment_client`) |
| `enable_sandbox_tools` | `None` (auto) | `pk_test_*` unlocks 3 payment simulators; `rk_test_*` unlocks `simulate_withdrawal_completion`; `pk_live_*`/`rk_live_*` unlock 0 |

### Exceptions

- `ToolPermissionError` — raised with **0 network calls** when a tool is disabled by permissions, disabled in production, or outside the configured API key scope.
- `ToolValidationError` — raised with **0 network calls** when arguments fail schema validation (missing required fields, invalid enums, blank or `>500`-char `reason`, empty `stage=""`, or invalid RFC 3339 timestamps on `list_refunds`).
- `PaymosToolError` — base exception wrapping runtime SDK failures with `sanitize_error_message` replacing secrets with `[REDACTED]`.

## Complete 25-Tool Reference

| Tool | Key Scope | Gate | Description |
|---|---|---|---|
| `get_server_time` | `shared` | `default` | Get Paymos API server Unix timestamp |
| `create_invoice` | `payment` | `default` | Create an invoice with optional `products[]` line items |
| `get_invoice` | `payment` | `default` | Retrieve an invoice by `invoice_id` |
| `list_invoices` | `payment` | `default` | List invoices with cursor pagination and filters |
| `confirm_invoice_payment` | `payment` | `default` | Lock currency and network on an invoice for Host-to-Host checkout |
| `cancel_invoice` | `payment` | `allow_cancellations` | Cancel an invoice with a 1–500 character reason |
| `create_payment_channel` | `payment` | `default` | Idempotently create or fetch a customer's static payment channel |
| `get_payment_channel` | `payment` | `default` | Retrieve a payment channel and its provisioned network addresses |
| `list_payment_channels` | `payment` | `default` | List payment channels with cursor pagination and filters |
| `block_payment_channel` | `payment` | `allow_channel_moderation` | Block a payment channel from accepting deposits |
| `unblock_payment_channel` | `payment` | `allow_channel_moderation` | Unblock a payment channel |
| `get_payment_channel_deposit` | `payment` | `default` | Retrieve a single payment channel deposit by `deposit_id` |
| `read_payment_channel_deposits` | `payment` | `default` | Read one page of the confirmed deposit feed with `next_cursor` |
| `create_refund` | `payment` | `allow_refunds` | Create a server-calculated `full` or `overpayment` invoice refund |
| `get_refund` | `payment` | `default` | Retrieve a refund by `refund_id` |
| `list_refunds` | `payment` | `default` | List refunds with optional RFC 3339 `created_from` / `created_to` |
| `get_balances` | `payout` | `default` | Retrieve available merchant balances per asset |
| `create_withdrawal` | `payout` | `allow_withdrawals` | Create an idempotent single-recipient payout |
| `get_withdrawal` | `payout` | `default` | Retrieve a withdrawal by `withdrawal_id` |
| `list_withdrawals` | `payout` | `default` | List withdrawals with cursor pagination and filters |
| `cancel_withdrawal` | `payout` | `allow_withdrawals` | Cancel a withdrawal with a 1–500 character reason |
| `simulate_invoice_payment` | `payment` | `sandbox` | Sandbox: simulate invoice outcome (`paid`, `overpaid`, `underpay`, `cancel`, `paid_late`) |
| `simulate_payment_channel_deposit` | `payment` | `sandbox` | Sandbox: simulate channel deposit (omit `stage` for default `confirmed`) |
| `simulate_refund` | `payment` | `sandbox` | Sandbox: simulate terminal refund status (`completed`, `failed`, `cancelled`) |
| `simulate_withdrawal_completion` | `payout` | `sandbox` | Sandbox: simulate withdrawal completion |

## Documentation & Support

- Paymos Documentation: https://paymos.io/docs
- Python SDK: https://github.com/Paymos-labs/python-sdk
- Repository & Issues: https://github.com/Paymos-labs/paymos-langchain
- Support: support@paymos.io

## License

MIT License — Copyright (c) 2026 Paymos Labs.
