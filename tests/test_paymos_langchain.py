from __future__ import annotations

import json
import unittest
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

from paymos import Paymos, Response

from paymos_langchain import (
    ALL_TOOL_NAMES,
    REDACTED,
    PaymosAgentTools,
    PaymosToolError,
    PaymosToolkit,
    PaymosToolPermissions,
    PaymosToolSpec,
    ToolPermissionError,
    ToolValidationError,
    sanitize_error_message,
)

try:
    from langchain_core.tools import BaseTool as _LangChainBaseTool
    from langchain_core.tools import BaseToolkit as _LangChainBaseToolkit
except ImportError:
    _LangChainBaseTool = None
    _LangChainBaseToolkit = None


@dataclass
class RecordedRequest:
    method: str
    url: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body_text: str | None
    body_json: Any


class FakeTransport:
    """In-memory transport for real paymos.Paymos clients."""

    def __init__(self, handler: Callable[[RecordedRequest], Response] | None = None) -> None:
        self.calls: list[RecordedRequest] = []
        self._handler = handler

    def __call__(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> Response:
        parsed = urlsplit(url)
        body_text = body.decode("utf-8") if body is not None else None
        body_json = json.loads(body_text) if body_text else None
        record = RecordedRequest(
            method=method,
            url=url,
            path=parsed.path,
            query=parse_qs(parsed.query, keep_blank_values=True),
            headers=dict(headers),
            body_text=body_text,
            body_json=body_json,
        )
        self.calls.append(record)
        if self._handler is not None:
            return self._handler(record)
        return Response(200, json.dumps({"ok": True, "path": parsed.path, "method": method}), {})


def _make_client(
    api_key: str,
    api_secret: str,
    transport: FakeTransport,
) -> Paymos:
    return Paymos(
        api_key,
        api_secret,
        base_url="https://api.paymos.io",
        max_retries=0,
        transport=transport,
        clock=lambda: 1730419200.0,
        sleep=lambda _: None,
    )


class PaymosLangChainTestCase(unittest.TestCase):
    def test_default_least_privilege(self) -> None:
        transport = FakeTransport()
        pk_live = _make_client("pk_live_pay_1", "sk_live_pay_secret", transport)
        rk_live = _make_client("rk_live_out_1", "sk_live_out_secret", transport)

        self.assertEqual(len(ALL_TOOL_NAMES), 25)

        dual = PaymosAgentTools(payment_client=pk_live, payout_client=rk_live)
        dual_names = dual.list_tool_names()
        expected_dual = [
            "get_server_time",
            "create_invoice",
            "get_invoice",
            "list_invoices",
            "confirm_invoice_payment",
            "create_payment_channel",
            "get_payment_channel",
            "list_payment_channels",
            "get_payment_channel_deposit",
            "read_payment_channel_deposits",
            "get_refund",
            "list_refunds",
            "get_balances",
            "get_withdrawal",
            "list_withdrawals",
        ]
        self.assertEqual(len(dual_names), 15)
        self.assertEqual(dual_names, expected_dual)

        excluded_by_default = {
            "create_withdrawal",
            "cancel_withdrawal",
            "create_refund",
            "cancel_invoice",
            "block_payment_channel",
            "unblock_payment_channel",
            "simulate_invoice_payment",
            "simulate_payment_channel_deposit",
            "simulate_refund",
            "simulate_withdrawal_completion",
        }
        self.assertTrue(excluded_by_default.isdisjoint(dual_names))

        pk_only = PaymosAgentTools(client=pk_live)
        pk_only_names = pk_only.list_tool_names()
        self.assertEqual(len(pk_only_names), 12)
        self.assertIn("get_server_time", pk_only_names)
        self.assertIn("create_invoice", pk_only_names)
        self.assertIn("list_refunds", pk_only_names)
        self.assertNotIn("get_balances", pk_only_names)
        self.assertNotIn("get_withdrawal", pk_only_names)
        self.assertNotIn("list_withdrawals", pk_only_names)

        rk_only = PaymosAgentTools(client=rk_live)
        rk_only_names = rk_only.list_tool_names()
        self.assertEqual(
            rk_only_names,
            ["get_server_time", "get_balances", "get_withdrawal", "list_withdrawals"],
        )

        # Opt-in flags still strictly respect configured key scopes
        pk_with_payout_flag = PaymosAgentTools(
            payment_client=pk_live,
            permissions=PaymosToolPermissions(allow_withdrawals=True, allow_refunds=True),
        )
        self.assertIn("create_refund", pk_with_payout_flag.list_tool_names())
        self.assertNotIn("create_withdrawal", pk_with_payout_flag.list_tool_names())
        self.assertNotIn("cancel_withdrawal", pk_with_payout_flag.list_tool_names())

        rk_with_payment_flags = PaymosAgentTools(
            payout_client=rk_live,
            permissions=PaymosToolPermissions(
                allow_withdrawals=True,
                allow_refunds=True,
                allow_cancellations=True,
                allow_channel_moderation=True,
            ),
        )
        self.assertIn("create_withdrawal", rk_with_payment_flags.list_tool_names())
        self.assertIn("cancel_withdrawal", rk_with_payment_flags.list_tool_names())
        self.assertNotIn("create_refund", rk_with_payment_flags.list_tool_names())
        self.assertNotIn("cancel_invoice", rk_with_payment_flags.list_tool_names())
        self.assertNotIn("block_payment_channel", rk_with_payment_flags.list_tool_names())

        # Constructor guards
        with self.assertRaises(ValueError):
            PaymosAgentTools()
        with self.assertRaises(ValueError):
            PaymosAgentTools(client=pk_live, payment_client=pk_live)
        with self.assertRaises(ValueError):
            PaymosAgentTools(payment_client=rk_live)
        with self.assertRaises(ValueError):
            PaymosAgentTools(payout_client=pk_live)

        custom_client = _make_client("custom_key_1", "custom_secret_1", transport)
        with self.assertRaises(ValueError):
            PaymosAgentTools(client=custom_client)
        custom_payment = PaymosAgentTools(client=custom_client, key_scope="payment")
        self.assertIn("create_invoice", custom_payment.list_tool_names())
        self.assertNotIn("get_balances", custom_payment.list_tool_names())
        custom_payout = PaymosAgentTools(client=custom_client, key_scope="payout")
        self.assertEqual(
            custom_payout.list_tool_names(),
            ["get_server_time", "get_balances", "get_withdrawal", "list_withdrawals"],
        )

    def test_sandbox_auto_detection(self) -> None:
        transport = FakeTransport()
        pk_test = _make_client("pk_test_1", "sk_test_pay_secret", transport)
        rk_test = _make_client("rk_test_1", "sk_test_out_secret", transport)
        pk_live = _make_client("pk_live_1", "sk_live_pay_secret", transport)
        rk_live = _make_client("rk_live_1", "sk_live_out_secret", transport)

        payment_sims = {
            "simulate_invoice_payment",
            "simulate_payment_channel_deposit",
            "simulate_refund",
        }
        payout_sims = {"simulate_withdrawal_completion"}

        # pk_test_-only enables the 3 payment simulators only
        pk_test_only = PaymosAgentTools(payment_client=pk_test)
        names = set(pk_test_only.list_tool_names())
        self.assertTrue(payment_sims.issubset(names))
        self.assertTrue(payout_sims.isdisjoint(names))

        # rk_test_-only enables simulate_withdrawal_completion only
        rk_test_only = PaymosAgentTools(client=rk_test)
        names = set(rk_test_only.list_tool_names())
        self.assertTrue(payout_sims.issubset(names))
        self.assertTrue(payment_sims.isdisjoint(names))

        # Mixed pk_test_ + rk_live_ enables payment simulators only
        mixed_pay_test = PaymosAgentTools(payment_client=pk_test, payout_client=rk_live)
        names = set(mixed_pay_test.list_tool_names())
        self.assertTrue(payment_sims.issubset(names))
        self.assertNotIn("simulate_withdrawal_completion", names)

        # Mixed pk_live_ + rk_test_ enables payout simulator only
        mixed_out_test = PaymosAgentTools(payment_client=pk_live, payout_client=rk_test)
        names = set(mixed_out_test.list_tool_names())
        self.assertIn("simulate_withdrawal_completion", names)
        self.assertTrue(payment_sims.isdisjoint(names))

        # Live keys default to 0 simulators
        live_dual = PaymosAgentTools(payment_client=pk_live, payout_client=rk_live)
        names = set(live_dual.list_tool_names())
        self.assertTrue((payment_sims | payout_sims).isdisjoint(names))

        # Explicit enable_sandbox_tools=False disables simulators on test keys
        disabled_test = PaymosAgentTools(
            payment_client=pk_test,
            payout_client=rk_test,
            permissions=PaymosToolPermissions(enable_sandbox_tools=False),
        )
        self.assertTrue((payment_sims | payout_sims).isdisjoint(disabled_test.list_tool_names()))

        # Explicit enable_sandbox_tools=True still respects configured client scopes
        forced_pk_only = PaymosAgentTools(
            payment_client=pk_live,
            permissions=PaymosToolPermissions(enable_sandbox_tools=True),
        )
        names = set(forced_pk_only.list_tool_names())
        self.assertTrue(payment_sims.issubset(names))
        self.assertNotIn("simulate_withdrawal_completion", names)

        # Dual test clients with all opt-ins expose all 25 tools
        all_enabled = PaymosAgentTools(
            payment_client=pk_test,
            payout_client=rk_test,
            permissions=PaymosToolPermissions(
                allow_withdrawals=True,
                allow_refunds=True,
                allow_cancellations=True,
                allow_channel_moderation=True,
            ),
        )
        self.assertEqual(len(all_enabled.list_tool_names()), 25)
        self.assertEqual(set(all_enabled.list_tool_names()), set(ALL_TOOL_NAMES))

    def test_openai_schemas_and_execution(self) -> None:
        transport = FakeTransport()
        pk_test = _make_client("pk_test_exec", "sk_test_exec_pay", transport)
        rk_test = _make_client("rk_test_exec", "sk_test_exec_out", transport)

        tools = PaymosAgentTools(
            payment_client=pk_test,
            payout_client=rk_test,
            permissions=PaymosToolPermissions(
                allow_withdrawals=True,
                allow_refunds=True,
                allow_cancellations=True,
                allow_channel_moderation=True,
            ),
        )

        openai_tools = tools.to_openai_tools()
        self.assertEqual(len(openai_tools), 25)
        for item in openai_tools:
            self.assertEqual(item["type"], "function")
            fn = item["function"]
            self.assertIn(fn["name"], ALL_TOOL_NAMES)
            self.assertIsInstance(fn["description"], str)
            self.assertTrue(fn["description"])
            self.assertEqual(fn["parameters"]["type"], "object")
            self.assertIs(fn["parameters"]["additionalProperties"], False)

        responses_tools = tools.to_openai_responses_tools()
        self.assertEqual(len(responses_tools), 25)
        self.assertEqual(responses_tools[0]["type"], "function")
        self.assertEqual(responses_tools[0]["name"], "get_server_time")
        self.assertIs(responses_tools[0]["strict"], False)

        # 1. get_server_time
        tools.execute_tool("get_server_time", {})
        self.assertEqual(transport.calls[-1].method, "GET")
        self.assertEqual(transport.calls[-1].path, "/v1/time")

        # 2. create_invoice with optional products[]
        tools.execute_tool(
            "create_invoice",
            {
                "project_id": "prj_1",
                "amount": "59.00",
                "currency": "USD",
                "external_order_id": "ord_1",
                "customer_fee_percent": 50,
                "products": [
                    {
                        "title": "Studio Pro",
                        "description": "One-month plan",
                        "quantity": 2,
                        "unit_amount": "24.50",
                    },
                    {"title": "Priority Support", "quantity": 1, "unit_amount": "10.00"},
                ],
            },
        )
        req = transport.calls[-1]
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.path, "/v1/invoices")
        self.assertTrue(req.headers["Authorization"].startswith("HMAC-SHA256 pk_test_exec:"))
        self.assertEqual(req.body_json["project_id"], "prj_1")
        self.assertEqual(req.body_json["customer_fee_percent"], 50)
        self.assertEqual(len(req.body_json["products"]), 2)
        self.assertEqual(req.body_json["products"][0]["description"], "One-month plan")
        self.assertNotIn("description", req.body_json["products"][1])

        # 3. confirm_invoice_payment (3 positional args in paymos-sdk)
        tools.execute_tool(
            "confirm_invoice_payment",
            json.dumps({"invoice_id": "inv_1", "currency": "USDT", "network": "TRC20"}),
        )
        req = transport.calls[-1]
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.path, "/v1/invoices/inv_1/confirm-payment")
        self.assertEqual(req.body_json, {"currency": "USDT", "network": "TRC20"})

        # 4. create_refund (kw-only in paymos-sdk)
        tools.execute_tool(
            "create_refund",
            {"invoice_id": "inv_1", "mode": "full", "external_order_id": "ref_1"},
        )
        req = transport.calls[-1]
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.path, "/v1/refunds")
        self.assertEqual(
            req.body_json,
            {"invoice_id": "inv_1", "mode": "full", "external_order_id": "ref_1"},
        )

        # 5. list_refunds with RFC 3339 strings
        tools.execute_tool(
            "list_refunds",
            {
                "invoice_id": "inv_1",
                "status": ["completed", "created"],
                "created_from": "2026-11-01T00:00:00Z",
                "created_to": "2026-11-30T23:59:59+00:00",
            },
        )
        req = transport.calls[-1]
        self.assertEqual(req.method, "GET")
        self.assertEqual(req.path, "/v1/refunds")
        self.assertEqual(req.query["created_from"], ["2026-11-01T00:00:00Z"])
        self.assertEqual(req.query["created_to"], ["2026-11-30T23:59:59+00:00"])

        # 6. simulate_payment_channel_deposit omits unset stage (never sends stage: null or "")
        tools.execute_tool(
            "simulate_payment_channel_deposit",
            {
                "payment_channel_id": "pch_1",
                "amount": "15.00",
                "currency": "USDT",
                "network": "TRC20",
            },
        )
        req = transport.calls[-1]
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.path, "/v1/sandbox/payment-channels/pch_1/simulate-deposit")
        self.assertEqual(req.body_json, {"amount": "15.00", "currency": "USDT", "network": "TRC20"})
        self.assertNotIn("stage", req.body_json)

        tools.execute_tool(
            "simulate_payment_channel_deposit",
            {
                "payment_channel_id": "pch_1",
                "amount": "15.00",
                "currency": "USDT",
                "network": "TRC20",
                "stage": None,
            },
        )
        self.assertNotIn("stage", transport.calls[-1].body_json)

        tools.execute_tool(
            "simulate_payment_channel_deposit",
            {
                "payment_channel_id": "pch_1",
                "amount": "15.00",
                "currency": "USDT",
                "network": "TRC20",
                "stage": "confirming",
            },
        )
        self.assertEqual(transport.calls[-1].body_json["stage"], "confirming")

        # 7. Remaining endpoints verify exact SDK dispatch and Payout key routing
        tools.execute_tool("get_invoice", {"invoice_id": "inv_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/invoices/inv_1")

        tools.execute_tool("list_invoices", {"limit": 10, "status": ["paid"]})
        self.assertEqual(transport.calls[-1].path, "/v1/invoices")

        tools.execute_tool("cancel_invoice", {"invoice_id": "inv_1", "reason": "Customer requested"})
        self.assertEqual(transport.calls[-1].path, "/v1/invoices/inv_1/cancel")
        self.assertEqual(transport.calls[-1].body_json, {"reason": "Customer requested"})

        tools.execute_tool("create_payment_channel", {"project_id": "prj_1", "external_id": "cust_42"})
        self.assertEqual(transport.calls[-1].path, "/v1/payment-channels")
        self.assertEqual(transport.calls[-1].body_json, {"project_id": "prj_1", "external_id": "cust_42"})

        tools.execute_tool("get_payment_channel", {"payment_channel_id": "pch_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/payment-channels/pch_1")

        tools.execute_tool("list_payment_channels", {"status": ["active"], "project_id": "prj_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/payment-channels")

        tools.execute_tool("block_payment_channel", {"payment_channel_id": "pch_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/payment-channels/pch_1/block")

        tools.execute_tool("unblock_payment_channel", {"payment_channel_id": "pch_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/payment-channels/pch_1/unblock")

        tools.execute_tool("get_payment_channel_deposit", {"deposit_id": "pcd_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/payment-channel-deposits/pcd_1")

        tools.execute_tool("read_payment_channel_deposits", {"limit": 50, "confirmed_from": 1730000000})
        self.assertEqual(transport.calls[-1].path, "/v1/payment-channel-deposits")

        tools.execute_tool("get_refund", {"refund_id": "ref_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/refunds/ref_1")

        tools.execute_tool("get_balances", {})
        self.assertEqual(transport.calls[-1].path, "/v1/balances")
        self.assertTrue(transport.calls[-1].headers["Authorization"].startswith("HMAC-SHA256 rk_test_exec:"))

        tools.execute_tool(
            "create_withdrawal",
            {
                "destination_address": "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb",
                "network": "TRC20",
                "currency": "USDT",
                "amount": "25.00",
                "external_order_id": "wd_order_1",
            },
        )
        req = transport.calls[-1]
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.path, "/v1/withdrawals")
        self.assertTrue(req.headers["Authorization"].startswith("HMAC-SHA256 rk_test_exec:"))

        tools.execute_tool("get_withdrawal", {"withdrawal_id": "wd_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/withdrawals/wd_1")

        tools.execute_tool("list_withdrawals", {"limit": 5, "created_from": 1730000000})
        self.assertEqual(transport.calls[-1].path, "/v1/withdrawals")

        tools.execute_tool("cancel_withdrawal", {"withdrawal_id": "wd_1", "reason": "Duplicate request"})
        self.assertEqual(transport.calls[-1].path, "/v1/withdrawals/wd_1/cancel")
        self.assertEqual(transport.calls[-1].body_json, {"reason": "Duplicate request"})

        tools.execute_tool("simulate_invoice_payment", {"invoice_id": "inv_1", "stage": "paid"})
        self.assertEqual(transport.calls[-1].path, "/v1/sandbox/invoices/inv_1/simulate-payment")

        tools.execute_tool("simulate_refund", {"refund_id": "ref_1", "status": "completed"})
        self.assertEqual(transport.calls[-1].path, "/v1/sandbox/refunds/ref_1/simulate")

        tools.execute_tool("simulate_withdrawal_completion", {"withdrawal_id": "wd_1"})
        self.assertEqual(transport.calls[-1].path, "/v1/sandbox/withdrawals/wd_1/simulate-completion")
        self.assertTrue(transport.calls[-1].headers["Authorization"].startswith("HMAC-SHA256 rk_test_exec:"))

    def test_validation_and_secret_redaction(self) -> None:
        raw_api_secret = "custom_nonstandard_api_secret_999"

        def failing_handler(_: RecordedRequest) -> Response:
            body = json.dumps(
                {
                    "type": "https://paymos.io/errors/internal",
                    "title": "Internal Error",
                    "status": 500,
                    "code": "upstream_error",
                    "detail": (
                        f"leak api_secret={raw_api_secret} "
                        "sk=sk_test_secret123 rk=rk_live_payout456 wh=whsec_hook789 "
                        "auth=HMAC-SHA256 pk_live_1:AbCdEf123== "
                        "token=Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"
                    ),
                }
            )
            return Response(500, body, {})

        transport = FakeTransport(handler=failing_handler)
        pk_live = _make_client("pk_live_val", raw_api_secret, transport)
        rk_live = _make_client("rk_live_val", "sk_live_payout_secret_abc", transport)

        default_tools = PaymosAgentTools(payment_client=pk_live, payout_client=rk_live)

        # Disabled opt-in tool raises ToolPermissionError with 0 transport calls
        with self.assertRaises(ToolPermissionError):
            default_tools.execute_tool(
                "create_withdrawal",
                {
                    "destination_address": "0xabc",
                    "network": "ARBITRUM",
                    "currency": "USDT",
                    "amount": "10.00",
                    "external_order_id": "wd_1",
                },
            )
        self.assertEqual(len(transport.calls), 0)

        # Out-of-scope tool raises ToolPermissionError with 0 transport calls
        pk_only = PaymosAgentTools(payment_client=pk_live)
        with self.assertRaises(ToolPermissionError):
            pk_only.execute_tool("get_balances", {})
        self.assertEqual(len(transport.calls), 0)

        # Unknown tool raises ToolValidationError with 0 transport calls
        with self.assertRaises(ToolValidationError):
            default_tools.execute_tool("nonexistent_tool", {})
        self.assertEqual(len(transport.calls), 0)

        # Missing required argument raises ToolValidationError with 0 transport calls
        with self.assertRaises(ToolValidationError):
            default_tools.execute_tool("create_invoice", {"amount": "10.00"})
        self.assertEqual(len(transport.calls), 0)

        # Blank or overlong cancellation reason raises ToolValidationError with 0 transport calls
        cancel_tools = PaymosAgentTools(
            payment_client=pk_live,
            permissions=PaymosToolPermissions(allow_cancellations=True, enable_sandbox_tools=True),
        )
        with self.assertRaises(ToolValidationError):
            cancel_tools.execute_tool("cancel_invoice", {"invoice_id": "inv_1", "reason": "   "})
        with self.assertRaises(ToolValidationError):
            cancel_tools.execute_tool("cancel_invoice", {"invoice_id": "inv_1", "reason": "x" * 501})
        self.assertEqual(len(transport.calls), 0)

        # Empty string stage in simulate_payment_channel_deposit is rejected
        with self.assertRaises(ToolValidationError):
            cancel_tools.execute_tool(
                "simulate_payment_channel_deposit",
                {
                    "payment_channel_id": "pch_1",
                    "amount": "10.00",
                    "currency": "USDT",
                    "network": "TRC20",
                    "stage": "",
                },
            )
        self.assertEqual(len(transport.calls), 0)

        # Invalid RFC 3339 date in list_refunds is rejected
        with self.assertRaises(ToolValidationError):
            default_tools.execute_tool("list_refunds", {"created_from": "1730419200"})
        self.assertEqual(len(transport.calls), 0)

        # Boolean passed for integer field and unknown extra arguments are rejected
        with self.assertRaises(ToolValidationError):
            default_tools.execute_tool(
                "create_invoice",
                {
                    "project_id": "prj_1",
                    "amount": "10.00",
                    "currency": "USD",
                    "external_order_id": "ord_bool",
                    "customer_fee_percent": True,
                },
            )
        with self.assertRaises(ToolValidationError):
            default_tools.execute_tool("get_server_time", {"unexpected": "field"})
        self.assertEqual(len(transport.calls), 0)

        # SDK error redacts api_secret and all credential patterns
        with self.assertRaises(PaymosToolError) as ctx:
            default_tools.execute_tool("get_server_time", {})
        self.assertEqual(len(transport.calls), 1)
        message = str(ctx.exception)
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.code, "upstream_error")
        self.assertIn(REDACTED, message)
        for secret_fragment in (
            raw_api_secret,
            "sk_test_secret123",
            "rk_live_payout456",
            "whsec_hook789",
            "AbCdEf123==",
            "eyJhbGciOiJIUzI1NiJ9",
        ):
            self.assertNotIn(secret_fragment, message)

        # Direct helper verification
        cleaned = sanitize_error_message(
            "failed sk_live_abc123 Bearer tok_xyz_999 explicit_secret",
            secrets=["explicit_secret"],
        )
        self.assertEqual(cleaned, f"failed {REDACTED} {REDACTED} {REDACTED}")

    def test_langchain_toolkit_adapter(self) -> None:
        transport = FakeTransport()
        pk_live = _make_client("pk_live_tk", "sk_live_tk_pay", transport)
        rk_live = _make_client("rk_live_tk", "sk_live_tk_out", transport)

        toolkit = PaymosToolkit(payment_client=pk_live, payout_client=rk_live)
        recorded: list[tuple[PaymosToolSpec, Callable[..., Any]]] = []

        def recording_builder(spec: PaymosToolSpec, func: Callable[..., Any]) -> dict[str, Any]:
            recorded.append((spec, func))
            return {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
                "func": func,
            }

        built_tools = toolkit.get_tools(tool_builder=recording_builder)
        self.assertEqual(len(built_tools), 15)
        self.assertEqual([item["name"] for item in built_tools], toolkit.list_tool_names())

        tools_by_name = {item["name"]: item for item in built_tools}
        self.assertIn("create_invoice", tools_by_name)
        self.assertIn("get_balances", tools_by_name)
        self.assertNotIn("create_withdrawal", tools_by_name)
        self.assertEqual(tools_by_name["create_invoice"]["parameters"]["type"], "object")
        self.assertTrue(tools_by_name["create_invoice"]["description"])

        # Execute built tools via both keyword arguments and mapping argument
        invoice_res = tools_by_name["create_invoice"]["func"](
            project_id="prj_1",
            amount="12.50",
            currency="USD",
            external_order_id="tk_ord_1",
        )
        self.assertTrue(invoice_res["ok"])
        self.assertEqual(transport.calls[-1].path, "/v1/invoices")
        self.assertTrue(transport.calls[-1].headers["Authorization"].startswith("HMAC-SHA256 pk_live_tk:"))

        balance_res = tools_by_name["get_balances"]["func"]({})
        self.assertTrue(balance_res["ok"])
        self.assertEqual(transport.calls[-1].path, "/v1/balances")
        self.assertTrue(transport.calls[-1].headers["Authorization"].startswith("HMAC-SHA256 rk_live_tk:"))

        # Key-scope and permission filtering is preserved through PaymosToolkit
        scoped_toolkit = PaymosToolkit(
            client=pk_live,
            permissions=PaymosToolPermissions(allow_refunds=True),
        )
        scoped_tools = scoped_toolkit.get_tools(tool_builder=recording_builder)
        scoped_names = [item["name"] for item in scoped_tools]
        self.assertIn("create_refund", scoped_names)
        self.assertNotIn("get_balances", scoped_names)
        self.assertNotIn("cancel_invoice", scoped_names)

        # Wrapping existing PaymosAgentTools works and rejects ambiguous args
        wrapped = PaymosToolkit(agent_tools=PaymosAgentTools(client=rk_live))
        self.assertEqual(
            wrapped.list_tool_names(),
            ["get_server_time", "get_balances", "get_withdrawal", "list_withdrawals"],
        )
        with self.assertRaises(ValueError):
            PaymosToolkit(agent_tools=PaymosAgentTools(client=rk_live), client=pk_live)

        # Native langchain-core integration vs optional dependency ImportError
        if _LangChainBaseToolkit is None:
            with self.assertRaises(ImportError) as import_ctx:
                toolkit.get_tools()
            self.assertIn("paymos-langchain[langchain]", str(import_ctx.exception))
        else:
            self.assertIsInstance(toolkit, _LangChainBaseToolkit)
            native_tools = toolkit.get_tools()
            self.assertEqual(len(native_tools), 15)
            native_by_name = {tool.name: tool for tool in native_tools}
            if _LangChainBaseTool is not None:
                self.assertIsInstance(native_by_name["create_invoice"], _LangChainBaseTool)
            raw_json = native_by_name["create_invoice"].invoke(
                {
                    "project_id": "prj_1",
                    "amount": "20.00",
                    "currency": "USD",
                    "external_order_id": "lc_ord_1",
                    "products": [{"title": "Plan", "quantity": 1, "unit_amount": "20.00"}],
                }
            )
            parsed = json.loads(raw_json)
            self.assertTrue(parsed["ok"])
            self.assertEqual(transport.calls[-1].path, "/v1/invoices")
            self.assertEqual(transport.calls[-1].body_json["products"][0]["title"], "Plan")


if __name__ == "__main__":
    unittest.main()
