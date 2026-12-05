from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from .errors import PaymosToolError, ToolPermissionError, ToolValidationError, sanitize_error_message
from .schemas import get_tool_schema, validate_arguments

KeyScope = Literal["payment", "payout"]
ToolScope = Literal["shared", "payment", "payout"]
ToolGate = Literal[
    "default",
    "allow_withdrawals",
    "allow_refunds",
    "allow_cancellations",
    "allow_channel_moderation",
    "sandbox",
]


class PaymosClientLike(Protocol):
    """Minimal structural interface satisfied by paymos.Paymos."""

    api_key: str
    api_secret: str
    invoices: Any
    withdrawals: Any
    refunds: Any
    payment_channels: Any
    payment_channel_deposits: Any
    balances: Any
    system: Any


@dataclass(frozen=True)
class PaymosToolPermissions:
    """Least-privilege permission flags for Paymos AI agent tools."""

    allow_withdrawals: bool = False
    allow_refunds: bool = False
    allow_cancellations: bool = False
    allow_channel_moderation: bool = False
    enable_sandbox_tools: bool | None = None


@dataclass(frozen=True)
class PaymosToolSpec:
    """Public specification and JSON Schema for a single Paymos agent tool."""

    name: str
    description: str
    scope: ToolScope
    gate: ToolGate
    parameters: dict[str, Any]


@dataclass(frozen=True)
class _ToolDefinition:
    name: str
    scope: ToolScope
    gate: ToolGate
    description: str


_TOOL_DEFINITIONS: tuple[_ToolDefinition, ...] = (
    _ToolDefinition(
        name="get_server_time",
        scope="shared",
        gate="default",
        description="Get the current Paymos API server Unix timestamp in seconds.",
    ),
    _ToolDefinition(
        name="create_invoice",
        scope="payment",
        gate="default",
        description=(
            "Create a Paymos payment invoice in fiat or crypto (USDT, USDC, USD1, DAI, XAUT) "
            "with an idempotent external_order_id and optional checkout line items."
        ),
    ),
    _ToolDefinition(
        name="get_invoice",
        scope="payment",
        gate="default",
        description="Retrieve a single Paymos invoice by invoice_id.",
    ),
    _ToolDefinition(
        name="list_invoices",
        scope="payment",
        gate="default",
        description="List Paymos invoices with optional cursor pagination and filters.",
    ),
    _ToolDefinition(
        name="confirm_invoice_payment",
        scope="payment",
        gate="default",
        description=(
            "Lock the payer's selected crypto currency and network on an invoice and return "
            "the deposit address and locked payment amount."
        ),
    ),
    _ToolDefinition(
        name="cancel_invoice",
        scope="payment",
        gate="allow_cancellations",
        description="Cancel an active Paymos invoice with a mandatory non-empty reason (1-500 characters).",
    ),
    _ToolDefinition(
        name="create_payment_channel",
        scope="payment",
        gate="default",
        description=(
            "Create or idempotently fetch a customer's static multi-network payment channel "
            "by project_id and external_id."
        ),
    ),
    _ToolDefinition(
        name="get_payment_channel",
        scope="payment",
        gate="default",
        description="Retrieve a Paymos payment channel and its network deposit addresses by payment_channel_id.",
    ),
    _ToolDefinition(
        name="list_payment_channels",
        scope="payment",
        gate="default",
        description="List Paymos payment channels with optional cursor pagination and filters.",
    ),
    _ToolDefinition(
        name="block_payment_channel",
        scope="payment",
        gate="allow_channel_moderation",
        description="Block a Paymos payment channel so it stops accepting new deposits.",
    ),
    _ToolDefinition(
        name="unblock_payment_channel",
        scope="payment",
        gate="allow_channel_moderation",
        description="Unblock a previously blocked Paymos payment channel.",
    ),
    _ToolDefinition(
        name="get_payment_channel_deposit",
        scope="payment",
        gate="default",
        description="Retrieve a single payment channel deposit by deposit_id.",
    ),
    _ToolDefinition(
        name="read_payment_channel_deposits",
        scope="payment",
        gate="default",
        description=(
            "Read one page of the confirmed payment channel deposit feed and return items "
            "plus the next_cursor to persist for the next poll."
        ),
    ),
    _ToolDefinition(
        name="create_refund",
        scope="payment",
        gate="allow_refunds",
        description=(
            "Initiate a server-calculated 'full' or 'overpayment' refund back to the original "
            "sender of an invoice deposit."
        ),
    ),
    _ToolDefinition(
        name="get_refund",
        scope="payment",
        gate="default",
        description="Retrieve a single Paymos refund by refund_id.",
    ),
    _ToolDefinition(
        name="list_refunds",
        scope="payment",
        gate="default",
        description="List Paymos refunds with optional cursor pagination, status, and RFC 3339 date filters.",
    ),
    _ToolDefinition(
        name="get_balances",
        scope="payout",
        gate="default",
        description="Get available merchant balances per asset using the Payout API key.",
    ),
    _ToolDefinition(
        name="create_withdrawal",
        scope="payout",
        gate="allow_withdrawals",
        description=(
            "Create a single-recipient Paymos withdrawal to a blockchain address on one of "
            "the 11 supported payout networks (0% Paymos withdrawal commission)."
        ),
    ),
    _ToolDefinition(
        name="get_withdrawal",
        scope="payout",
        gate="default",
        description="Retrieve a single Paymos withdrawal by withdrawal_id.",
    ),
    _ToolDefinition(
        name="list_withdrawals",
        scope="payout",
        gate="default",
        description="List Paymos withdrawals with optional cursor pagination and filters.",
    ),
    _ToolDefinition(
        name="cancel_withdrawal",
        scope="payout",
        gate="allow_withdrawals",
        description="Cancel a Paymos withdrawal with a mandatory non-empty reason (1-500 characters).",
    ),
    _ToolDefinition(
        name="simulate_invoice_payment",
        scope="payment",
        gate="sandbox",
        description="Sandbox only: simulate a payment lifecycle outcome on a test invoice.",
    ),
    _ToolDefinition(
        name="simulate_payment_channel_deposit",
        scope="payment",
        gate="sandbox",
        description=(
            "Sandbox only: simulate a deposit into a test payment channel. "
            "Omit stage to simulate a confirmed deposit."
        ),
    ),
    _ToolDefinition(
        name="simulate_refund",
        scope="payment",
        gate="sandbox",
        description="Sandbox only: drive a test refund to 'completed', 'failed', or 'cancelled'.",
    ),
    _ToolDefinition(
        name="simulate_withdrawal_completion",
        scope="payout",
        gate="sandbox",
        description="Sandbox only: simulate completion of a test withdrawal.",
    ),
)

_TOOL_DEFINITIONS_BY_NAME: dict[str, _ToolDefinition] = {defn.name: defn for defn in _TOOL_DEFINITIONS}


def _api_key_startswith(client: PaymosClientLike, prefix: str) -> bool:
    api_key = getattr(client, "api_key", None)
    return isinstance(api_key, str) and api_key.startswith(prefix)


class PaymosAgentTools:
    """Framework-agnostic Paymos AI agent tools with key-scope isolation and least-privilege gating."""

    def __init__(
        self,
        *,
        payment_client: PaymosClientLike | None = None,
        payout_client: PaymosClientLike | None = None,
        client: PaymosClientLike | None = None,
        key_scope: KeyScope | None = None,
        permissions: PaymosToolPermissions | None = None,
    ) -> None:
        if client is not None:
            if payment_client is not None or payout_client is not None:
                raise ValueError("Pass either 'client' or 'payment_client'/'payout_client', not both.")
            resolved_scope = self._classify_single_client(client, key_scope)
            if resolved_scope == "payment":
                payment_client = client
            else:
                payout_client = client
        elif key_scope is not None:
            raise ValueError("'key_scope' can only be specified when using the single 'client' parameter.")

        if payment_client is None and payout_client is None:
            raise ValueError("At least one of 'payment_client', 'payout_client', or 'client' is required.")

        if payment_client is not None and _api_key_startswith(payment_client, "rk_"):
            raise ValueError("payment_client cannot use a Payout ('rk_*') API key.")
        if payout_client is not None and _api_key_startswith(payout_client, "pk_"):
            raise ValueError("payout_client cannot use a Payment ('pk_*') API key.")

        if permissions is None:
            resolved_permissions = PaymosToolPermissions()
        elif isinstance(permissions, PaymosToolPermissions):
            resolved_permissions = permissions
        else:
            raise TypeError("'permissions' must be a PaymosToolPermissions instance.")

        self._payment_client = payment_client
        self._payout_client = payout_client
        self.permissions = resolved_permissions

        self._payment_sandbox = bool(
            self._payment_client is not None
            and (
                self.permissions.enable_sandbox_tools
                if self.permissions.enable_sandbox_tools is not None
                else _api_key_startswith(self._payment_client, "pk_test_")
            )
        )
        self._payout_sandbox = bool(
            self._payout_client is not None
            and (
                self.permissions.enable_sandbox_tools
                if self.permissions.enable_sandbox_tools is not None
                else _api_key_startswith(self._payout_client, "rk_test_")
            )
        )

        secrets: list[str] = []
        for candidate in (self._payment_client, self._payout_client):
            if candidate is not None:
                secret = getattr(candidate, "api_secret", None)
                if isinstance(secret, str) and secret:
                    secrets.append(secret)
        self._secrets: tuple[str, ...] = tuple(dict.fromkeys(secrets))

        self._enabled_specs: dict[str, PaymosToolSpec] = {}
        for defn in _TOOL_DEFINITIONS:
            if self._is_enabled(defn):
                self._enabled_specs[defn.name] = PaymosToolSpec(
                    name=defn.name,
                    description=defn.description,
                    scope=defn.scope,
                    gate=defn.gate,
                    parameters=get_tool_schema(defn.name),
                )

    @staticmethod
    def _classify_single_client(client: PaymosClientLike, key_scope: KeyScope | None) -> KeyScope:
        inferred: KeyScope | None = None
        if _api_key_startswith(client, "pk_"):
            inferred = "payment"
        elif _api_key_startswith(client, "rk_"):
            inferred = "payout"

        if key_scope is not None:
            if key_scope not in ("payment", "payout"):
                raise ValueError("key_scope must be 'payment' or 'payout'.")
            if inferred is not None and inferred != key_scope:
                raise ValueError(
                    f"client.api_key prefix implies '{inferred}' scope, which conflicts with key_scope='{key_scope}'."
                )
            return key_scope

        if inferred is None:
            raise ValueError(
                "Cannot classify single 'client' from client.api_key prefix; "
                "use a 'pk_*'/'rk_*' key or pass key_scope='payment'|'payout'."
            )
        return inferred

    def _is_enabled(self, defn: _ToolDefinition) -> bool:
        if defn.scope == "payment" and self._payment_client is None:
            return False
        if defn.scope == "payout" and self._payout_client is None:
            return False

        if defn.gate == "default":
            return True
        if defn.gate == "allow_withdrawals":
            return self.permissions.allow_withdrawals
        if defn.gate == "allow_refunds":
            return self.permissions.allow_refunds
        if defn.gate == "allow_cancellations":
            return self.permissions.allow_cancellations
        if defn.gate == "allow_channel_moderation":
            return self.permissions.allow_channel_moderation
        if defn.gate == "sandbox":
            return self._payment_sandbox if defn.scope == "payment" else self._payout_sandbox
        return False

    def list_tool_names(self) -> list[str]:
        """Return enabled tool names in canonical catalog order."""
        return list(self._enabled_specs.keys())

    def get_tool_specs(self) -> list[PaymosToolSpec]:
        """Return fresh copies of enabled PaymosToolSpec definitions."""
        return [
            PaymosToolSpec(
                name=spec.name,
                description=spec.description,
                scope=spec.scope,
                gate=spec.gate,
                parameters=copy.deepcopy(spec.parameters),
            )
            for spec in self._enabled_specs.values()
        ]

    def get_tool_spec(self, tool_name: str) -> PaymosToolSpec:
        """Return a fresh copy of the spec for an enabled tool, raising if unknown or disabled."""
        self._ensure_enabled(tool_name)
        spec = self._enabled_specs[tool_name]
        return PaymosToolSpec(
            name=spec.name,
            description=spec.description,
            scope=spec.scope,
            gate=spec.gate,
            parameters=copy.deepcopy(spec.parameters),
        )

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Export enabled tools in OpenAI Chat Completions function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": copy.deepcopy(spec.parameters),
                },
            }
            for spec in self._enabled_specs.values()
        ]

    def to_openai_responses_tools(self) -> list[dict[str, Any]]:
        """Export enabled tools in OpenAI Responses API / Agents SDK flat function format."""
        return [
            {
                "type": "function",
                "name": spec.name,
                "description": spec.description,
                "parameters": copy.deepcopy(spec.parameters),
                "strict": False,
            }
            for spec in self._enabled_specs.values()
        ]

    def execute_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Validate permissions and arguments, then dispatch to paymos-sdk with secret redaction."""
        self._ensure_enabled(tool_name)
        parsed = self._parse_arguments(tool_name, arguments)
        validated = validate_arguments(tool_name, parsed)
        try:
            return self._dispatch(tool_name, validated)
        except PaymosToolError:
            raise
        except Exception as exc:
            status = getattr(exc, "status", None)
            status_code = status if isinstance(status, int) and not isinstance(status, bool) else None
            raw_code = getattr(exc, "code", None)
            err_code = raw_code if isinstance(raw_code, str) and raw_code else "sdk_error"
            raw_message = str(exc) or exc.__class__.__name__
            sanitized = sanitize_error_message(raw_message, self._secrets)
            raise PaymosToolError(
                sanitized,
                code=err_code,
                tool_name=tool_name,
                status_code=status_code,
            ) from None

    def execute_tool_json(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | str | None = None,
    ) -> str:
        """Execute a tool and serialize its JSON-compatible result as a UTF-8 JSON string."""
        result = self.execute_tool(tool_name, arguments)
        return json.dumps(result, ensure_ascii=False)

    def _ensure_enabled(self, tool_name: str) -> None:
        defn = _TOOL_DEFINITIONS_BY_NAME.get(tool_name)
        if defn is None:
            raise ToolValidationError(
                f"Unknown Paymos tool: '{tool_name}'.",
                code="unknown_tool",
                tool_name=tool_name,
            )
        if tool_name in self._enabled_specs:
            return

        if defn.scope == "payment" and self._payment_client is None:
            raise ToolPermissionError(
                f"Tool '{tool_name}' requires a Payment API client ('pk_*').",
                code="payment_key_required",
                tool_name=tool_name,
            )
        if defn.scope == "payout" and self._payout_client is None:
            raise ToolPermissionError(
                f"Tool '{tool_name}' requires a Payout API client ('rk_*').",
                code="payout_key_required",
                tool_name=tool_name,
            )
        if defn.gate == "sandbox":
            raise ToolPermissionError(
                f"Sandbox tool '{tool_name}' is disabled for the configured credentials.",
                code="sandbox_tool_disabled",
                tool_name=tool_name,
            )
        raise ToolPermissionError(
            f"Tool '{tool_name}' is disabled; set PaymosToolPermissions({defn.gate}=True) to enable it.",
            code="tool_permission_denied",
            tool_name=tool_name,
        )

    @staticmethod
    def _parse_arguments(
        tool_name: str,
        arguments: Mapping[str, Any] | str | None,
    ) -> Mapping[str, Any] | None:
        if arguments is None or isinstance(arguments, Mapping):
            return arguments
        if isinstance(arguments, str):
            stripped = arguments.strip()
            if not stripped:
                return {}
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError:
                raise ToolValidationError(
                    f"Arguments JSON for '{tool_name}' could not be parsed.",
                    code="invalid_json",
                    tool_name=tool_name,
                ) from None
            if not isinstance(decoded, Mapping):
                raise ToolValidationError(
                    f"Arguments JSON for '{tool_name}' must decode to an object.",
                    tool_name=tool_name,
                )
            return decoded
        raise ToolValidationError(
            f"Arguments for '{tool_name}' must be a mapping, JSON string, or None.",
            tool_name=tool_name,
        )

    def _require_payment_client(self, tool_name: str) -> PaymosClientLike:
        if self._payment_client is None:
            raise ToolPermissionError(
                f"Tool '{tool_name}' requires a Payment API client ('pk_*').",
                code="payment_key_required",
                tool_name=tool_name,
            )
        return self._payment_client

    def _require_payout_client(self, tool_name: str) -> PaymosClientLike:
        if self._payout_client is None:
            raise ToolPermissionError(
                f"Tool '{tool_name}' requires a Payout API client ('rk_*').",
                code="payout_key_required",
                tool_name=tool_name,
            )
        return self._payout_client

    def _dispatch(self, tool_name: str, args: dict[str, Any]) -> Any:
        if tool_name == "get_server_time":
            shared_client = self._payment_client if self._payment_client is not None else self._payout_client
            assert shared_client is not None
            return shared_client.system.time()

        if tool_name == "create_invoice":
            return self._require_payment_client(tool_name).invoices.create(**args)
        if tool_name == "get_invoice":
            return self._require_payment_client(tool_name).invoices.get(args["invoice_id"])
        if tool_name == "list_invoices":
            return self._require_payment_client(tool_name).invoices.list(**args)
        if tool_name == "confirm_invoice_payment":
            return self._require_payment_client(tool_name).invoices.confirm_payment(
                args["invoice_id"],
                args["currency"],
                args["network"],
            )
        if tool_name == "cancel_invoice":
            return self._require_payment_client(tool_name).invoices.cancel(
                args["invoice_id"],
                args["reason"],
            )

        if tool_name == "create_payment_channel":
            return self._require_payment_client(tool_name).payment_channels.create(
                project_id=args["project_id"],
                external_id=args["external_id"],
            )
        if tool_name == "get_payment_channel":
            return self._require_payment_client(tool_name).payment_channels.get(args["payment_channel_id"])
        if tool_name == "list_payment_channels":
            return self._require_payment_client(tool_name).payment_channels.list(**args)
        if tool_name == "block_payment_channel":
            return self._require_payment_client(tool_name).payment_channels.block(args["payment_channel_id"])
        if tool_name == "unblock_payment_channel":
            return self._require_payment_client(tool_name).payment_channels.unblock(args["payment_channel_id"])

        if tool_name == "get_payment_channel_deposit":
            return self._require_payment_client(tool_name).payment_channel_deposits.get(args["deposit_id"])
        if tool_name == "read_payment_channel_deposits":
            return self._require_payment_client(tool_name).payment_channel_deposits.read(**args)

        if tool_name == "create_refund":
            return self._require_payment_client(tool_name).refunds.create(
                invoice_id=args["invoice_id"],
                mode=args["mode"],
                external_order_id=args["external_order_id"],
            )
        if tool_name == "get_refund":
            return self._require_payment_client(tool_name).refunds.get(args["refund_id"])
        if tool_name == "list_refunds":
            return self._require_payment_client(tool_name).refunds.list(**args)

        if tool_name == "get_balances":
            return self._require_payout_client(tool_name).balances.get()
        if tool_name == "create_withdrawal":
            return self._require_payout_client(tool_name).withdrawals.create(
                destination_address=args["destination_address"],
                network=args["network"],
                currency=args["currency"],
                amount=args["amount"],
                external_order_id=args["external_order_id"],
            )
        if tool_name == "get_withdrawal":
            return self._require_payout_client(tool_name).withdrawals.get(args["withdrawal_id"])
        if tool_name == "list_withdrawals":
            return self._require_payout_client(tool_name).withdrawals.list(**args)
        if tool_name == "cancel_withdrawal":
            return self._require_payout_client(tool_name).withdrawals.cancel(
                args["withdrawal_id"],
                args["reason"],
            )

        if tool_name == "simulate_invoice_payment":
            return self._require_payment_client(tool_name).invoices.simulate_payment(
                args["invoice_id"],
                args["stage"],
            )
        if tool_name == "simulate_payment_channel_deposit":
            deposit_kwargs: dict[str, Any] = {
                "amount": args["amount"],
                "currency": args["currency"],
                "network": args["network"],
            }
            if "stage" in args and args["stage"] is not None:
                deposit_kwargs["stage"] = args["stage"]
            return self._require_payment_client(tool_name).payment_channels.simulate_deposit(
                args["payment_channel_id"],
                **deposit_kwargs,
            )
        if tool_name == "simulate_refund":
            return self._require_payment_client(tool_name).refunds.simulate(
                args["refund_id"],
                args["status"],
            )
        if tool_name == "simulate_withdrawal_completion":
            return self._require_payout_client(tool_name).withdrawals.simulate_completion(args["withdrawal_id"])

        raise ToolValidationError(
            f"Unknown Paymos tool: '{tool_name}'.",
            code="unknown_tool",
            tool_name=tool_name,
        )
