from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from .errors import ToolValidationError

INVOICE_STATUSES: tuple[str, ...] = (
    "awaiting_client",
    "awaiting_payment",
    "confirming",
    "underpaid_waiting",
    "paid",
    "paid_over",
    "underpaid",
    "expired",
    "cancelled",
)

WITHDRAWAL_STATUSES: tuple[str, ...] = (
    "created",
    "pending_review",
    "signed",
    "cancelling",
    "completed",
    "failed",
    "cancelled",
)

REFUND_MODES: tuple[str, ...] = ("full", "overpayment")

PAYMENT_CHANNEL_STATUSES: tuple[str, ...] = ("active", "blocked", "provisioning")

SIMULATE_INVOICE_STAGES: tuple[str, ...] = (
    "paid",
    "overpaid",
    "underpay",
    "cancel",
    "paid_late",
)

SIMULATE_DEPOSIT_STAGES: tuple[str, ...] = ("confirming", "reorged", "confirmed")

SIMULATE_REFUND_STATUSES: tuple[str, ...] = ("completed", "failed", "cancelled")

_RFC3339_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})[Tt](?P<time>\d{2}:\d{2}:\d{2})"
    r"(?:\.(?P<frac>\d{1,9}))?"
    r"(?P<tz>[Zz]|[+-]\d{2}:\d{2})$"
)


def _object_schema(
    properties: dict[str, dict[str, Any]],
    required: list[str] | None = None,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    return schema


def _non_empty_string(description: str, *, max_length: int | None = None) -> dict[str, Any]:
    prop: dict[str, Any] = {
        "type": "string",
        "minLength": 1,
        "description": description,
    }
    if max_length is not None:
        prop["maxLength"] = max_length
    return prop


def _enum_string(values: tuple[str, ...], description: str) -> dict[str, Any]:
    return {
        "type": "string",
        "enum": list(values),
        "description": description,
    }


def _enum_array(values: tuple[str, ...], description: str) -> dict[str, Any]:
    return {
        "type": "array",
        "minItems": 1,
        "items": {"type": "string", "enum": list(values)},
        "description": description,
    }


def _int_prop(
    description: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> dict[str, Any]:
    prop: dict[str, Any] = {
        "type": "integer",
        "description": description,
    }
    if minimum is not None:
        prop["minimum"] = minimum
    if maximum is not None:
        prop["maximum"] = maximum
    return prop


def _rfc3339_prop(description: str) -> dict[str, Any]:
    return {
        "type": "string",
        "format": "date-time",
        "minLength": 1,
        "description": description,
    }


_PRODUCT_ITEM_SCHEMA: dict[str, Any] = _object_schema(
    properties={
        "title": _non_empty_string("Line item title (up to 200 characters).", max_length=200),
        "quantity": _int_prop("Positive item quantity.", minimum=1, maximum=2_147_483_647),
        "unit_amount": _non_empty_string("Unit price as a decimal string in the invoice currency."),
        "description": {
            "type": "string",
            "maxLength": 2000,
            "description": "Optional plain-text line item description (up to 2000 characters).",
        },
    },
    required=["title", "quantity", "unit_amount"],
)


TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_server_time": _object_schema({}),
    "create_invoice": _object_schema(
        properties={
            "project_id": _non_empty_string("Paymos project ID (e.g. 'prj_...')."),
            "amount": _non_empty_string("Authoritative invoice total as a decimal string (e.g. '25.00')."),
            "currency": _non_empty_string("Invoice currency code (e.g. 'USD', 'USDT', 'USDC', 'XAUT')."),
            "external_order_id": _non_empty_string("Merchant-side idempotent order identifier."),
            "network": _non_empty_string("Optional pre-selected blockchain network rail (e.g. 'TRC20', 'ARBITRUM')."),
            "customer_fee_percent": _int_prop(
                "Optional percentage of the Paymos processing fee passed to the payer (0-100).",
                minimum=0,
                maximum=100,
            ),
            "client_id": _non_empty_string("Optional merchant-side customer identifier."),
            "products": {
                "type": "array",
                "minItems": 1,
                "maxItems": 50,
                "items": _PRODUCT_ITEM_SCHEMA,
                "description": "Optional checkout line items (1 to 50 items).",
            },
        },
        required=["project_id", "amount", "currency", "external_order_id"],
    ),
    "get_invoice": _object_schema(
        properties={
            "invoice_id": _non_empty_string("Paymos invoice ID (e.g. 'inv_...')."),
        },
        required=["invoice_id"],
    ),
    "list_invoices": _object_schema(
        properties={
            "limit": _int_prop("Maximum items per page (1-100).", minimum=1, maximum=100),
            "cursor": _non_empty_string("Pagination cursor from a previous page."),
            "status": _enum_array(INVOICE_STATUSES, "Filter by one or more invoice statuses."),
            "external_order_id": _non_empty_string("Filter by merchant external order ID."),
            "project_id": _non_empty_string("Filter by Paymos project ID."),
            "created_from": _int_prop("Lower bound creation time as Unix timestamp in seconds.", minimum=0),
            "created_to": _int_prop("Upper bound creation time as Unix timestamp in seconds.", minimum=0),
        },
    ),
    "confirm_invoice_payment": _object_schema(
        properties={
            "invoice_id": _non_empty_string("Paymos invoice ID."),
            "currency": _non_empty_string("Selected crypto asset symbol (e.g. 'USDT', 'USDC', 'USD1', 'DAI', 'XAUT')."),
            "network": _non_empty_string("Selected deposit network rail (e.g. 'TRC20', 'ARBITRUM', 'BASE')."),
        },
        required=["invoice_id", "currency", "network"],
    ),
    "cancel_invoice": _object_schema(
        properties={
            "invoice_id": _non_empty_string("Paymos invoice ID to cancel."),
            "reason": _non_empty_string("Non-empty cancellation reason (1-500 characters).", max_length=500),
        },
        required=["invoice_id", "reason"],
    ),
    "create_payment_channel": _object_schema(
        properties={
            "project_id": _non_empty_string("Paymos project ID."),
            "external_id": _non_empty_string("Stable customer identifier used for idempotent channel lookup/creation."),
        },
        required=["project_id", "external_id"],
    ),
    "get_payment_channel": _object_schema(
        properties={
            "payment_channel_id": _non_empty_string("Paymos payment channel ID (e.g. 'pch_...')."),
        },
        required=["payment_channel_id"],
    ),
    "list_payment_channels": _object_schema(
        properties={
            "limit": _int_prop("Maximum items per page (1-100).", minimum=1, maximum=100),
            "cursor": _non_empty_string("Pagination cursor from a previous page."),
            "status": _enum_array(PAYMENT_CHANNEL_STATUSES, "Filter by payment channel status."),
            "external_id": _non_empty_string("Filter by customer external ID."),
            "project_id": _non_empty_string("Filter by Paymos project ID."),
        },
    ),
    "block_payment_channel": _object_schema(
        properties={
            "payment_channel_id": _non_empty_string("Paymos payment channel ID to block."),
        },
        required=["payment_channel_id"],
    ),
    "unblock_payment_channel": _object_schema(
        properties={
            "payment_channel_id": _non_empty_string("Paymos payment channel ID to unblock."),
        },
        required=["payment_channel_id"],
    ),
    "get_payment_channel_deposit": _object_schema(
        properties={
            "deposit_id": _non_empty_string("Paymos payment channel deposit ID (e.g. 'pcd_...')."),
        },
        required=["deposit_id"],
    ),
    "read_payment_channel_deposits": _object_schema(
        properties={
            "limit": _int_prop("Maximum deposits per page (1-100).", minimum=1, maximum=100),
            "cursor": _non_empty_string("Opaque cursor returned by the previous feed read."),
            "project_id": _non_empty_string("Filter by Paymos project ID."),
            "payment_channel_id": _non_empty_string("Filter by Paymos payment channel ID."),
            "confirmed_from": _int_prop(
                "Initial-sync lower bound confirmation time as Unix timestamp in seconds.",
                minimum=0,
            ),
        },
    ),
    "create_refund": _object_schema(
        properties={
            "invoice_id": _non_empty_string("Paymos invoice ID to refund."),
            "mode": _enum_string(REFUND_MODES, "Server-calculated refund mode: 'full' or 'overpayment'."),
            "external_order_id": _non_empty_string("Merchant-side idempotent refund identifier."),
        },
        required=["invoice_id", "mode", "external_order_id"],
    ),
    "get_refund": _object_schema(
        properties={
            "refund_id": _non_empty_string("Paymos refund ID."),
        },
        required=["refund_id"],
    ),
    "list_refunds": _object_schema(
        properties={
            "limit": _int_prop("Maximum items per page (1-100).", minimum=1, maximum=100),
            "cursor": _non_empty_string("Pagination cursor from a previous page."),
            "invoice_id": _non_empty_string("Filter refunds by Paymos invoice ID."),
            "status": _enum_array(WITHDRAWAL_STATUSES, "Filter by one or more refund statuses."),
            "created_from": _rfc3339_prop("Lower bound creation timestamp as an RFC 3339 string."),
            "created_to": _rfc3339_prop("Upper bound creation timestamp as an RFC 3339 string."),
        },
    ),
    "get_balances": _object_schema({}),
    "create_withdrawal": _object_schema(
        properties={
            "destination_address": _non_empty_string("Recipient blockchain wallet address."),
            "network": _non_empty_string(
                "Payout network rail (11 supported payout networks; NEAR and Sui are deposit-only)."
            ),
            "currency": _non_empty_string("Asset symbol to withdraw (e.g. 'USDT', 'USDC', 'USD1', 'DAI', 'XAUT')."),
            "amount": _non_empty_string("Withdrawal amount as a decimal string (e.g. '50.00')."),
            "external_order_id": _non_empty_string("Merchant-side idempotent withdrawal identifier."),
        },
        required=["destination_address", "network", "currency", "amount", "external_order_id"],
    ),
    "get_withdrawal": _object_schema(
        properties={
            "withdrawal_id": _non_empty_string("Paymos withdrawal ID."),
        },
        required=["withdrawal_id"],
    ),
    "list_withdrawals": _object_schema(
        properties={
            "limit": _int_prop("Maximum items per page (1-100).", minimum=1, maximum=100),
            "cursor": _non_empty_string("Pagination cursor from a previous page."),
            "status": _enum_array(WITHDRAWAL_STATUSES, "Filter by one or more withdrawal statuses."),
            "external_order_id": _non_empty_string("Filter by merchant external order ID."),
            "created_from": _int_prop("Lower bound creation time as Unix timestamp in seconds.", minimum=0),
            "created_to": _int_prop("Upper bound creation time as Unix timestamp in seconds.", minimum=0),
        },
    ),
    "cancel_withdrawal": _object_schema(
        properties={
            "withdrawal_id": _non_empty_string("Paymos withdrawal ID to cancel."),
            "reason": _non_empty_string("Non-empty cancellation reason (1-500 characters).", max_length=500),
        },
        required=["withdrawal_id", "reason"],
    ),
    "simulate_invoice_payment": _object_schema(
        properties={
            "invoice_id": _non_empty_string("Sandbox Paymos invoice ID."),
            "stage": _enum_string(
                SIMULATE_INVOICE_STAGES,
                "Target sandbox invoice stage: 'paid', 'overpaid', 'underpay', 'cancel', or 'paid_late'.",
            ),
        },
        required=["invoice_id", "stage"],
    ),
    "simulate_payment_channel_deposit": _object_schema(
        properties={
            "payment_channel_id": _non_empty_string("Sandbox Paymos payment channel ID."),
            "amount": _non_empty_string("Simulated deposit amount as a decimal string."),
            "currency": _non_empty_string("Asset symbol (e.g. 'USDT', 'USDC')."),
            "network": _non_empty_string("Deposit network rail (e.g. 'TRC20', 'ARBITRUM')."),
            "stage": _enum_string(
                SIMULATE_DEPOSIT_STAGES,
                "Optional simulation stage ('confirming', 'reorged', or 'confirmed'); omit for default confirmed.",
            ),
        },
        required=["payment_channel_id", "amount", "currency", "network"],
    ),
    "simulate_refund": _object_schema(
        properties={
            "refund_id": _non_empty_string("Sandbox Paymos refund ID."),
            "status": _enum_string(
                SIMULATE_REFUND_STATUSES,
                "Terminal sandbox refund status: 'completed', 'failed', or 'cancelled'.",
            ),
        },
        required=["refund_id", "status"],
    ),
    "simulate_withdrawal_completion": _object_schema(
        properties={
            "withdrawal_id": _non_empty_string("Sandbox Paymos withdrawal ID."),
        },
        required=["withdrawal_id"],
    ),
}

ALL_TOOL_NAMES: tuple[str, ...] = tuple(TOOL_SCHEMAS.keys())


def get_tool_schema(tool_name: str) -> dict[str, Any]:
    """Return a deep copy of the JSON Schema for a known Paymos tool."""
    schema = TOOL_SCHEMAS.get(tool_name)
    if schema is None:
        raise ToolValidationError(f"Unknown Paymos tool: '{tool_name}'.", code="unknown_tool", tool_name=tool_name)
    return copy.deepcopy(schema)


def _is_valid_rfc3339(value: str) -> bool:
    match = _RFC3339_RE.match(value)
    if match is None:
        return False
    tz = match.group("tz")
    if tz in ("Z", "z"):
        tz_normalized = "+00:00"
    else:
        tz_hours = int(tz[1:3])
        tz_minutes = int(tz[4:6])
        if tz_hours > 23 or tz_minutes > 59:
            return False
        tz_normalized = tz
    frac = match.group("frac")
    frac_normalized = f".{frac[:6].ljust(6, '0')}" if frac is not None else ""
    normalized = f"{match.group('date')}T{match.group('time')}{frac_normalized}{tz_normalized}"
    try:
        datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return True


def _validate_value(
    value: Any,
    schema: Mapping[str, Any],
    *,
    tool_name: str,
    path: str,
) -> Any:
    expected_type = schema.get("type")

    if expected_type == "string":
        if not isinstance(value, str):
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be a string.",
                tool_name=tool_name,
            )
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and min_length >= 1 and (len(value) < min_length or not value.strip()):
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be a non-empty string.",
                tool_name=tool_name,
            )
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and len(value) > max_length:
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must not exceed {max_length} characters.",
                tool_name=tool_name,
            )
        enum_values = schema.get("enum")
        if isinstance(enum_values, list) and value not in enum_values:
            allowed = ", ".join(repr(item) for item in enum_values)
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be one of: {allowed}.",
                tool_name=tool_name,
            )
        if schema.get("format") == "date-time" and not _is_valid_rfc3339(value):
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be a valid RFC 3339 timestamp.",
                tool_name=tool_name,
            )
        return value

    if expected_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be an integer.",
                tool_name=tool_name,
            )
        minimum = schema.get("minimum")
        if isinstance(minimum, int) and value < minimum:
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be >= {minimum}.",
                tool_name=tool_name,
            )
        maximum = schema.get("maximum")
        if isinstance(maximum, int) and value > maximum:
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be <= {maximum}.",
                tool_name=tool_name,
            )
        return value

    if expected_type == "array":
        if not isinstance(value, (list, tuple)):
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must be a list.",
                tool_name=tool_name,
            )
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must contain at least {min_items} item(s).",
                tool_name=tool_name,
            )
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and len(value) > max_items:
            raise ToolValidationError(
                f"Argument '{path}' for '{tool_name}' must contain at most {max_items} item(s).",
                tool_name=tool_name,
            )
        item_schema = schema.get("items")
        if not isinstance(item_schema, Mapping):
            return list(value)
        return [
            _validate_value(item, item_schema, tool_name=tool_name, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]

    if expected_type == "object":
        return _validate_object(value, schema, tool_name=tool_name, prefix=path)

    return value


def _validate_object(
    value: Any,
    schema: Mapping[str, Any],
    *,
    tool_name: str,
    prefix: str = "",
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        target = f"'{prefix}'" if prefix else "arguments"
        raise ToolValidationError(
            f"Expected an object/mapping for {target} in '{tool_name}'.",
            tool_name=tool_name,
        )

    properties = schema.get("properties", {})
    required_fields = schema.get("required", [])
    additional_properties = schema.get("additionalProperties", True)

    if additional_properties is False:
        unknown = sorted(str(key) for key in value if key not in properties)
        if unknown:
            joined = ", ".join(unknown)
            raise ToolValidationError(
                f"Unexpected argument(s) for '{tool_name}': {joined}.",
                tool_name=tool_name,
            )

    for req_key in required_fields:
        if req_key not in value or value[req_key] is None:
            field_path = f"{prefix}.{req_key}" if prefix else str(req_key)
            raise ToolValidationError(
                f"Missing required argument '{field_path}' for '{tool_name}'.",
                tool_name=tool_name,
            )

    validated: dict[str, Any] = {}
    for key, raw_val in value.items():
        if raw_val is None:
            continue
        prop_schema = properties.get(key)
        field_path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(prop_schema, Mapping):
            validated[str(key)] = _validate_value(raw_val, prop_schema, tool_name=tool_name, path=field_path)
        else:
            validated[str(key)] = raw_val

    return validated


def validate_arguments(tool_name: str, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize arguments for a Paymos tool against Contract 1 schemas."""
    schema = TOOL_SCHEMAS.get(tool_name)
    if schema is None:
        raise ToolValidationError(
            f"Unknown Paymos tool: '{tool_name}'.",
            code="unknown_tool",
            tool_name=tool_name,
        )
    raw = {} if arguments is None else arguments
    return _validate_object(raw, schema, tool_name=tool_name)
