from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, Optional, TypeVar

from .errors import ToolValidationError
from .tools import KeyScope, PaymosAgentTools, PaymosClientLike, PaymosToolPermissions, PaymosToolSpec

_LangChainBaseToolkit: Any
_LangChainStructuredTool: Any
_PydanticConfigDict: Any
_PydanticField: Any
_pydantic_create_model: Any

try:
    from langchain_core.tools import BaseToolkit as _ImportedBaseToolkit
    from langchain_core.tools import StructuredTool as _ImportedStructuredTool

    _LangChainBaseToolkit = _ImportedBaseToolkit
    _LangChainStructuredTool = _ImportedStructuredTool
except ImportError:  # pragma: no cover - optional extra [langchain]
    _LangChainBaseToolkit = None
    _LangChainStructuredTool = None

try:
    from pydantic import ConfigDict as _ImportedConfigDict
    from pydantic import Field as _ImportedField
    from pydantic import create_model as _imported_create_model

    _PydanticConfigDict = _ImportedConfigDict
    _PydanticField = _ImportedField
    _pydantic_create_model = _imported_create_model
except ImportError:  # pragma: no cover - optional extra [langchain]
    _PydanticConfigDict = None
    _PydanticField = None
    _pydantic_create_model = None

_LIST_FACTORY: Any = list
_LITERAL_FACTORY: Any = Literal
_OPTIONAL_FACTORY: Any = Optional

_ToolT = TypeVar("_ToolT")
ToolBuilder = Callable[[PaymosToolSpec, Callable[..., Any]], _ToolT]

if TYPE_CHECKING:

    class _ToolkitBase:
        pass
else:
    _ToolkitBase = _LangChainBaseToolkit if _LangChainBaseToolkit is not None else object


def _to_pascal_case(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_") if part)


def _normalize_value(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(exclude_none=True)
    legacy_dict = getattr(value, "dict", None)
    if callable(legacy_dict) and not isinstance(value, Mapping):
        return legacy_dict(exclude_none=True)
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_normalize_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _normalize_value(item) for key, item in value.items() if item is not None}
    return value


def _schema_property_to_type(
    prop_schema: Mapping[str, Any],
    *,
    model_prefix: str,
) -> Any:
    prop_type = prop_schema.get("type")
    if prop_type == "string":
        enum_values = prop_schema.get("enum")
        if isinstance(enum_values, list) and enum_values:
            return _LITERAL_FACTORY[tuple(enum_values)]
        return str
    if prop_type == "integer":
        return int
    if prop_type == "boolean":
        return bool
    if prop_type == "array":
        item_schema = prop_schema.get("items")
        if isinstance(item_schema, Mapping):
            item_type = _schema_property_to_type(item_schema, model_prefix=f"{model_prefix}Item")
            return _LIST_FACTORY[item_type]
        return _LIST_FACTORY[Any]
    if prop_type == "object":
        return _build_pydantic_model(model_prefix, prop_schema)
    return Any


def _build_pydantic_model(model_name: str, schema: Mapping[str, Any]) -> Any:
    if _pydantic_create_model is None or _PydanticField is None:
        return None
    properties = schema.get("properties", {})
    required_set = set(schema.get("required", []))
    fields: dict[str, tuple[Any, Any]] = {}
    for prop_name, prop_schema in properties.items():
        if not isinstance(prop_schema, Mapping):
            continue
        py_type = _schema_property_to_type(
            prop_schema,
            model_prefix=f"{model_name}{_to_pascal_case(str(prop_name))}",
        )
        description = prop_schema.get("description")
        if prop_name in required_set:
            fields[str(prop_name)] = (py_type, _PydanticField(..., description=description))
        else:
            fields[str(prop_name)] = (
                _OPTIONAL_FACTORY[py_type],
                _PydanticField(default=None, description=description),
            )
    return _pydantic_create_model(model_name, **fields)


def _resolve_agent_tools(
    *,
    payment_client: PaymosClientLike | None,
    payout_client: PaymosClientLike | None,
    client: PaymosClientLike | None,
    key_scope: KeyScope | None,
    permissions: PaymosToolPermissions | None,
    agent_tools: PaymosAgentTools | None,
) -> PaymosAgentTools:
    if agent_tools is not None:
        if any(item is not None for item in (payment_client, payout_client, client, key_scope, permissions)):
            raise ValueError("Pass either 'agent_tools' or client/permissions arguments, not both.")
        if not isinstance(agent_tools, PaymosAgentTools):
            raise TypeError("'agent_tools' must be a PaymosAgentTools instance.")
        return agent_tools

    return PaymosAgentTools(
        payment_client=payment_client,
        payout_client=payout_client,
        client=client,
        key_scope=key_scope,
        permissions=permissions,
    )


class PaymosToolkit(_ToolkitBase):
    """LangChain-compatible toolkit exposing key-scoped, least-privilege Paymos tools."""

    if not TYPE_CHECKING and _LangChainBaseToolkit is not None and _PydanticConfigDict is not None:
        model_config = _PydanticConfigDict(arbitrary_types_allowed=True)

    agent_tools: PaymosAgentTools

    def __init__(
        self,
        *,
        payment_client: PaymosClientLike | None = None,
        payout_client: PaymosClientLike | None = None,
        client: PaymosClientLike | None = None,
        key_scope: KeyScope | None = None,
        permissions: PaymosToolPermissions | None = None,
        agent_tools: PaymosAgentTools | None = None,
    ) -> None:
        resolved = _resolve_agent_tools(
            payment_client=payment_client,
            payout_client=payout_client,
            client=client,
            key_scope=key_scope,
            permissions=permissions,
            agent_tools=agent_tools,
        )
        if _LangChainBaseToolkit is not None:
            _LangChainBaseToolkit.__init__(self, agent_tools=resolved)
        else:
            self.agent_tools = resolved

    def list_tool_names(self) -> list[str]:
        """Return enabled tool names in canonical catalog order."""
        return self.agent_tools.list_tool_names()

    def get_tools(self, tool_builder: ToolBuilder[Any] | None = None) -> list[Any]:
        """Return LangChain StructuredTool instances or custom tools built via tool_builder."""
        specs = self.agent_tools.get_tool_specs()
        if tool_builder is not None:
            return [tool_builder(spec, self._make_executor(spec.name)) for spec in specs]

        if _LangChainStructuredTool is None:
            raise ImportError(
                "langchain-core is required for PaymosToolkit.get_tools() without a custom tool_builder. "
                "Install it with: pip install 'paymos-langchain[langchain]'"
            )

        tools: list[Any] = []
        for spec in specs:
            args_schema = _build_pydantic_model(f"{_to_pascal_case(spec.name)}Input", spec.parameters)
            tool = _LangChainStructuredTool.from_function(
                func=self._make_langchain_executor(spec.name),
                name=spec.name,
                description=spec.description,
                args_schema=args_schema,
            )
            tools.append(tool)
        return tools

    def _make_executor(self, tool_name: str) -> Callable[..., Any]:
        def _run(arguments: Mapping[str, Any] | None = None, /, **kwargs: Any) -> Any:
            if arguments is not None and kwargs:
                raise ToolValidationError(
                    f"Pass arguments for '{tool_name}' either as a mapping or keyword arguments, not both.",
                    tool_name=tool_name,
                )
            payload: Mapping[str, Any] = arguments if arguments is not None else kwargs
            return self.agent_tools.execute_tool(tool_name, payload)

        _run.__name__ = tool_name
        return _run

    def _make_langchain_executor(self, tool_name: str) -> Callable[..., str]:
        def _run(**kwargs: Any) -> str:
            normalized = {key: _normalize_value(value) for key, value in kwargs.items() if value is not None}
            return self.agent_tools.execute_tool_json(tool_name, normalized)

        _run.__name__ = tool_name
        return _run
