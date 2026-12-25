"""Neuro-symbolic constraint engine.

Explicit validity levels: syntactic / structural / logical / empirical /
scientific. Passing a lower level never implies a higher one. Model-generated
code is never executed here; math is checked by AST whitelist only.
"""
from __future__ import annotations
import ast, math, re
from .util import ValidationError

LEVELS = ("syntactic","structural","logical","empirical","scientific")

_TYPES = {"string":str,"number":(int,float),"integer":int,"boolean":bool,"object":dict,"array":list,"null":type(None)}
def validate_json_schema(instance, schema: dict, path: str = "$") -> list[str]:
    """JSON-Schema subset: type, required, properties, items, enum, minimum,
    maximum, minLength, pattern, additionalProperties."""
    errors = []
    if not isinstance(schema, dict): return errors
    t = schema.get("type")
    if t:
        types = t if isinstance(t, list) else [t]
        ok = False
        for tt in types:
            py = _TYPES.get(tt)
            if py is None: continue
            if tt == "integer" and isinstance(instance, bool): continue
            if tt == "number" and isinstance(instance, bool): continue
            if isinstance(instance, py): ok = True
        if not ok:
            errors.append(f"{path}: expected type {t}, got {type(instance).__name__}")
            return errors
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in enum {schema['enum']}")
    if isinstance(instance, (int,float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]: errors.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]: errors.append(f"{path}: above maximum {schema['maximum']}")
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]: errors.append(f"{path}: shorter than minLength")
        if "pattern" in schema and not re.search(schema["pattern"], instance): errors.append(f"{path}: does not match pattern")
    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance: errors.append(f"{path}: missing required '{req}'")
        props = schema.get("properties", {})
        for k, v in instance.items():
            if k in props: errors += validate_json_schema(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: additional property '{k}' not allowed")
    if isinstance(instance, list) and "items" in schema:
        for i, v in enumerate(instance):
            errors += validate_json_schema(v, schema["items"], f"{path}[{i}]")
    return errors

_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.Call)
_ALLOWED_FUNCS = {"sqrt","abs","log","exp","sin","cos","min","max"}
def validate_math_expression(expr: str) -> list[str]:
    """Syntactic + safety validation; never evaluates arbitrary code."""
    try: tree = ast.parse(expr, mode="eval")
    except SyntaxError as e: return [f"syntax: {e.msg}"]
    errors = []
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            errors.append(f"disallowed construct: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                errors.append("disallowed function call")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            errors.append("disallowed name")
    return errors

def evaluate_math_expression(expr: str, variables: dict | None = None) -> float:
    errors = validate_math_expression(expr)
    if errors: raise ValidationError("; ".join(errors))
    env = {"sqrt":math.sqrt,"abs":abs,"log":math.log,"exp":math.exp,"sin":math.sin,
           "cos":math.cos,"min":min,"max":max}
    env.update(variables or {})
    return float(eval(compile(ast.parse(expr, mode="eval"), "<math>", "eval"), {"__builtins__":{}}, env))

class FiniteStateMachine:
    def __init__(self, states, transitions: dict, initial: str, accepting=()):
        self.states, self.transitions, self.state = set(states), transitions, initial
        self.accepting = set(accepting)
    def step(self, event: str) -> str:
        nxt = self.transitions.get((self.state, event))
        if nxt is None: raise ValidationError(f"no transition from {self.state!r} on {event!r}")
        self.state = nxt; return nxt
    def run(self, events) -> bool:
        for e in events: self.step(e)
        return self.state in self.accepting if self.accepting else True

def check_logical_rules(facts: dict, rules: list[dict]) -> list[str]:
    """Rules: {if: {k: v}, then: {k: v}, message}. Deterministic forward check."""
    violations = []
    for rule in rules:
        cond = rule.get("if", {})
        if all(facts.get(k) == v for k, v in cond.items()):
            for k, v in (rule.get("then") or {}).items():
                if facts.get(k) != v:
                    violations.append(rule.get("message") or f"rule violated: {cond} requires {k}={v!r}")
    return violations

# Tool registry: name -> {schema, roles}. Authorization + schema before execution.
TOOL_REGISTRY = {
 "memory.search": {"roles":["reader","writer","admin"],
   "schema":{"type":"object","required":["query"],"properties":{"query":{"type":"string","minLength":1},"top_k":{"type":"integer","minimum":1,"maximum":100}},"additionalProperties":False}},
 "memory.create": {"roles":["writer","admin"],
   "schema":{"type":"object","required":["domain_id","content"],"properties":{"domain_id":{"type":"string"},"content":{"type":"string","minLength":1}},"additionalProperties":True}},
 "hypergraph.traverse": {"roles":["reader","writer","admin"],
   "schema":{"type":"object","required":["entity_id"],"properties":{"entity_id":{"type":"string"},"max_depth":{"type":"integer","minimum":0,"maximum":6}},"additionalProperties":False}},
}
def validate_tool_call(name: str, arguments: dict, role: str) -> list[str]:
    tool = TOOL_REGISTRY.get(name)
    if not tool: return [f"unknown tool '{name}'"]
    errors = []
    if role not in tool["roles"]: errors.append(f"role '{role}' not authorized for tool '{name}'")
    errors += validate_json_schema(arguments or {}, tool["schema"])
    return errors

def validate_structured_output(output, schema: dict) -> dict:
    errors = validate_json_schema(output, schema)
    return {"valid": not errors, "errors": errors,
            "level_reached": "structural" if not errors else "syntactic",
            "note": "Structural validity does not imply empirical truth or scientific verification."}

def assess_validity(record: dict, domain_errors: list[str]) -> dict:
    status = record.get("epistemic_status","UNKNOWN")
    return {
      "syntactic": bool(record.get("content")),
      "structural": not domain_errors,
      "logical": not domain_errors and status != "CONTRADICTED",
      "empirical": status in ("OBSERVED","VERIFIED"),
      "scientific": status == "VERIFIED" and bool((record.get("provenance") or {})),
    }
