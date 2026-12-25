"""Versioned domain registry definitions + per-domain validators.

Invalid structured states are rejected before commit to authoritative memory.
Validators return a list of error strings; empty list == valid.
"""
from __future__ import annotations
import ast, re
from .util import EPISTEMIC_STATUSES

def _domain(id_, name, desc, keywords, types, ops, evidence, validation, contradiction,
            temporal, compat, ontology=None, valid_values=None):
    return {
        "domain_id": id_, "name": name, "description": desc, "keywords": keywords,
        "ontology": ontology or {"concepts": types},
        "type_definitions": {t: {"type": "object"} for t in types},
        "valid_values": valid_values or {},
        "permitted_operations": ops,
        "required_evidence": evidence,
        "validation_rules": validation,
        "contradiction_rules": contradiction,
        "temporal_semantics": temporal,
        "cross_domain_compatibility": compat,
        "schema_version": "1.0",
    }

_BASE_OPS = ["create_record","search","traverse","validate"]
SEED_DOMAINS = [
 _domain("formal_mathematics","Formal mathematics","Proofs, equations, symbolic mathematics.",
   ["equation","proof","theorem","integral","derivative","algebra","matrix","vector space","lemma","polynomial","triangle","angle","geometry proof"],
   ["theorem","proof","equation","definition","lemma"],["create_record","search","validate","prove"],
   ["symbolic derivation or cited proof"],["dimensional consistency","symbolic validity","equation validation","proof-state tracking"],
   ["same statement proven and disproven"],"timeless; version by proof state",
   ["formal_logic","physics","computer_science","scientific_research"]),
 _domain("formal_logic","Formal logic","Propositional/predicate logic, inference rules.",
   ["logic","proposition","predicate","syllogism","inference rule","tautology","quantifier","axiom"],
   ["proposition","axiom","inference","model"],_BASE_OPS,
   ["derivation trace"],["well-formed formula","rule application validity"],
   ["P and not-P both asserted"],"timeless",["formal_mathematics","computer_science","causal_reasoning"]),
 _domain("software_engineering","Software engineering","Code, APIs, dependencies, tests, architecture.",
   ["code","function","api","bug","dependency","software","python","test","class","interface","vulnerability","package"],
   ["code_artifact","api_contract","dependency","defect","test_result"],["create_record","search","validate","execute_test"],
   ["test output or code review"],["syntax (ast)","type/interface contracts","dependency compatibility"],
   ["same version both passes and fails same test"],"version-scoped validity",
   ["computer_science","cybersecurity","formal_logic"]),
 _domain("computer_science","Computer science","Algorithms, data structures, systems, complexity.",
   ["algorithm","complexity","data structure","compiler","operating system","network","database","cache","graph traversal","breadth-first","queue","search algorithm"],
   ["algorithm","system","benchmark","complexity_claim"],_BASE_OPS,
   ["benchmark or proof"],["complexity claim requires model of computation"],
   ["conflicting complexity bounds for same model"],"version-scoped",
   ["software_engineering","formal_mathematics","cybersecurity"]),
 _domain("cybersecurity","Cybersecurity","Vulnerabilities, threats, controls, advisories.",
   ["vulnerability","exploit","cve","threat","encryption","authentication","malware","security advisory","attack"],
   ["vulnerability","advisory","control","threat"],["create_record","search","validate","traverse"],
   ["advisory or reproducible PoC reference"],["affected version range required","severity scale declared"],
   ["same CVE both affects and does not affect same version"],"disclosure/patch windows",
   ["software_engineering","computer_science","legal_regulatory"]),
 _domain("physics","Physics","Mechanics, fields, thermodynamics, units and conservation laws.",
   ["force","energy","momentum","velocity","acceleration","quantum","relativity","thermodynamic","mass","photon","pendulum","gravitational","period","acceleration due"],
   ["law","measurement","model","equation"],["create_record","search","validate"],
   ["measurement with units and uncertainty"],["dimensional analysis","unit consistency","conservation flags","boundary conditions"],
   ["measurement contradicts conservation law without explanation"],"validity interval + regime",
   ["formal_mathematics","chemistry","spatial_reasoning","scientific_research"]),
 _domain("chemistry","Chemistry","Reactions, compounds, stoichiometry, materials chemistry.",
   ["reaction","molecule","compound","stoichiometry","catalyst","acid","oxidation","molar"],
   ["reaction","compound","measurement"],_BASE_OPS,
   ["experimental or cited data"],["atom balance","charge balance"],
   ["same reaction both spontaneous and not under same conditions"],"conditions-scoped",
   ["physics","biology","scientific_research"]),
 _domain("biology","Biology","Organisms, genetics, ecology, physiology.",
   ["species","gene","protein","cell","ecosystem","evolution","organism","dna","habitat","photosynthesis","sunlight","plant"],
   ["species","gene","pathway","observation"],_BASE_OPS,
   ["observation or cited study"],["taxonomic consistency"],
   ["conflicting taxonomic placement"],"observation time + population scope",
   ["chemistry","scientific_research","spatial_reasoning"]),
 _domain("temporal_reasoning","Temporal reasoning","Ordering, duration, validity intervals, schedules.",
   ["before","after","duration","schedule","deadline","interval","sequence","timeline","valid from"],
   ["event","interval","ordering"],_BASE_OPS,
   ["timestamped source"],["interval start <= end","ordering acyclicity"],
   ["A before B and B before A"],"primary dimension",["causal_reasoning","general_knowledge","legal_regulatory"]),
 _domain("causal_reasoning","Causal reasoning","Causes, effects, mechanisms, counterfactuals.",
   ["cause","effect","causal","because","leads to","mechanism","counterfactual","intervention"],
   ["causal_claim","mechanism","intervention"],_BASE_OPS,
   ["mechanism or controlled evidence; correlation alone insufficient"],
   ["direction declared","confounders considered"],["cause both produces and prevents same effect under same conditions"],
   "cause precedes effect",["temporal_reasoning","scientific_research","formal_logic"]),
 _domain("spatial_reasoning","Spatial reasoning","Geometry, location, topology, containment.",
   ["location","distance","geometry","spatial","coordinates","region","adjacent","contains"],
   ["place","region","spatial_relation"],_BASE_OPS,
   ["coordinates or survey source"],["coordinate system declared"],
   ["object in two exclusive regions simultaneously"],"as-of timestamp",
   ["physics","biology","general_knowledge"]),
 _domain("legal_regulatory","Legal and regulatory information","Statutes, regulation, jurisdiction, citations. Information only, not legal advice.",
   ["law","statute","regulation","jurisdiction","court","compliance","legal","contract","liability","breach notification","notification deadline","data act"],
   ["statute","regulation","case","guidance"],["create_record","search","validate"],
   ["primary source citation with authority"],["jurisdiction required","temporal applicability","source authority","citation provenance","explicit uncertainty"],
   ["same provision both in force and repealed for same jurisdiction/date"],"effective/repeal dates",
   ["cybersecurity","general_knowledge","temporal_reasoning"]),
 _domain("general_knowledge","General knowledge","Everyday facts not owned by a specialist domain.",
   ["history","geography","culture","general","fact","borough","located"], ["fact","event","entity"],_BASE_OPS,
   ["source citation"],["provenance required for VERIFIED"],
   ["conflicting values for same attribute"],"as-of date",
   ["temporal_reasoning","spatial_reasoning","scientific_research"]),
 _domain("scientific_research","Scientific research","Studies, evidence synthesis, methods, replication.",
   ["study","experiment","hypothesis","evidence","replication","peer review","dataset","methodology","research"],
   ["study","hypothesis","dataset","finding"],_BASE_OPS,
   ["method + data provenance"],["method declared","uncertainty reported"],
   ["replication contradicts original finding"],"publication + data-collection windows",
   ["physics","chemistry","biology","causal_reasoning","formal_mathematics"]),
]
SEED_BY_ID = {d["domain_id"]: d for d in SEED_DOMAINS}

# --- unit dimensional analysis (SI base-dimension exponents) ---
_UNITS = {  # unit -> (L,M,T,I,Theta,N,J) exponents
 "m":(1,0,0,0,0,0,0),"km":(1,0,0,0,0,0,0),"cm":(1,0,0,0,0,0,0),"mm":(1,0,0,0,0,0,0),
 "kg":(0,1,0,0,0,0,0),"g":(0,1,0,0,0,0,0),"s":(0,0,1,0,0,0,0),"ms":(0,0,1,0,0,0,0),
 "min":(0,0,1,0,0,0,0),"h":(0,0,1,0,0,0,0),"a":(0,0,0,1,0,0,0),"k":(0,0,0,0,1,0,0),
 "mol":(0,0,0,0,0,1,0),"cd":(0,0,0,0,0,0,1),
 "n":(1,1,-2,0,0,0,0),"j":(2,1,-2,0,0,0,0),"w":(2,1,-3,0,0,0,0),"pa":(-1,1,-2,0,0,0,0),
 "hz":(0,0,-1,0,0,0,0),"v":(2,1,-3,-1,0,0,0),"ohm":(2,1,-3,-2,0,0,0),
}
def parse_unit(unit: str):
    """Return SI exponent tuple for e.g. 'kg*m/s^2', or None if unknown."""
    if not unit or not isinstance(unit, str): return None
    total = [0]*7
    parts = unit.strip().lower().replace(" ", "").split("/")
    if len(parts) > 2: return None
    for sign, part in [(1, parts[0])] + ([(-1, parts[1])] if len(parts) == 2 else []):
        if part in ("", "1"): continue
        for factor in part.split("*"):
            m = re.fullmatch(r"([a-z]+)(?:\^(-?\d+))?", factor)
            if not m or m.group(1) not in _UNITS: return None
            exp = int(m.group(2) or 1) * sign
            for i in range(7): total[i] += _UNITS[m.group(1)][i] * exp
    return tuple(total)

def _attrs(record): return record.get("attributes") or {}

def validate_record(domain: dict, record: dict) -> list[str]:
    """Domain-specific + generic validation. Returns error list."""
    errors: list[str] = []
    did = domain.get("domain_id","")
    content = record.get("content")
    if not isinstance(content, str) or not content.strip():
        errors.append("content: non-empty string required")
    status = record.get("epistemic_status", "UNKNOWN")
    if status not in EPISTEMIC_STATUSES:
        errors.append(f"epistemic_status: must be one of {EPISTEMIC_STATUSES}")
    conf = record.get("confidence")
    if conf is not None and not (isinstance(conf,(int,float)) and 0.0 <= conf <= 1.0):
        errors.append("confidence: null (uncalibrated) or number in [0,1] required")
    prov = record.get("provenance") or {}
    if status == "VERIFIED" and not (prov.get("source_id") or prov.get("source")):
        errors.append("provenance: VERIFIED records require source provenance")
    vf, vu = record.get("valid_from"), record.get("valid_until")
    if vf and vu and str(vf) > str(vu):
        errors.append("temporal validity: valid_from must be <= valid_until")
    layer = record.get("layer", 3)
    if layer not in range(6):
        errors.append("layer: must be 0..5")
    rtype = record.get("record_type")
    known = set((domain.get("type_definitions") or {}).keys())
    if rtype and known and rtype not in known and rtype not in ("note","claim","observation","inference","document","document_chunk"):
        errors.append(f"record_type: '{rtype}' not in domain type definitions {sorted(known)}")
    a = _attrs(record)

    if did == "formal_mathematics":
        if a.get("equation"):
            eq = str(a["equation"])
            if eq.count("=") != 1: errors.append("equation: exactly one '=' required")
            else:
                for side in eq.split("="):
                    try: ast.parse(side.strip(), mode="eval")
                    except SyntaxError: errors.append(f"equation: side '{side.strip()}' is not a valid symbolic expression")
        if a.get("lhs_unit") and a.get("rhs_unit"):
            if parse_unit(a["lhs_unit"]) is None or parse_unit(a["rhs_unit"]) is None:
                errors.append("dimensional consistency: unknown unit")
            elif parse_unit(a["lhs_unit"]) != parse_unit(a["rhs_unit"]):
                errors.append("dimensional consistency: lhs/rhs units differ")
        ps = a.get("proof_state")
        if ps and ps not in ("assumption","axiom","conjecture","proven","disproven","intermediate"):
            errors.append("proof_state: invalid value")
        if status == "VERIFIED" and ps in ("conjecture","assumption"):
            errors.append("proof-state: conjecture/assumption cannot be VERIFIED")
    elif did == "software_engineering":
        if a.get("code"):
            try: ast.parse(str(a["code"]))
            except SyntaxError as e: errors.append(f"syntax: {e.msg} (line {e.lineno})")
        for dep in a.get("dependencies") or []:
            if not isinstance(dep, dict) or not dep.get("name"):
                errors.append("dependency: each dependency needs a name")
            elif dep.get("version") and not re.fullmatch(r"[0-9][0-9A-Za-z.\-+]*", str(dep["version"])):
                errors.append(f"dependency: invalid version '{dep['version']}'")
        if a.get("interface") and not isinstance(a["interface"], dict):
            errors.append("interface contract: must be an object")
    elif did == "physics":
        if a.get("unit") and parse_unit(str(a["unit"])) is None:
            errors.append(f"unit consistency: unknown unit '{a['unit']}'")
        if a.get("lhs_unit") and a.get("rhs_unit"):
            lu, ru = parse_unit(str(a["lhs_unit"])), parse_unit(str(a["rhs_unit"]))
            if lu is None or ru is None: errors.append("dimensional analysis: unknown unit")
            elif lu != ru: errors.append("dimensional analysis: lhs/rhs dimensions differ")
        if a.get("conservation_violation") and status == "VERIFIED":
            errors.append("conservation: flagged conservation violation cannot be VERIFIED without explanation")
    elif did == "legal_regulatory":
        if not a.get("jurisdiction"): errors.append("jurisdiction: required for legal records")
        if not (a.get("citation") or prov.get("source_id") or prov.get("source")):
            errors.append("citation provenance: required for legal records")
        if a.get("uncertainty") is None and status != "VERIFIED":
            errors.append("explicit uncertainty: required unless VERIFIED with primary source")
    elif did == "causal_reasoning":
        if a.get("direction") and a["direction"] not in ("cause_to_effect","effect_to_cause","bidirectional"):
            errors.append("causal direction: invalid value")
        if status == "VERIFIED" and not a.get("mechanism"):
            errors.append("causal evidence: VERIFIED causal claim requires a mechanism (correlation is insufficient)")
    elif did == "cybersecurity":
        if a.get("cve") and not re.fullmatch(r"CVE-\d{4}-\d{4,}", str(a["cve"]), re.I):
            errors.append("cve: malformed identifier")
        if record.get("record_type") == "vulnerability" and not a.get("affected_versions"):
            errors.append("affected_versions: required for vulnerability records")
    elif did == "chemistry":
        lhs, rhs = a.get("reactants"), a.get("products")
        if isinstance(lhs, dict) and isinstance(rhs, dict) and lhs != rhs:
            errors.append("atom balance: reactant/product atom counts differ")
    elif did == "temporal_reasoning":
        if a.get("starts") and a.get("ends") and str(a["starts"]) > str(a["ends"]):
            errors.append("interval: starts must be <= ends")
    elif did == "spatial_reasoning":
        if a.get("coordinates") and not a.get("coordinate_system"):
            errors.append("coordinate_system: required when coordinates are given")
    return errors

def validate_domain_definition(d: dict) -> list[str]:
    errors = []
    for f in ("domain_id","description"):
        if not d.get(f): errors.append(f"{f}: required")
    if d.get("domain_id") and not re.fullmatch(r"[a-z][a-z0-9_]*", str(d["domain_id"])):
        errors.append("domain_id: lowercase snake_case required")
    return errors
