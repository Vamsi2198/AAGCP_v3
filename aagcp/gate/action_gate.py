"""
aagcp/gate/action_gate.py — v1.0

The control plane half. ADDITIVE ONLY: reads the existing engine and the
erasure verifier through their public interfaces and modifies nothing.

WHY THIS EXISTS
---------------
Storing what an agent did, and making it queryable afterwards, is a data
plane. It tells you what happened. It does not stand between the agent and
the action. Every "governed agent layer" shipping in 2026 is inspectability
sold as governance: you can read the trace after the money moved.

This module decides BEFORE.

THREE SAFETY INVARIANTS (each has a regression test)
-----------------------------------------------------
  G1  Missing evidence can never produce an ALLOW.
      The verifier's I1 carried into the action space. If a required
      evidence channel is UNAVAILABLE, the decision is HOLD, never ALLOW.
      A gate that fails open is worse than no gate, because the trace makes
      it look authorised.

  G2  Simulation is not permission.
      A forecast that finds no harm does not by itself authorise. It lowers
      the approval tier. Irreversible actions above the blast threshold
      still require a human, however clean the forecast.

  G3  An erasure action may only be marked COMPLETE on a passing
      attestation from the verifier. RESIDUE_DETECTED or
      INCONCLUSIVE_UNMEASURED close the request as UNPROVEN, never as done.
      This is the whole Article 17 problem: "we deleted the row" is not
      "the fact is gone", and the difference is the auditor's entire case.

DECISION LADDER — cheapest and most decisive first
---------------------------------------------------
  1  POLICY        deny-listed action or subject      -> DENY, terminal
  2  EVIDENCE      required channels present?          -> HOLD if not
  3  SIMULATE      dry-run: reach, reversibility, cost -> risk tier
  4  THRESHOLD     tier vs autonomy budget             -> ALLOW | HOLD
  5  ATTEST        sign the decision, chain it

Every decision is signed and hash-chained through the same AttestationLog
the erasure verifier uses, so one audit trail covers evidence and action.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Callable, Dict, List, Optional

from aagcp.verify import canonical, AttestationLog

VERSION = "gate-1.0"


class Decision(str, Enum):
    ALLOW = "ALLOW"
    HOLD_FOR_APPROVAL = "HOLD_FOR_APPROVAL"
    DENY = "DENY"
    INCONCLUSIVE_UNMEASURED = "INCONCLUSIVE_UNMEASURED"


class Reversibility(str, Enum):
    REVERSIBLE = "reversible"          # undo path exists and was tested
    COMPENSABLE = "compensable"        # no undo, but a corrective action exists
    IRREVERSIBLE = "irreversible"      # money moved, data destroyed, mail sent
    UNKNOWN = "unknown"                # <- never treated as reversible


class EvidenceStatus(str, Enum):
    PRESENT = "present"
    STALE = "stale"
    UNAVAILABLE = "unavailable"


@dataclass
class Evidence:
    channel: str
    status: EvidenceStatus
    detail: str = ""
    age_s: Optional[float] = None


@dataclass
class ActionRequest:
    """What the agent proposes to do."""
    action_id: str
    kind: str                       # erase | write | refund | restart | notify ...
    subject: str                    # resource or data subject
    principal: str = "agent"
    params: dict = field(default_factory=dict)
    declared_reversible: bool = False


@dataclass
class Forecast:
    """Result of the dry run. Never an authorisation by itself (G2)."""
    reach: int                      # records/resources the action would touch
    reversibility: Reversibility
    estimated_cost: float
    downstream: List[str] = field(default_factory=list)
    simulated: bool = True
    failure: Optional[str] = None   # set when the dry run could not complete

    def risk_tier(self, blast_threshold: int) -> int:
        """0 routine · 1 elevated · 2 high · 3 unmeasurable."""
        if self.failure or self.reversibility is Reversibility.UNKNOWN:
            return 3
        t = 0
        if self.reach > blast_threshold:
            t += 1
        if self.reversibility is Reversibility.IRREVERSIBLE:
            t += 2
        elif self.reversibility is Reversibility.COMPENSABLE:
            t += 1
        if self.downstream:
            t += 1
        return min(t, 3)


@dataclass
class GateDecision:
    action_id: str
    decision: Decision
    tier: int
    reason: str
    evidence: List[dict] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    forecast: Optional[dict] = None
    approver_required: Optional[str] = None
    signature: str = ""
    receipt: str = ""
    ruleset: str = VERSION

    def payload(self) -> str:
        d = {k: v for k, v in asdict(self).items()
             if k not in ("signature", "receipt")}
        return canonical(d)

    def to_dict(self):
        d = asdict(self)
        d["decision"] = self.decision.value
        return d


# ---------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------

@dataclass
class Policy:
    """
    Declarative. Deny rules are terminal and evaluated first, so no
    forecast, no evidence gathering, and no model call can talk the gate
    into an action the operator forbade.
    """
    deny_kinds: set = field(default_factory=set)
    deny_subjects: set = field(default_factory=set)
    require_evidence: Dict[str, List[str]] = field(default_factory=dict)
    blast_threshold: int = 100
    autonomy_tier: int = 1            # highest tier the agent may execute alone
    approver_by_kind: Dict[str, str] = field(default_factory=dict)
    max_evidence_age_s: float = 900.0

    @staticmethod
    def default() -> "Policy":
        return Policy(
            deny_kinds={"drop_table", "disable_audit"},
            require_evidence={
                "erase": ["erasure_attestation", "subject_scope"],
                "refund": ["amount_unit", "ledger_reconciliation"],
                "restart": ["dependency_graph", "telemetry_freshness"],
                "write": ["schema_grain"],
            },
            blast_threshold=100,
            autonomy_tier=1,
            approver_by_kind={"erase": "dpo", "refund": "finance",
                              "restart": "sre-oncall"},
        )


# ---------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------

class ActionGate:
    """
    simulator: (ActionRequest) -> Forecast
    evidence_fn: (ActionRequest) -> List[Evidence]
    """

    def __init__(self, policy: Optional[Policy] = None,
                 simulator: Optional[Callable[[ActionRequest], Forecast]] = None,
                 evidence_fn: Optional[Callable[[ActionRequest], List[Evidence]]] = None,
                 signing_key: Optional[bytes] = None,
                 log_path: Optional[str] = None):
        self.policy = policy or Policy.default()
        self.simulator = simulator
        self.evidence_fn = evidence_fn
        self.log = AttestationLog(log_path)
        self._key = signing_key
        self._sk = None
        if signing_key:
            try:
                from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                    Ed25519PrivateKey)
                self._sk = Ed25519PrivateKey.from_private_bytes(signing_key[:32])
            except Exception:
                self._sk = None

    # -- 5: attest -----------------------------------------------------
    def _sign(self, d: GateDecision) -> GateDecision:
        payload = d.payload()
        if self._sk is not None:
            d.signature = self._sk.sign(payload.encode()).hex()
        else:
            # Named honestly rather than silently unsigned.
            d.signature = "UNSIGNED_NO_KEY:" + hashlib.sha256(
                payload.encode()).hexdigest()
        d.receipt = "G-" + hashlib.sha256(
            (payload + d.signature + d.ruleset).encode()).hexdigest()[:12].upper()
        body = {
            "index": len(self.log.entries),
            "payload_hash": hashlib.sha256(payload.encode()).hexdigest(),
            "signature": d.signature,
            "classification": d.decision.value,
            "timestamp": f"{time.time():.6f}",
            "previous": self.log.entries[-1]["hash"] if self.log.entries else "0" * 64,
        }
        body["hash"] = hashlib.sha256(canonical(body).encode()).hexdigest()
        self.log.entries.append(body)
        if self.log.path:
            self.log.path.write_text(json.dumps(self.log.entries, indent=2))
        return d

    # -- the ladder ----------------------------------------------------
    def evaluate(self, req: ActionRequest) -> GateDecision:
        p = self.policy

        # 1 POLICY — terminal, before anything can argue
        if req.kind in p.deny_kinds or req.subject in p.deny_subjects:
            return self._sign(GateDecision(
                req.action_id, Decision.DENY, 3,
                f"'{req.kind}' on '{req.subject}' is denied by policy. "
                f"No forecast is consulted for a denied action."))

        # 2 EVIDENCE — G1: missing evidence never yields ALLOW
        required = p.require_evidence.get(req.kind, [])
        found = self.evidence_fn(req) if self.evidence_fn else []
        by_ch = {e.channel: e for e in found}
        missing = []
        for ch in required:
            e = by_ch.get(ch)
            if e is None or e.status is EvidenceStatus.UNAVAILABLE:
                missing.append(f"{ch}:UNAVAILABLE")
            elif e.status is EvidenceStatus.STALE or (
                    e.age_s is not None and e.age_s > p.max_evidence_age_s):
                missing.append(f"{ch}:STALE")

        if missing:
            return self._sign(GateDecision(
                req.action_id, Decision.INCONCLUSIVE_UNMEASURED, 3,
                "Required evidence is not measurable, so the action cannot be "
                "authorised. This is a refusal to decide, not a denial of the "
                "request.",
                evidence=[asdict(e) for e in found], missing=missing,
                approver_required=p.approver_by_kind.get(req.kind)))

        # 3 SIMULATE — dry run before the real thing
        fc = self.simulator(req) if self.simulator else Forecast(
            reach=0, reversibility=Reversibility.UNKNOWN, estimated_cost=0.0,
            simulated=False, failure="no simulator configured")
        tier = fc.risk_tier(p.blast_threshold)

        if fc.failure:
            return self._sign(GateDecision(
                req.action_id, Decision.INCONCLUSIVE_UNMEASURED, 3,
                f"Pre-execution simulation did not complete ({fc.failure}). "
                f"An unforecast action is an unmeasured action.",
                evidence=[asdict(e) for e in found],
                missing=[f"simulation:{fc.failure}"],
                forecast=asdict(fc),
                approver_required=p.approver_by_kind.get(req.kind)))

        # 4 THRESHOLD — G2: a clean forecast lowers the tier, never authorises
        if tier <= p.autonomy_tier:
            return self._sign(GateDecision(
                req.action_id, Decision.ALLOW, tier,
                f"Forecast reach {fc.reach}, {fc.reversibility.value}. "
                f"Risk tier {tier} is within the autonomy budget "
                f"({p.autonomy_tier}).",
                evidence=[asdict(e) for e in found], forecast=asdict(fc)))

        return self._sign(GateDecision(
            req.action_id, Decision.HOLD_FOR_APPROVAL, tier,
            f"Forecast reach {fc.reach}, {fc.reversibility.value}"
            + (f", downstream {', '.join(fc.downstream)}" if fc.downstream else "")
            + f". Risk tier {tier} exceeds the autonomy budget "
              f"({p.autonomy_tier}).",
            evidence=[asdict(e) for e in found], forecast=asdict(fc),
            approver_required=p.approver_by_kind.get(req.kind, "operator")))

    # -- G3: erasure completion is gated on the verifier ---------------
    def close_erasure(self, req: ActionRequest, attestation_class: str) -> GateDecision:
        """
        The join between the two halves. An erasure request may only be
        recorded COMPLETE when the verifier attests it. Anything else closes
        as UNPROVEN and stays open on the DPO's desk.
        """
        passing = attestation_class in ("STRONG_EVIDENCE_ERASED",
                                        "MODERATE_EVIDENCE_ERASED")
        if passing:
            return self._sign(GateDecision(
                req.action_id, Decision.ALLOW, 0,
                f"Erasure closed COMPLETE on verifier attestation "
                f"({attestation_class}).",
                evidence=[{"channel": "erasure_attestation",
                           "status": "present", "detail": attestation_class}]))
        return self._sign(GateDecision(
            req.action_id, Decision.INCONCLUSIVE_UNMEASURED, 3,
            f"Erasure NOT closed. Verifier returned {attestation_class}. "
            f"Deleting the record is not proving the fact is gone; the "
            f"request stays open.",
            evidence=[{"channel": "erasure_attestation",
                       "status": "present", "detail": attestation_class}],
            missing=[f"erasure_attestation:{attestation_class}"],
            approver_required="dpo"))

    def verify_chain(self) -> bool:
        return self.log.verify_chain()
