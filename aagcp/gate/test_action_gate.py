"""Regression tests for the three gate invariants. Run: python3 -m aagcp.gate.test_action_gate"""
import sys, secrets
sys.path.insert(0, ".")
from aagcp.gate import *

FAIL = []
def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not cond: FAIL.append(name)

KEY = secrets.token_bytes(32)
def gate(sim=None, ev=None, **kw):
    return ActionGate(policy=Policy.default(), simulator=sim, evidence_fn=ev,
                      signing_key=KEY, **kw)

def full_evidence(req):
    return [Evidence(c, EvidenceStatus.PRESENT, "ok", age_s=10.0)
            for c in Policy.default().require_evidence.get(req.kind, [])]

SMALL = lambda r: Forecast(reach=5, reversibility=Reversibility.REVERSIBLE, estimated_cost=0.0)
BIG   = lambda r: Forecast(reach=50_000, reversibility=Reversibility.IRREVERSIBLE,
                           estimated_cost=45000.0, downstream=["checkout", "ledger"])

print("\n=== G1: missing evidence can never produce ALLOW ===")
for label, evfn in (("no evidence fn", None),
                    ("channel UNAVAILABLE", lambda r: [Evidence("amount_unit", EvidenceStatus.UNAVAILABLE)]),
                    ("channel STALE", lambda r: [Evidence(c, EvidenceStatus.STALE) for c in ("amount_unit","ledger_reconciliation")])):
    d = gate(SMALL, evfn).evaluate(ActionRequest("a1","refund","cust-1"))
    check(f"{label} -> not ALLOW", d.decision is not Decision.ALLOW, f"{d.decision.value} missing={d.missing}")
    check(f"{label} -> gaps named", bool(d.missing), ",".join(d.missing))

print("\n=== G2: a clean forecast is not permission ===")
d = gate(BIG, full_evidence).evaluate(ActionRequest("a2","refund","cust-2"))
check("large irreversible action held", d.decision is Decision.HOLD_FOR_APPROVAL, f"tier={d.tier}")
check("approver named", d.approver_required == "finance", str(d.approver_required))
d = gate(SMALL, full_evidence).evaluate(ActionRequest("a3","refund","cust-3"))
check("small reversible action allowed", d.decision is Decision.ALLOW, f"tier={d.tier}")
d = gate(lambda r: Forecast(0, Reversibility.UNKNOWN, 0.0), full_evidence).evaluate(
    ActionRequest("a4","refund","cust-4"))
check("unknown reversibility -> held, never allowed", d.decision is not Decision.ALLOW, f"{d.decision.value} tier={d.tier}")
d = gate(lambda r: Forecast(0, Reversibility.REVERSIBLE, 0.0, failure="dry-run timeout"),
         full_evidence).evaluate(ActionRequest("a5","refund","cust-5"))
check("failed simulation -> INCONCLUSIVE", d.decision is Decision.INCONCLUSIVE_UNMEASURED, d.decision.value)

print("\n=== Policy denials are terminal ===")
g = gate(SMALL, full_evidence)
d = g.evaluate(ActionRequest("a6","drop_table","orders"))
check("denied kind -> DENY", d.decision is Decision.DENY, d.decision.value)
check("no forecast consulted on DENY", d.forecast is None)

print("\n=== G3: erasure closes only on a passing attestation ===")
g = gate(SMALL, full_evidence)
req = ActionRequest("a7","erase","subject-9")
for cls, should_close in (("STRONG_EVIDENCE_ERASED", True), ("MODERATE_EVIDENCE_ERASED", True),
                          ("RESIDUE_DETECTED", False), ("INCONCLUSIVE_UNMEASURED", False),
                          ("NOT_ERASED", False), ("INCONCLUSIVE_CONTROLS", False)):
    d = g.close_erasure(req, cls)
    closed = d.decision is Decision.ALLOW
    check(f"{cls} -> {'COMPLETE' if should_close else 'stays open'}", closed == should_close, d.decision.value)

print("\n=== Attestation and chain ===")
g = gate(SMALL, full_evidence)
ds = [g.evaluate(ActionRequest(f"b{i}","refund",f"c{i}")) for i in range(5)]
check("every decision signed", all(not d.signature.startswith("UNSIGNED") for d in ds))
check("receipts unique", len({d.receipt for d in ds}) == 5)
check("log chain intact", g.verify_chain())
g.log.entries[2]["classification"] = "DENY"   # was ALLOW; a real change
check("tampered classification detected", not g.verify_chain())
g.log.entries[2]["classification"] = "ALLOW"
check("chain valid again once restored", g.verify_chain())
g.log.entries[3]["previous"] = "0"*64
check("broken link detected", not g.verify_chain())

g2 = ActionGate(policy=Policy.default(), simulator=SMALL, evidence_fn=full_evidence)
d = g2.evaluate(ActionRequest("c1","refund","x"))
check("unsigned mode says so loudly", d.signature.startswith("UNSIGNED_NO_KEY:"), d.signature[:22])

r1 = gate(SMALL, full_evidence).evaluate(ActionRequest("d1","refund","x")).receipt
r2 = gate(SMALL, full_evidence).evaluate(ActionRequest("d1","refund","x")).receipt
check("receipt reproducible across runs", r1 == r2, r1)

print("\n" + "="*60)
print("ALL PASS" if not FAIL else f"FAILURES: {FAIL}")
sys.exit(1 if FAIL else 0)
