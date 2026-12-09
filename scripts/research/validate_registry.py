"""Validate canonical research IDs and explicit path references."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
    registry=json.loads((ROOT/"research/pixel2/registry.json").read_text())
    assert registry["schema_version"]==1
    ids=[r["id"] for r in registry["runs"]]
    assert len(ids)==len(set(ids)), "Duplicate attempt IDs"
    for row in registry["runs"]:
        assert row["id"] and row["status"]
        e=row.get("evidence","")
        if isinstance(e,str) and e.startswith(("docs/","research/")):
            assert (ROOT/e).exists(), e
    claims=json.loads((ROOT/"research/pixel2/paper/claims.json").read_text())["claims"]
    assert len({r["id"] for r in claims})==len(claims)
    for row in claims:
        if "evidence" in row:assert (ROOT/row["evidence"]).exists(),row["evidence"]
    print("research registry and claim references valid")
if __name__=="__main__":main()
