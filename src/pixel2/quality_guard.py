"""Quality gates with ratios in perplexity units, not multiplicative CE."""
import math

def retention_failures(baseline, current, ratios, min_nonempty=10, max_repetition_increase=2):
    """Return explicit failed checks for nested modes; reject missing/nonfinite scores."""
    failures=[]
    if not ratios or any(not math.isfinite(v) or v<1 for v in ratios.values()):
        raise ValueError("Retention ratios must be finite and >=1")
    for mode in ("flash","pro"):
        b=baseline.get(mode,{}); c=current.get(mode,{})
        for domain,ratio in ratios.items():
            try:
                x=float(b["scores"][domain]["ce"]);y=float(c["scores"][domain]["ce"])
                if not all(map(math.isfinite,(x,y))) or min(x,y)<0 or y-x>math.log(ratio)+1e-12:
                    failures.append({"mode":mode,"domain":domain,"reason":"perplexity_retention","baseline_ce":x if math.isfinite(x) else None,"current_ce":y if math.isfinite(y) else None,"max_ppl_ratio":ratio})
            except (TypeError,KeyError,ValueError):
                failures.append({"mode":mode,"domain":domain,"reason":"missing_or_invalid_score"})
        if c.get("n")!=b.get("n") or c.get("nonempty",0)<max(min_nonempty,b.get("nonempty",0)-2):
            failures.append({"mode":mode,"reason":"generation_coverage"})
        if c.get("repetitive",math.inf)>max(4,b.get("repetitive",0)+max_repetition_increase):
            failures.append({"mode":mode,"reason":"generation_repetition"})
    return failures
