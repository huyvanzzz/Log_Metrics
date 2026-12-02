"""Numerical parity on identical prefixes, with explicit near-tie diagnostics."""
def compare_logits(actual,reference,*,atol=.1,rtol=.01):
    import torch
    actual=actual.detach().float();reference=reference.detach().float()
    if actual.shape!=reference.shape or actual.ndim<1:raise ValueError('logit shape mismatch')
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():raise ValueError('logits must be finite')
    error=(actual-reference).abs();bounds=atol+rtol*reference.abs();bad=error>bounds
    if bad.any():raise ValueError(f'logit parity failed: max_abs={error.max().item():.8g}; outside={bad.sum().item()}')
    a=actual.reshape(-1,actual.shape[-1]);r=reference.reshape_as(a);mismatches=[]
    for i in (a.argmax(-1)!=r.argmax(-1)).nonzero().flatten().tolist():
        ai=int(a[i].argmax());ri=int(r[i].argmax());margin=float(r[i,ri]-r[i,ai]);bound=float(2*atol+rtol*(r[i,ri].abs()+r[i,ai].abs()))
        if margin>bound:raise ValueError('Argmax mismatch beyond near-tie tolerance bounds')
        av,at=a[i].topk(min(2,a.shape[-1]));rv,rt=r[i].topk(min(2,r.shape[-1]))
        mismatches.append(dict(row=i,actual_id=ai,reference_id=ri,reference_margin=float(rv[0]-rv[1]) if len(rv)>1 else None,
                               actual_margin=float(av[0]-av[1]) if len(av)>1 else None,candidate_reference_margin=margin,candidate_tolerance_bound=bound,
                               actual_top_ids=at.tolist(),actual_top_logits=av.tolist(),reference_top_ids=rt.tolist(),reference_top_logits=rv.tolist()))
    return dict(max_absolute_error=float(error.max()),mean_absolute_error=float(error.mean()),outside_tolerance=0,argmax_mismatches=len(mismatches),near_tie_compatible=bool(mismatches),mismatches=mismatches,atol=atol,rtol=rtol)
