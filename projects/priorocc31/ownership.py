"""Use the learned positive group coefficient as conditional class evidence."""
import torch


def concentrated(posterior,cue,gain,role,reverse=False):
    """Keep occupied role totals, including zeros, and alter only within-role odds."""
    if (cue.shape!=(*posterior.shape[:-1],17) or posterior.size(-1)!=18 or gain.shape!=(3,)
            or role.shape!=(17,3)):
        raise ValueError('Expected foreground evidence and the original three roles')
    x = posterior.float()
    p = x[...,:17]
    correction = cue.float()*(role@gain.clamp_min(0.))
    changed = p*torch.exp(-correction if reverse else correction)
    before,after = p@role,changed@role
    adjusted = changed*((before/after.clamp_min(1.e-30))@role.T)
    return torch.cat([adjusted,x[...,17:]],-1)


def alternatives(raw,shift,cue,gain,role):
    """Remove the unsupported part of a shared reward, preserving negative terms."""
    if (raw.shape[-1]!=18 or cue.shape!=(*raw.shape[:-1],17) or gain.shape!=(3,) or
            shift.shape!=cue.shape or role.shape!=(17,3)):
        raise ValueError('Mismatched geometry and semantic evidence')
    x = raw.float()
    p = x[...,:17].softmax(-1)
    q = cue.float()
    norm = (q.square()@role).sqrt()
    magnitude = norm*gain.clamp_min(0.)
    exact = shift-(magnitude@role.T-q*(role@gain.clamp_min(0.))).clamp_min(0.)
    cosine = ((p*q)@role)/((p.square()@role).sqrt()*norm).clamp_min(1.e-30)
    reliable = shift-(magnitude*(1.-cosine.clamp(0.,1.)))@role.T
    def predict(delta):
        return torch.cat([x[...,:17]+delta,x[...,17:]],-1).softmax(-1)
    return predict(exact),predict(reliable)
