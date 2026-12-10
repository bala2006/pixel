import copy,json
from pathlib import Path
import pytest
from pixel2.research.parent_quality import validate_parent_quality

@pytest.mark.parametrize("index,step,sha",[
    (2,12062,"f0a379b70b9b2bd3e5573c01b3769d715f8289a9722d5440715204deab693209"),
    (3,12125,"b64d5bf1bc7b1079f160ea39134bafcfc91fc5d1b26ddd012288cf081d37932c"),
])
def test_real_v18_archive_envelope(index,step,sha):
    root=Path(__file__).resolve().parents[2]
    event=json.loads((root/"research/pixel2/runs/guarded-foundation/v3/observed-results.json").read_text())["segments"][index]
    payload={k:v for k,v in event.items() if k!="stage"}
    assert payload!=event
    assert validate_parent_quality(payload,event,step,sha)
    for key,value in (("retention_pass",False),("live_exact_replay_pass",False),("natural_retries",1),("step",step+1),("unexpected","not allowed")):
        broken={**payload,key:value}
        with pytest.raises(ValueError):validate_parent_quality(broken,event,step,sha)
    with pytest.raises(ValueError):validate_parent_quality(payload,{**event,"stage":"other"},step,sha)
    with pytest.raises(ValueError):validate_parent_quality(payload,event,step,"bad")
    broken={**payload,"retention_pass":False}
    with pytest.raises(ValueError):validate_parent_quality(broken,{"stage":"live_segment_complete",**broken},step,sha)
