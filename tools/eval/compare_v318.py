"""Does ray-level occupancy evidence still help after refitting both temporal decisions?"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import actual_v318 as run, compare_v317 as prev, rays_v317 as rays


class Support(run.Family):
    root = Path('experiment_reports/v318_fit')
    modes = tuple('class_only' if k == 'aux' else k for k in rays.ray.MODES)
    arms = (*modes,'wrong_aux','wrong_absolute','wrong_ordered','clear','roll')

    def dependencies(self):
        p = Path(prev.__file__)
        return {**rays.files(),str(p):run.digest(p)}

    def stamps(self,fold):
        paths = [rays.ROOT/tag/str(fold)/'record.json' for tag in rays.ray.TASKS]
        return {**super().stamps(fold),**{str(p):run.digest(p) for p in paths}}

    def modules(self,fold,train,hold):
        return {tag:rays.load(tag,fold,train,hold) for tag in rays.ray.TASKS}

    def observe(self,net,frame,visual,extra,check):
        raw,cues = prev.observe(net,frame,visual,extra,check)
        cues['class_only'] = cues.pop('aux')
        return raw,cues


if __name__=='__main__':
    run.main(Support())
