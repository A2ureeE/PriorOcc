"""Future-to-present derivative control on identical paired RGB trials."""
from tools.eval import source_credit as credit, train_camera_mini as train


ARMS = dict(stop=3,guard=3,project=3)
SOURCES = (credit,)


class Student(train.ar.core.CameraStudentCore):
    def configure(self,arm,seed):
        if arm not in ARMS:
            raise ValueError('Incorrect temporal protocol')
        self.policy = arm

    def _training_votes(self,current,previous,maps,ids,targets):
        return credit.selected(self.policy,current,previous,maps,ids,targets.gt,targets.mask)
