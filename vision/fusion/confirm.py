"""Causal second confirmation, separate from filtered image coordinates."""
class Confirmation:
    def __init__(self):
        self.streak=0
    def update(self,state):
        if state=='INIT':
            self.streak=1
        elif state in ('TRACK','RECOVER'):
            self.streak+=1
        else:
            self.streak=0
        return self.streak>=2
