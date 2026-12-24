"""Small translation-only residual update after joint pose estimation."""
import numpy as np
from .subpixel import InlayFit


class TranslationFit(InlayFit):
    def reset(self):
        super().reset()
        self.centers = []

    def update(self,image,row):
        self.correct(image,row)
        if not row['translation_used']:
            self.centers.clear()
            return
        x = np.array(row['pose'])
        center = row['points'][6]
        if len(self.centers)==2:
            delta = 2*self.centers[-1]-self.centers[0]-center
            magnitude = np.linalg.norm(delta)
            if magnitude < 30:
                # Small bounded acceleration penalty. Preserve rotation and depth.
                damping = min(.12,.6/max(magnitude,1e-6))
                pixel_jac = self.project(x,self.keys)[1][-2:,3:5]
                if np.linalg.cond(pixel_jac)<100:
                    x[:2] += np.linalg.solve(pixel_jac,damping*delta)
                    row.update(pose=x.tolist(),points=self.project(x,self.keys)[0][:,0])
        self.centers = self.centers[-1:]+[row['points'][6].copy()]

    def correct(self,image,row):
        row['translation_used'] = False
        if not row['confirmed'] or row['pose'] is None:
            self.reset()
            return
        x = np.array(row['pose'],float)
        valid,J,d,_,_ = self.matches(image,x)
        count = np.bincount(self.ids[valid],minlength=7)
        use = valid & (count[self.ids]>=6)
        if np.count_nonzero(count>=6)<3 or use.sum()<26:
            self.reset()
            return
        J = J[:,3:]
        key,A = self.project(x,self.keys)
        A = A[:,3:6]
        prior = .7*A.T@A + np.diag([.01,.01,.001])
        step = np.zeros(3)
        for _ in range(4):
            weight = use/(1+((J@step-d)/1.8)**2)
            step = np.linalg.solve((J.T*weight)@J+prior,(J.T*weight)@d)
        if np.max(abs(A@step))>3 or abs(step[2])>.035*x[2]:
            self.reset()
            return
        if self.bias is not None:
            prev,old = self.bias
            if np.linalg.norm(x[:3]-prev[:3])<.08*x[2]:
                step = .65*old+.35*step
        self.bias = x.copy(),step
        if np.sum(abs((J@step-d)[use])) < np.sum(abs(d[use])):
            x[:3] += step
            row.update(pose=x.tolist(),points=self.project(x,self.keys)[0][:,0],translation_used=True)
