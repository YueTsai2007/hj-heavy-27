"""Experimental heatmap and direction-field heads. Input: 256x256 BGR."""
import torch,cv2 as cv,numpy as np,json,argparse
from torch import nn
from pathlib import Path
def model():
    layers=[]
    for i,o,s in [(3,16,2),(16,24,2),(24,32,2),(32,48,1),(48,48,1),(48,48,1)]:
        layers.extend([nn.Conv2d(i,o,3,s,1),nn.BatchNorm2d(o),nn.SiLU()])
    return nn.Sequential(*layers,nn.Conv2d(48,22,1))
class Data(torch.utils.data.Dataset):
    def __init__(self,path,split):
        self.path=Path(path)
        self.rows=[r for r in json.loads((self.path/'labels.json').read_text()) if r['split']==split]
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        im=cv.imread(str(self.path/r['file']))
        q=np.array(r['q'],dtype='f')
        valid=np.array(r['visible'],dtype='f')
        mask=np.zeros((32,32),'f')
        cv.fillConvexPoly(mask,np.int32(q[:6]/8),1)
        return im.transpose(2,0,1).astype('f')/255,q,valid,mask
def grid(device):
    y,x=torch.meshgrid(*[torch.arange(32,device=device)*8+3.5]*2,indexing='ij')
    return torch.stack((x,y),-1).float()
def decode(y,kind='heat'):
    g=grid(y.device).view(-1,2)
    heat=y[:,:7].flatten(2)
    peak=g[heat.argmax(2)]
    local=(g-peak[:,:,None]).norm(dim=-1)<17
    prob=heat.masked_fill(~local,-1e6).softmax(-1)
    p=prob@g
    if kind=='heat':return p
    v=nn.functional.normalize(y[:,7:21].reshape(-1,7,2,1024),dim=2)
    n=torch.stack((-v[:,:,1],v[:,:,0]),-1)
    b=(n*g).sum(-1)
    for _ in range(3):
        w=y[:,21].flatten(1).sigmoid()[:,None]/(1+(((n*p[:,:,None]).sum(-1)-b)/8).square())
        A=n.transpose(-1,-2)*w[:,:,None]
        p=torch.linalg.solve(A@n+torch.eye(2,device=y.device)*.1,(A@b.unsqueeze(-1))+.1*p.unsqueeze(-1)).squeeze(-1)
    return p
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='pilot')
    ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--out',default='refiner.pt')
    a=ap.parse_args()
    torch.manual_seed(26);cv.setNumThreads(1)
    net=model().to(a.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    best=float('inf')
    train,val=[torch.utils.data.DataLoader(Data(a.data,s),a.batch,shuffle=s=='train') for s in ('train','val')]
    g=grid(a.device)
    for e in range(a.epochs):
        net.train()
        for batch in train:
            x,q,vis,m=[z.to(a.device) for z in batch]
            y=net(x)
            diff=q[:,:,None,None]-g
            dist=diff.square().sum(-1)
            target=(-dist.flatten(2)/100).softmax(-1)
            h=-(target*y[:,:7].flatten(2).log_softmax(-1)).sum(-1)
            v=nn.functional.normalize(y[:,7:21].reshape(-1,7,2,32,32),dim=2)
            err=1-(v*nn.functional.normalize(diff,dim=-1).permute(0,1,4,2,3)).sum(2)
            loss=(vis*h).sum()/vis.sum().clamp_min(1)+(err*m[:,None]).sum()/(7*m.sum().clamp_min(1))+nn.functional.binary_cross_entropy_with_logits(y[:,21],m)
            opt.zero_grad();loss.backward();opt.step()
        net.eval(); errors=[[],[]]
        with torch.no_grad():
            for batch in val:
                x,q,vis,_=[z.to(a.device) for z in batch]
                y=net(x)
                for j,k in enumerate(['heat','vote']):errors[j].extend((decode(y,k)-q).norm(dim=-1)[vis.bool()].cpu().tolist())
        med=list(map(np.median,errors))
        print(e,med,flush=True)
        if min(med)<best:
            best=min(med);torch.save(net.state_dict(),a.out)
if __name__=='__main__':main()
