"""Small synthetic CPU example demonstrating the two core model entry points."""
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import tempfile
import torch
import numpy as np
import dgl

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"samnet"))

def main():
    with tempfile.TemporaryDirectory(prefix="samnet-demo-") as work:
        os.environ["SCST_SPLIT_OUT"]=work
        from ablations.SGMPNet_Gate import SGMPNet_G
        from ablations.Baseline import BaselineNet
        torch.manual_seed(42)
        torch.set_num_threads(1)
        n,genes,classes=24,12,3
        xy=torch.rand(n,2)
        x=torch.randn(n,genes)
        y=torch.arange(n)%classes
        # Build an eight-neighbor directed graph with self loops as in the benchmark.
        near=torch.cdist(xy,xy).topk(k=8,largest=False).indices
        g=dgl.add_self_loop(dgl.graph((torch.arange(n).repeat_interleave(8),near.flatten()),num_nodes=n))
        s,t=g.edges()
        relative=xy[t]-xy[s]
        g.edata["geo"]=torch.cat([relative,relative.norm(dim=1,keepdim=True)],dim=1)
        inputs=SimpleNamespace(g1=g,node_feature=x)
        for name,model in (("Baseline",BaselineNet(genes,64,classes,.3)),
                           ("SAMNet",SGMPNet_G(genes,64,classes,4,.3))):
            opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.0001)
            opt.zero_grad()
            output=model(inputs)
            assert output["logits"].shape==(n,classes)
            loss=torch.nn.functional.cross_entropy(output["logits"][:18],y[:18])
            loss.backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                pred=model(inputs)["logits"][18:].argmax(1)
            print(f"{name}: finite loss={loss.item():.4f}, 6 held-out predictions, shape={tuple(pred.shape)}")
        print("Synthetic model smoke test passed.")

if __name__=="__main__":
    main()
