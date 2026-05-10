import torch
from torch import nn

input = torch.tensor([[1,-0.5],
                      [-1,3]])
input = torch.reshape(input,(-1,1,2,2))
print(input)

class Model(nn.Module):
    def __init__(self):
        super(Model,self).__init__()
        self.relu1 = nn.ReLU(inplace=False)#inplace是改不改变原始数据

    def forward(self,input):
        output = self.relu1(input)
        return output

model = Model()
output = model(input)
print(output)
