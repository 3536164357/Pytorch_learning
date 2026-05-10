import torch
import torchvision
from torch import nn

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

#from model import *
#准备数据集
train_data = torchvision.datasets.CIFAR10(root='dataset',train=True,transform=torchvision.transforms.ToTensor(),download=True)
test_data = torchvision.datasets.CIFAR10(root='dataset',train=False,transform=torchvision.transforms.ToTensor(),download=True)


train_data_size = len(train_data)
test_data_size = len(test_data)
print(f"train_data_size:{train_data_size}, test_data_size:{test_data_size}")

#利用dataloader加载数据集
train_dataloader = DataLoader(train_data,batch_size=64)
test_dataloader = DataLoader(test_data,batch_size=64)

#创建网络模型
class Model(nn.Module):
    def __init__(self):
        super(Model,self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3,32,5,1,2),
            nn.MaxPool2d(2,2),
            nn.Conv2d(32,32,5,1,2),
            nn.MaxPool2d(2,2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2,2),
            nn.Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10), )
    def forward(self,x):
        x = self.model(x)
        return x
model = Model()
model = model.cuda()

#损失函数
loss_fn = nn.CrossEntropyLoss()
loss_fn = loss_fn.cuda()

#优化器
optim = torch.optim.SGD(model.parameters(),lr=0.01)

#设置训练网络的一些参数
#记录训练的次数
total_train_step = 0
#记录的测试的测试
total_test_step = 0
#训练轮数
epochs = 10

#添加tensorboard
writer = SummaryWriter("../logs_train")

for i in range(epochs):
    print(f"epoch:{i}")
    #训练步骤开始
    for data in train_dataloader:
        imgs,targets = data
        imgs = imgs.cuda()
        targets = targets.cuda()
        output= model(imgs)
        loss = loss_fn(output,targets)
        #优化器优化模型
        optim.zero_grad()
        loss.backward()
        optim.step()
        total_train_step += 1
        if total_train_step % 100 == 0:
            print("训练次数:{}，Loss:{}".format(total_train_step,loss.item()))
            writer.add_scalar("train_loss",loss,total_train_step)

    total_test_loss= 0
    total_accuracy = 0
    with torch.no_grad():
        for data in test_dataloader:
            imgs,targets = data
            imgs = imgs.cuda()
            targets = targets.cuda()
            output= model(imgs)
            loss = loss_fn(output,targets)
            total_test_loss += loss.item()
            accuracy = (output.argmax(1) == targets).sum()
            total_accuracy += accuracy.item()
    print("整体测试集上的Loss:{}".format(total_test_loss))
    print("整体测试集上的Accuracy:{}".format(total_accuracy/train_data_size))
    writer.add_scalar("test_loss",total_test_loss,total_test_step)
    writer.add_scalar("test_accuracy",total_accuracy/test_data_size,total_test_step)
    total_test_step += 1

    torch.save(model,"model_{}.pth".format(i))
    #torch.save(model.state_dict(),"model_{}.pth".format(i))
    print('模型已保存')

writer.close()