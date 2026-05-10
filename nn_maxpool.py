
import torchvision


from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms



dataset = torchvision.datasets.CIFAR10("dataset",train = False,transform = transforms.ToTensor(),download = True)
dataloader = DataLoader(dataset,batch_size=64)


class Model(nn.Module):
    def __init__(self):
        super(Model,self).__init__()
        self.maxpool1 = nn.MaxPool2d(kernel_size = 3,ceil_mode = False)

    def forward(self, input):
        output = self.maxpool1(input)
        return output
model = Model()
writer = SummaryWriter("logs_maxpool")
step = 0
for data in dataloader:
    imgs,targets = data
    writer.add_images("input",imgs,step)
    output = model(imgs)
    writer.add_images("output",output,step)
    step += 1
