from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

#python的用法 --  tensor数据类型
#通过transforms.ToTensor 去解决两个问题

# 2. 为什么需要Tensor数据类型

#绝对路径 C:\Users\ZKX\PycharmProjects\PythonProject\data\train\ants_image\0013035.jpg
#相对路径 data/train/ants_image/0013035.jpg
img_path = "data/train/ants_image/0013035.jpg"
img = Image.open(img_path)
print(img)

writer = SummaryWriter("logs")

# 1. transforms该如何使用（python)
tensor_trans = transforms.ToTensor()
tensor_img = tensor_trans(img)

writer.add_image("test_1",tensor_img,1)
print(tensor_img)

