from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image
writer = SummaryWriter("logs")
image_path = "data/train/ants_image/5650366_e22b7e1065.jpg"
img_PIL = Image.open(image_path)
image_array = np.asarray(img_PIL)
writer.add_image("train",image_array,2,dataformats="HWC")
writer.close()

writer = SummaryWriter("logs")
for i in range(100):
    writer.add_scalar("y_2x",2*i,i)

writer.close()