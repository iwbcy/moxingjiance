import os
import numpy as np
import nibabel as nib
from tqdm import tqdm

volumes_path = 'C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\volume'
labels_path = 'C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\label'
preprocess_path = 'C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\Tumor_preprocess/'

def clip_label(label, category):
    '''针对有多类标签的情况，将category和比category大的类别赋为1,其余的赋为0
    label: 分割的标签
    category: 保留的类别
    '''
    label[label < category] = 0
    label[label >= category] = 1
    return label

def listdir(path):
    '''返回目录下所有的文件，去掉一些常见的特殊目录，并通过相同的字典序保证两个文件名序列一一对应
    path: 目录
    '''
    files=os.listdir(path)
    if ".DS_Store" in files:
        files.remove(".DS_Store")
    if "checkpoint" in files:
        files.remove("checkpoint")
    files.sort()
    return files

volumes = listdir(volumes_path)
labels = listdir(labels_path)
assert len(volumes) == len(labels), '数据和对应的标签数量应相等'

for i in tqdm(range(len(volumes))):
    volf = nib.load(os.path.join(volumes_path, volumes[i])) # 获取文件句柄
    labf = nib.load(os.path.join(labels_path, labels[i]))

    volume = volf.get_fdata() # 读取CT数据和标签
    label = labf.get_fdata()

    volume = np.clip(volume,-1024,1024) # CT强度超过这个范围的基本是噪声，去掉这些数据
    label = clip_label(label, 2) # 标签中包含对肝脏和肿瘤的标注，训练肝脏的时候使用保留标签中的1,训练肿瘤的时候保留2

    volume = volume.astype(np.float16)
    label = label.astype(np.int8)

    for slice_id in range(1, volume.shape[2]-1):
        vol = volume[:, :, slice_id - 1: slice_id + 2] # 取第slice_id片和之前之后的两片CT叠加到一起作为模型的输入
        lab = label[:, :, slice_id]  # 第slice_id片的标签作为模型输出
        if np.sum(lab) <= 32:   # 去掉前景过少的数据
            continue
        lab = lab.reshape([lab.shape[0], lab.shape[1],1])

        vol=np.swapaxes(vol,0,2)
        lab=np.swapaxes(lab,0,2)  # 输入数据使用 CWH 的格式

        data=np.concatenate((vol,lab),axis=0) # 将输入和输出数据存入一个npy
        np.save(preprocess_path+"lits{}-{}.npy".format(volumes[i].rstrip(".nii").lstrip("volume"), slice_id),data )