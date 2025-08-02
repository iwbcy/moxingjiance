import os
import numpy as np
import nibabel as nib
from tqdm import tqdm

volumes_path = 'C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\volume'
labels_path = 'C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\label'
preprocess_path = 'C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\preprocess/'

# 确保预处理目录存在
os.makedirs(preprocess_path, exist_ok=True)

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

print(f"开始处理 {len(volumes)} 个CT体积数据...")

# 首先统计需要处理的切片总数，用于显示总体进度
total_slices = 0
for i in range(len(volumes)):
    volf = nib.load(os.path.join(volumes_path, volumes[i]))
    volume = volf.get_fdata()
    total_slices += volume.shape[2] - 2  # 每个体积的切片数 (排除首尾)

print(f"总共需要处理 {total_slices} 个切片")
processed_slices = 0
skipped_slices = 0

# 使用tqdm创建总体进度条
progress_bar = tqdm(total=total_slices, desc="总体进度")

for i in range(len(volumes)):
    print(f"\n处理体积 {i+1}/{len(volumes)}: {volumes[i]}")
    
    volf = nib.load(os.path.join(volumes_path, volumes[i])) # 获取文件句柄
    labf = nib.load(os.path.join(labels_path, labels[i]))

    volume = volf.get_fdata() # 读取CT数据和标签
    label = labf.get_fdata()

    label = clip_label(label, 1) # 标签中包含对肝脏和肿瘤的标注，训练肝脏的时候使用保留标签中的1,训练肿瘤的时候保留2

    volume = volume.astype(np.float16)
    label = label.astype(np.int8)
    
    volume_slices = volume.shape[2] - 2
    volume_progress = tqdm(range(1, volume.shape[2]-1), desc=f"体积 {i+1}", leave=False)
    
    for slice_id in volume_progress:
        # 构建输出文件名
        output_filename = preprocess_path + "lits{}-{}.npy".format(
            volumes[i].rstrip(".nii").lstrip("volume"), slice_id)
        
        # 检查文件是否已存在
        if os.path.exists(output_filename):
            skipped_slices += 1
            progress_bar.update(1)
            continue
            
        vol = volume[:, :, slice_id - 1: slice_id + 2] # 取第slice_id片和之前之后的两片CT叠加到一起作为模型的输入
        lab = label[:, :, slice_id]  # 第slice_id片的标签作为模型输出
        lab = lab.reshape([lab.shape[0], lab.shape[1], 1])

        vol = np.swapaxes(vol, 0, 2)
        lab = np.swapaxes(lab, 0, 2)  # 输入数据使用 CWH 的格式

        data = np.concatenate((vol, lab), axis=0) # 将输入和输出数据存入一个npy
        
        try:
            np.save(output_filename, data)
            processed_slices += 1
        except Exception as e:
            print(f"\n保存文件 {output_filename} 时出错: {e}")
            print("可能是磁盘空间不足，请清理空间后重试")
            exit(1)
            
        progress_bar.update(1)

progress_bar.close()
print(f"\n预处理完成! 处理了 {processed_slices} 个新切片，跳过了 {skipped_slices} 个已存在的切片。")