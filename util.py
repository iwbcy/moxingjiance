import os
import shutil
import glob
#用于把数据集分为标签和数据两个部分
def main():
    # 创建目标文件夹
    os.makedirs("E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/data/label", exist_ok=True)
    os.makedirs("E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/data/volume", exist_ok=True)

    # 初始化计数器
    lable_count = 0
    volume_count = 0

    # 处理所有 Train-part 文件夹
    for i in range(1, 7):
        folder = f"E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/Train-part{i}/Train-part{i}"

        print(f"正在处理文件夹: {folder}")

        # 检查文件夹是否存在
        if not os.path.exists(folder):
            print(f"警告: 文件夹 {folder} 不存在，跳过处理")
            print("------------------------------------")
            continue

        # 处理 segmentation 文件
        seg_files = glob.glob(os.path.join(folder, "segmentation*"))
        for file_path in seg_files:
            if os.path.isfile(file_path):
                shutil.move(file_path, "E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/data/label")
                lable_count += 1

        # 处理 volume 文件
        vol_files = glob.glob(os.path.join(folder, "volume*"))
        for file_path in vol_files:
            if os.path.isfile(file_path):
                shutil.move(file_path, "E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/data/volume")
                volume_count += 1

        print(f"完成处理: {folder}")
        print("------------------------------------")

    # 统计最终文件数量（更准确的方式）
    final_lable_count = len(os.listdir("E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/data/label"))
    final_volume_count = len(os.listdir("E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/data/volume"))

    print("所有文件已分类完成！")
    print(f"lable 文件夹文件数: {final_lable_count}")
    print(f"volume 文件夹文件数: {final_volume_count}")

    # 额外显示移动的文件数量
    print(f"移动的 segmentation 文件数: {lable_count}")
    print(f"移动的 volume 文件数: {volume_count}")

if __name__ == "__main__":
    main()