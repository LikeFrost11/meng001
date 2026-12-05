import matplotlib.pyplot as plt


def plot_img_and_mask(img, mask):
    classes = mask.max() + 1
    fig, ax = plt.subplots(1, classes + 1)
    ax[0].set_title('Input image')
    ax[0].imshow(img)
    for i in range(classes):
        ax[i + 1].set_title(f'Mask (class {i + 1})')
        ax[i + 1].imshow(mask == i)
    plt.xticks([]), plt.yticks([])
    plt.show()


import os
import shutil

def copy_files_by_name(src_dir, dst_d_dir, dst_other_dir):
    # 创建目标文件夹
    os.makedirs(dst_d_dir, exist_ok=True)
    os.makedirs(dst_other_dir, exist_ok=True)

    # 递归遍历源文件夹
    for root, dirs, files in os.walk(src_dir):
        for file in files:
            # 获取文件完整路径
            src_path = os.path.join(root, file)

            # 判断文件名是否包含 -d
            if "-d" in file:
                dst_path = os.path.join(dst_d_dir, file)
            else:
                dst_path = os.path.join(dst_other_dir, file)

            # 复制文件
            shutil.copy2(src_path, dst_path)
            print(f"已复制: {src_path} -> {dst_path}")


# # ===== 配置路径 =====
# src_dir = r"D:\devSoft\dataset\Herlev"
# dst_d_dir = r"D:\result\d_files"
# dst_other_dir = r"D:\result\other_files"
#
# # 执行复制
# copy_files_by_name(src_dir, dst_d_dir, dst_other_dir)
#
# print("文件复制完成！")

