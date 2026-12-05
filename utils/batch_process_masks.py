
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image


# 支持的图片格式
IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp",
    ".tif", ".tiff", ".webp"
}


def process_image(input_path, output_path):
    """保留纯蓝色像素，其余像素全部改为纯红色。"""
    with Image.open(input_path) as image:
        img = np.array(image.convert("RGB"))

    # 找出纯蓝色像素：R=0、G=0、B=255
    blue_mask = (
        (img[:, :, 0] == 0) &
        (img[:, :, 1] == 0) &
        (img[:, :, 2] == 255)
    )

    # 非纯蓝色像素全部改成纯红色
    img[~blue_mask] = [255, 0, 0]

    # 保存处理后的图片
    Image.fromarray(img).save(output_path)

    return int(np.sum(blue_mask)), int(np.sum(~blue_mask))


def main():
    # 创建文件夹选择窗口
    root = tk.Tk()
    root.withdraw()

    # 选择原始图片文件夹
    input_dir = filedialog.askdirectory(
        title="请选择原始图片文件夹"
    )
    if not input_dir:
        root.destroy()
        return

    # 选择输出文件夹
    output_dir = filedialog.askdirectory(
        title="请选择处理结果输出文件夹"
    )
    if not output_dir:
        root.destroy()
        return

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    # 防止将输出文件夹设为输入文件夹本身
    if input_dir.resolve() == output_dir.resolve():
        messagebox.showerror(
            "错误",
            "输出文件夹不能与原始图片文件夹相同！"
        )
        root.destroy()
        return

    # 获取输入文件夹中的图片（不递归子文件夹）
    image_files = [
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not image_files:
        messagebox.showinfo("提示", "所选文件夹中没有找到支持的图片。")
        root.destroy()
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    success_count = 0
    failed_files = []
    total_blue = 0
    total_red = 0

    for image_path in image_files:
        output_path = output_dir / image_path.name

        try:
            blue_count, red_count = process_image(
                image_path, output_path
            )
            total_blue += blue_count
            total_red += red_count
            success_count += 1

            print(
                f"完成：{image_path.name} | "
                f"保留纯蓝：{blue_count} | "
                f"改为红色：{red_count}"
            )

        except Exception as e:
            failed_files.append(f"{image_path.name}: {e}")
            print(f"处理失败：{image_path.name}，原因：{e}")

    # 显示处理结果
    result = (
        f"批量处理完成！\n\n"
        f"图片总数：{len(image_files)}\n"
        f"成功处理：{success_count}\n"
        f"处理失败：{len(failed_files)}\n\n"
        f"保留的纯蓝色像素：{total_blue}\n"
        f"改为红色的像素：{total_red}\n\n"
        f"输出文件夹：\n{output_dir}"
    )

    if failed_files:
        result += "\n\n失败文件：\n" + "\n".join(failed_files[:10])

    messagebox.showinfo("处理结果", result)
    root.destroy()


if __name__ == "__main__":
    # 修改mask为二分类
    main()
