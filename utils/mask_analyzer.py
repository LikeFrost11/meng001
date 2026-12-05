
from pathlib import Path
from PIL import Image
import numpy as np


class MaskAnalyzer:
    """按照 RGB 颜色分类统计 Mask 像素"""

    @staticmethod
    def analyze(mask_path):
        mask_path = Path(mask_path)

        if not mask_path.exists():
            raise FileNotFoundError(f"文件不存在：{mask_path}")

        # 统一转换为 RGB，按照 RGB 颜色组合分类
        with Image.open(mask_path) as img:
            print(f"文件路径：{mask_path}")
            print(f"原始图像模式：{img.mode}")
            print(f"图像尺寸：{img.size}")

            mask = np.array(img.convert("RGB"))

        # 将每个像素转换为 RGB 三元组
        pixels = mask.reshape(-1, 3)

        # 统计每一种 RGB 颜色及其出现次数
        colors, counts = np.unique(
            pixels,
            axis=0,
            return_counts=True
        )

        total_pixels = len(pixels)

        print(f"\n像素总数：{total_pixels}")
        print(f"RGB 颜色类别数：{len(colors)}")
        print("\n========== RGB 分类统计 ==========")

        for i, (color, count) in enumerate(
            zip(colors, counts), start=1
        ):
            r, g, b = map(int, color)
            ratio = count / total_pixels * 100

            print(
                f"类别 {i}: "
                f"RGB({r}, {g}, {b}) | "
                f"像素数量: {count} | "
                f"占比: {ratio:.4f}%"
            )

        print("==================================")

        # 返回 RGB 图像、颜色类别、像素数量
        return mask, colors, counts


def change_pixels(input_path, output_path):
    # 读取图片并转换为 RGB
    image = Image.open(input_path).convert("RGB")
    img = np.array(image)

    # 找到纯蓝色像素
    blue_mask = (
        (img[:, :, 0] == 0) &
        (img[:, :, 1] == 0) &
        (img[:, :, 2] == 255)
    )

    # 除纯蓝色外，全部改成纯红色
    img[~blue_mask] = [255, 0, 0]

    # 保存处理结果
    Image.fromarray(img).save(output_path)

    print(f"处理完成：{output_path}")
    print(f"保留的纯蓝色像素数量：{np.sum(blue_mask)}")
    print(f"修改为红色的像素数量：{np.sum(~blue_mask)}")


if __name__ == "__main__":
    input_path = r"D:\devSoft\project\Pytorch-UNet-master\data\masks\148494967-148494986-001-d.bmp"
    output_path = r"D:\devSoft\project\Pytorch-UNet-master\data\001_modified.png"

    change_pixels(input_path, output_path)

# if __name__ == "__main__":
#     mask_path = r"D:\devSoft\project\Pytorch-UNet-master\data\masks\149058170-149058218-004-d.bmp"
#
#     MaskAnalyzer.analyze(mask_path)


