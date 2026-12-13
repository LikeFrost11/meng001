import logging
import numpy as np
import torch
from PIL import Image
from functools import lru_cache
from functools import partial
from itertools import repeat
from multiprocessing import Pool
from os import listdir
from os.path import splitext, isfile, join
from pathlib import Path
from torch.utils.data import Dataset
from tqdm import tqdm


def load_image(filename):
    ext = splitext(filename)[1]
    if ext == '.npy':
        return Image.fromarray(np.load(filename))
    elif ext in ['.pt', '.pth']:
        return Image.fromarray(torch.load(filename).numpy())
    else:
        return Image.open(filename)


def unique_mask_values(idx, mask_dir, mask_suffix):
    mask_file = list(mask_dir.glob(idx + mask_suffix + '.*'))[0]
    mask = np.asarray(load_image(mask_file))
    if mask.ndim == 2:
        return np.unique(mask)
    elif mask.ndim == 3:
        mask = mask.reshape(-1, mask.shape[-1])
        return np.unique(mask, axis=0)
    else:
        raise ValueError(f'Loaded masks should have 2 or 3 dimensions, found {mask.ndim}')


class BasicDataset(Dataset):
    def __init__(self, images_dir: str, mask_dir: str, scale: float = 1.0, mask_suffix: str = ''):
        self.images_dir = Path(images_dir)
        self.mask_dir = Path(mask_dir)
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale
        self.mask_suffix = mask_suffix

        self.ids = [splitext(file)[0] for file in listdir(images_dir) if isfile(join(images_dir, file)) and not file.startswith('.')]
        if not self.ids:
            raise RuntimeError(f'No input file found in {images_dir}, make sure you put your images there')

        logging.info(f'Creating dataset with {len(self.ids)} examples')
        logging.info('Scanning mask files to determine unique values')
        with Pool() as p:
            unique = list(tqdm(
                p.imap(partial(unique_mask_values, mask_dir=self.mask_dir, mask_suffix=self.mask_suffix), self.ids),
                total=len(self.ids)
            ))

        self.mask_values = list(sorted(np.unique(np.concatenate(unique), axis=0).tolist()))
        logging.info(f'Unique mask values: {self.mask_values}')

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def preprocess(mask_values, pil_img, scale, is_mask):
        import numpy as np
        from PIL import Image

        # 统一目标尺寸
        target_size = 224
        target_w, target_h = target_size, target_size

        # 1. 根据 scale 缩放原图，保留原有训练参数的作用
        w, h = pil_img.size
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        pil_img = pil_img.resize(
            (new_w, new_h),
            resample=Image.Resampling.NEAREST
            if is_mask else Image.Resampling.BICUBIC
        )

        # 2. 等比例缩放到不超过 224×224
        w, h = pil_img.size
        ratio = min(target_w / w, target_h / h)

        resized_w = max(1, int(round(w * ratio)))
        resized_h = max(1, int(round(h * ratio)))

        pil_img = pil_img.resize(
            (resized_w, resized_h),
            resample=Image.Resampling.NEAREST
            if is_mask else Image.Resampling.BICUBIC
        )

        img = np.asarray(pil_img)

        # 3. 计算居中填充的位置
        pad_left = (target_w - resized_w) // 2
        pad_top = (target_h - resized_h) // 2
        pad_right = target_w - resized_w - pad_left
        pad_bottom = target_h - resized_h - pad_top

        if is_mask:
            # 4. 将 RGB 颜色标签映射为类别索引
            mask = np.zeros((resized_h, resized_w), dtype=np.int64)

            # 当前的数据集类别映射与我们期望的背景 0、细胞核 1 恰好相反 修改
            # 背景为0，细胞核为1
            color_to_class = {
                (255, 0, 0): 0,  # 红色：背景
                (0, 0, 255): 1  # 蓝色：细胞核
            }

            mask = np.full(
                (img.shape[0], img.shape[1]),
                -1,
                dtype=np.int64
            )

            for color, class_id in color_to_class.items():
                condition = np.all(img == color, axis=-1)
                mask[condition] = class_id

            # 检查是否存在无法识别的像素颜色
            if np.any(mask == -1):
                raise ValueError("Mask中存在未定义的颜色！")

            # 填充区域的类别索引为 0
            mask = np.pad(
                mask,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode='constant',
                constant_values=0
            )

            return mask

        else:
            # 5. 将图像转换为 C×H×W
            if img.ndim == 2:
                img = img[np.newaxis, :, :]
            else:
                img = img.transpose((2, 0, 1))

            # 6. 填充图像，背景填充为白色
            img = np.pad(
                img,
                (
                    (0, 0),
                    (pad_top, pad_bottom),
                    (pad_left, pad_right)
                ),
                mode='constant',
                constant_values=255
            )

            # 7. 归一化到 [0, 1]
            img = img.astype(np.float32)
            if img.max() > 1:
                img = img / 255.0

            return img

    def __getitem__(self, idx):
        name = self.ids[idx]
        mask_file = list(self.mask_dir.glob(name + self.mask_suffix + '.*'))
        img_file = list(self.images_dir.glob(name + '.*'))

        assert len(img_file) == 1, f'Either no image or multiple images found for the ID {name}: {img_file}'
        assert len(mask_file) == 1, f'Either no mask or multiple masks found for the ID {name}: {mask_file}'
        mask = load_image(mask_file[0])
        img = load_image(img_file[0])

        assert img.size == mask.size, \
            f'Image and mask {name} should be the same size, but are {img.size} and {mask.size}'

        img = self.preprocess(self.mask_values, img, self.scale, is_mask=False)
        mask = self.preprocess(self.mask_values, mask, self.scale, is_mask=True)

        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mask.copy()).long().contiguous()
        }


class CarvanaDataset(BasicDataset):
    def __init__(self, images_dir, mask_dir, scale=1):
        super().__init__(images_dir, mask_dir, scale, mask_suffix='-d')
