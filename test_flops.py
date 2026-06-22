import os
import numpy as np
import argparse
import yaml
import torch
from torch.utils.data import DataLoader, Dataset
from mydataset import ImageToImage2D, JointTransform2D, correct_dims
from pathlib import Path
import SimpleITK
import cv2
from tqdm import tqdm
import SimpleITK as sitk
from network.Model import SFIR
from thop import profile, clever_format
import time
import copy
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

def resize_image_itk(itkimage, newSize, resamplemethod=sitk.sitkNearestNeighbor):
    resampler = sitk.ResampleImageFilter()

    originSize = itkimage.GetSize()
    originSpacing = itkimage.GetSpacing()
    newSize = np.array(newSize, dtype='uint32')
    factor = originSize / newSize
    newSpacing = originSpacing * factor

    resampler.SetReferenceImage(itkimage)
    resampler.SetSize(newSize.tolist())
    resampler.SetOutputSpacing(newSpacing.tolist())
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetInterpolator(resamplemethod)
    itkimgResampled = resampler.Execute(itkimage)
    itkimgResampled.SetOrigin(itkimage.GetOrigin())
    itkimgResampled.SetSpacing(itkimage.GetSpacing())
    itkimgResampled.SetDirection(itkimage.GetDirection())
    return itkimgResampled


class Fetal_dataset(Dataset):
    def __init__(self, list_dir, transform=None):
        self.transform = transform
        images = [SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(i))) for i in list_dir[0]]
        labels = [SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(i))) for i in list_dir[1]]
        self.images = np.array(images)
        self.labels = np.array(labels)

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        image, mask = correct_dims(self.images[idx].transpose((1, 2, 0)), self.labels[idx])
        if self.transform:
            image, mask, low_mask = self.transform(image, mask)
        sample = {
            'image': image,
            'low_res_label': low_mask.unsqueeze(0),
            'label': mask.unsqueeze(0)
        }
        return sample


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='gmanet_psfh', help='model name')
    args = parser.parse_args()
    return args


def main():
    device = torch.device('cuda')

    # =============== 载入配置 ===============
    args = parse_args()
    with open(f'config/{args.name}/config.yml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    print('-' * 20)
    for key in config.keys():
        print(f'{key}: {str(config[key])}')
    print('-' * 20)

    # =============== 创建保存文件夹 ===============
    os.makedirs("./pred", exist_ok=True)
    os.makedirs("./gt", exist_ok=True)

    # =============== 加载模型 ===============
    ckpt = os.listdir(f"/mnt/Disk1/huxinglong/GMANET/GMANET/checkpoints_out/")[-1]
    model = SFIR().cuda()

    ckpt_path = "/mnt/Disk1/huxinglong/GMANET/GMANET/checkpoints_out/epoch_00036_dice_0.36668935.pth"
    model.load_state_dict(torch.load(ckpt_path))
    model.to(device)

    print(f"Loaded model: {ckpt_path}")

    # =============== 计算 FLOPs & Params ===============
    model_for_flops = copy.deepcopy(model).cuda().eval()

    dummy_input = torch.randn(1, 3, 256, 256).cuda()

    flops, params = profile(model_for_flops, inputs=(dummy_input,))
    flops, params = clever_format([flops, params], "%.3f")

    print(f"\n模型 FLOPs: {flops}")
    print(f"模型 Params: {params}\n")

    # 删除 thop hook 的模型，避免影响原模型
    del model_for_flops
    torch.cuda.empty_cache()

    # =============== 加载数据 ===============
    root_path = Path(config['data_dir'])
    image_files = np.array([(root_path / Path("image_mha") / Path(str(i).zfill(5) + '.mha'))
                            for i in range(1, 5102)])
    label_files = np.array([(root_path / Path("label_mha") / Path(str(i).zfill(5) + '.mha'))
                            for i in range(1, 5102)])

    with open(os.path.join(config['data_dir'], 'test.txt'), "r") as file:
        lines = file.readlines()
    test_index = [int(line.strip().split("/")[-1]) - 1 for line in lines]
    print('Test images:', len(test_index))

    # transform
    tf_val = JointTransform2D(
        img_size=256, low_img_size=128, ori_size=256,
        crop=None, p_flip=0.0, color_jitter_params=None, long_mask=True
    )

    db_test = Fetal_dataset(
        transform=tf_val,
        list_dir=(image_files[np.array(test_index)], label_files[np.array(test_index)])
    )
    testloader = DataLoader(
        db_test, batch_size=config['batch_size'], shuffle=False,
        num_workers=config['num_workers'], pin_memory=True
    )

    # =============== 推理统计准备 ===============
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    latency_list = []
    mem_records = []        # ★ 新增：显存记录
    a = 0

    # =============== 推理 ===============
    epoch_start_time = time.time()
    with torch.no_grad():
        model.eval()

        for batch_idx, datapack in tqdm(
                enumerate(testloader), ncols=150, total=len(testloader),
                desc='Testing Progress',
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [elapsed: {elapsed}, remaining: {remaining}]'):

            imgs = datapack['image'].to(dtype=torch.float32, device='cuda')
            masks = datapack['label'].to(dtype=torch.float32, device='cuda')

            # ---- 显存记录：forward 前 ----
            torch.cuda.synchronize()
            mem_before = torch.cuda.memory_allocated()

            # ---- 计时 ----
            start = time.time()
            preds = model(imgs)
            torch.cuda.synchronize()
            end = time.time()

            # ---- 显存记录：forward 后 ----
            mem_after = torch.cuda.memory_allocated()
            mem_records.append(mem_after - mem_before)

            latency_list.append((end - start) / imgs.shape[0])

            # 保存预测结果
            for i in range(preds.shape[0]):
                pred = preds[i].argmax(dim=0).detach().cpu().numpy()
                label = masks[i].squeeze(0).long().detach().cpu().numpy()
                cv2.imwrite(f"./pred/{a + 1}.png", pred)
                cv2.imwrite(f"./gt/{a + 1}.png", label)
                a += 1

    total_time = time.time() - epoch_start_time
    print(f"\n总推理时间: {total_time:.2f} 秒")

    # =============== 显存统计结果 ===============
    avg_latency = sum(latency_list) / len(latency_list)
    fps = 1 / avg_latency

    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
    avg_mem = (sum(mem_records) / len(mem_records)) / (1024 ** 2)    # ★平均显存（MiB）

    print("\n========== 推理统计结果 ==========")
    print(f"单张图像平均推理时间: {avg_latency * 1000:.3f} ms")
    print(f"推理速度（FPS）: {fps:.2f}")
    print(f"峰值显存占用: {peak_mem:.2f} MB")
    print(f"平均显存占用（每次 forward）: {avg_mem:.2f} MB")   # ★ 新增输出
    print("=================================\n")


if __name__ == '__main__':
    main()
