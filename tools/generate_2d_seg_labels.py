#!/usr/bin/env python3
"""
生成 2D 语义伪标签的脚本（基于 SegFormer）

说明：
- 使用 HuggingFace 的 SegFormer 预训练模型（Cityscapes）对 nuScenes 图像做语义分割
- 将 Cityscapes 类别映射到 nuScenes 17 类集合
- 输出为单通道 PNG（uint8），像素值为类别索引，255 表示 ignore

用法示例：
    python tools/generate_2d_seg_labels.py \
        --data-root data/nuscenes \
        --output-dir data/nuscenes/seg_2d_labels \
        --split trainval \
        --device cuda:0 \
        --batch-size 16 \
        --num-workers 8

中文注释已添加以便理解每一步。
"""
import os
import os.path as osp
import argparse
import pickle
from tqdm import tqdm
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading


# Cityscapes -> nuScenes 类别映射（近似映射）
# 源类别索引来自 Cityscapes (0-18)，目标为 nuScenes 0-16，255 忽略
CITYSCAPES_TO_NUSCENES = {
    0: 11,    # road -> driveable_surface
    1: 13,    # sidewalk -> sidewalk
    2: 15,    # building -> manmade
    3: 15,    # wall -> manmade
    4: 1,     # fence -> barrier
    5: 15,    # pole -> manmade
    6: 255,   # traffic light has no cone correspondence
    7: 255,   # traffic sign has no cone correspondence
    8: 16,    # vegetation -> vegetation
    9: 14,    # terrain -> terrain
    10: 255,  # sky -> ignore
    11: 7,    # person -> pedestrian
    12: 7,    # rider -> pedestrian
    13: 4,    # car -> car
    14: 10,   # truck -> truck
    15: 3,    # bus -> bus
    16: 255,  # rail vehicles are not road trailers
    17: 6,    # motorcycle -> motorcycle
    18: 2,    # bicycle -> bicycle
}


def parse_args():
    parser = argparse.ArgumentParser(description='Generate 2D semantic pseudo labels')
    parser.add_argument('--data-root', type=str, default='data/nuscenes',
                        help='nuScenes data root')
    parser.add_argument('--output-dir', type=str, default='data/nuscenes/seg_2d_labels',
                        help='Output directory for 2D labels')
    parser.add_argument('--split', type=str, default='trainval',
                        choices=['train', 'val', 'trainval'],
                        help='Data split to process')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device for inference (cuda:0 or cpu)')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                        help='Skip already generated labels')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for inference (4090 can use 16-32)')
    parser.add_argument('--num-workers', type=int, default=8,
                        help='Number of workers for data loading')
    return parser.parse_args()


def build_segformer(device='cuda:0'):
    """尝试构建 SegFormer 模型；若依赖缺失则抛出错误。

    返回 (model, processor)
    """
    try:
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    except Exception as e:
        raise ImportError('缺少 transformers 库，请先执行: pip install transformers') from e

    model_name = 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024'
    processor = SegformerImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name)

    import torch
    model.to(torch.device(device))
    model.eval()
    return model, processor


def inference_segformer(model, processor, image_path, device='cuda:0'):
    """对单张图像进行分割推理，返回 Cityscapes 类别预测 (H, W)"""
    from PIL import Image
    import torch

    image = Image.open(image_path).convert('RGB')
    W, H = image.size

    inputs = processor(images=image, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits  # (1, num_classes, h, w)
    pred = logits.argmax(dim=1).cpu().numpy()[0].astype(np.uint8)

    # Resize 回原始尺寸
    pred = cv2.resize(pred, (W, H), interpolation=cv2.INTER_NEAREST)
    return pred


def inference_segformer_batch(model, processor, image_paths, device='cuda:0'):
    """批量推理多张图像，返回 list of (H, W) predictions"""
    from PIL import Image
    import torch

    images = []
    sizes = []
    for path in image_paths:
        img = Image.open(path).convert('RGB')
        sizes.append(img.size)  # (W, H)
        images.append(img)

    # 批量处理，pin_memory 加速传输
    inputs = processor(images=images, return_tensors='pt', padding=True)
    inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits  # (B, num_classes, h, w)
    preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

    # Resize 回各自原始尺寸
    results = []
    for i, (W, H) in enumerate(sizes):
        pred = cv2.resize(preds[i], (W, H), interpolation=cv2.INTER_NEAREST)
        results.append(pred)
    return results


def map_cityscapes_to_nuscenes(pred):
    """将 Cityscapes 的预测映射到 nuScenes 类别集合"""
    mapped = np.full_like(pred, 255, dtype=np.uint8)
    for src, tgt in CITYSCAPES_TO_NUSCENES.items():
        mapped[pred == src] = tgt
    return mapped


def collect_image_list_from_info(data_root, split):
    """从 bevdetv2 info 文件中收集需要处理的图像路径"""
    splits = ['train', 'val'] if split == 'trainval' else [split]
    image_list = []
    cam_names = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
                 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

    for sp in splits:
        info_path = osp.join(data_root, f'bevdetv2-nuscenes_infos_{sp}.pkl')
        if not osp.exists(info_path):
            print(f'[Warning] info file not found: {info_path}')
            continue
        with open(info_path, 'rb') as f:
            data = pickle.load(f)
        infos = data.get('infos', data)
        for info in infos:
            for cam in cam_names:
                cam_info = info['cams'][cam]
                img_path = cam_info['data_path']
                image_list.append(img_path)

    return image_list


def collect_image_list_from_folder(data_root):
    """备选：从 samples 文件夹直接读取图片列表"""
    samples_dir = osp.join(data_root, 'samples')
    if not osp.exists(samples_dir):
        return []
    cam_names = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
                 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    image_list = []
    for cam in cam_names:
        cam_dir = osp.join(samples_dir, cam)
        if not osp.exists(cam_dir):
            continue
        for fname in os.listdir(cam_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_list.append(osp.join(cam_dir, fname))
    return image_list


def main():
    args = parse_args()

    print('开始 2D 语义伪标签生成')
    print('data root:', args.data_root)
    print('output dir:', args.output_dir)
    print('batch size:', args.batch_size)
    print('num workers:', args.num_workers)

    # 尝试构建模型，若失败提示用户安装依赖
    try:
        model, processor = build_segformer(args.device)
    except Exception as e:
        print('模型构建失败:', e)
        print('请先安装依赖: pip install transformers pillow torch')
        return

    # 收集图像列表
    image_list = collect_image_list_from_info(args.data_root, args.split)
    if len(image_list) == 0:
        print('未找到 info 文件或 info 中无图片，尝试从 samples 文件夹读取')
        image_list = collect_image_list_from_folder(args.data_root)

    if len(image_list) == 0:
        print('未找到任何图像，退出')
        return

    os.makedirs(args.output_dir, exist_ok=True)

    # 预处理：构建 (img_path_full, out_path) 列表，并过滤已存在的
    tasks = []
    skipped = 0
    for img_path in image_list:
        # 规范化路径
        if not osp.isabs(img_path):
            candidate = osp.join(args.data_root, img_path)
            if osp.exists(candidate):
                img_path_full = candidate
            elif osp.exists(osp.join(args.data_root, 'samples', img_path)):
                img_path_full = osp.join(args.data_root, 'samples', img_path)
            else:
                img_path_full = img_path
        else:
            img_path_full = img_path

        # 构建输出路径
        if img_path_full.startswith(args.data_root):
            rel = osp.relpath(img_path_full, args.data_root)
        else:
            rel = osp.basename(img_path_full)
        out_path = osp.join(args.output_dir, rel)
        out_path = out_path.rsplit('.', 1)[0] + '.png'

        if args.skip_existing and osp.exists(out_path):
            skipped += 1
            continue
        tasks.append((img_path_full, out_path))

    print(f'总图片: {len(image_list)}, 待处理: {len(tasks)}, 已跳过: {skipped}')

    if len(tasks) == 0:
        print('所有图片已处理完毕，无需重新生成')
        return

    # 异步预取：CPU 在后台加载图片，GPU 不用等
    from PIL import Image
    
    def load_images_async(paths):
        """多线程并行加载图片"""
        images = [None] * len(paths)
        sizes = [None] * len(paths)
        
        def load_one(idx, path):
            try:
                # 使用 cv2 解码更快（比 PIL 快 2-3x）
                img_bgr = cv2.imread(path)
                if img_bgr is not None:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    from PIL import Image
                    img = Image.fromarray(img_rgb)
                    images[idx] = img
                    sizes[idx] = (img_bgr.shape[1], img_bgr.shape[0])  # (W, H)
                else:
                    images[idx] = None
                    sizes[idx] = None
            except Exception as e:
                images[idx] = None
                sizes[idx] = None
        
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = [executor.submit(load_one, idx, path) for idx, path in enumerate(paths)]
            # 等待所有完成
            for f in futures:
                f.result()
        
        return images, sizes
    
    def inference_with_preloaded(model, processor, images, sizes, device):
        """使用已加载的图片进行推理"""
        import torch
        
        # 过滤掉加载失败的
        valid_indices = [i for i, img in enumerate(images) if img is not None]
        valid_images = [images[i] for i in valid_indices]
        valid_sizes = [sizes[i] for i in valid_indices]
        
        if len(valid_images) == 0:
            return [], valid_indices
        
        inputs = processor(images=valid_images, return_tensors='pt', padding=True)
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        logits = outputs.logits
        preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        
        results = []
        for i, (W, H) in enumerate(valid_sizes):
            pred = cv2.resize(preds[i], (W, H), interpolation=cv2.INTER_NEAREST)
            results.append(pred)
        
        return results, valid_indices

    # 批量处理 + 异步预取
    processed = 0
    failed = 0
    batch_size = args.batch_size

    pbar = tqdm(total=len(tasks), desc='Processing')
    
    # 预取队列：增大到 4，让 CPU 有更多缓冲时间
    prefetch_queue = Queue(maxsize=4)
    
    def prefetch_worker():
        for i in range(0, len(tasks), batch_size):
            batch = tasks[i:i+batch_size]
            img_paths = [t[0] for t in batch]
            out_paths = [t[1] for t in batch]
            images, sizes = load_images_async(img_paths)
            prefetch_queue.put((batch, images, sizes, out_paths))
        prefetch_queue.put(None)  # 结束信号
    
    prefetch_thread = threading.Thread(target=prefetch_worker, daemon=True)
    prefetch_thread.start()
    
    while True:
        item = prefetch_queue.get()
        if item is None:
            break
        
        batch, images, sizes, out_paths = item
        img_paths = [t[0] for t in batch]
        
        try:
            # 确保输出目录存在
            for out_path in out_paths:
                os.makedirs(osp.dirname(out_path), exist_ok=True)

            # 使用预加载的图片推理
            preds, valid_indices = inference_with_preloaded(model, processor, images, sizes, args.device)

            # 保存结果
            for pred_idx, batch_idx in enumerate(valid_indices):
                mapped = map_cityscapes_to_nuscenes(preds[pred_idx])
                cv2.imwrite(out_paths[batch_idx], mapped)
                processed += 1
            
            # 统计加载失败的
            failed += len(batch) - len(valid_indices)

        except Exception as e:
            # 批量失败时，回退到逐张处理
            for img_path, out_path in zip(img_paths, out_paths):
                try:
                    os.makedirs(osp.dirname(out_path), exist_ok=True)
                    pred = inference_segformer(model, processor, img_path, args.device)
                    mapped = map_cityscapes_to_nuscenes(pred)
                    cv2.imwrite(out_path, mapped)
                    processed += 1
                except Exception as e2:
                    failed += 1
                    if failed <= 5:
                        print(f'\n[Error] failed to process {img_path}: {e2}')

        pbar.update(len(batch))

    pbar.close()
    print(f'Done. processed={processed} skipped={skipped} failed={failed}')


if __name__ == '__main__':
    main()
