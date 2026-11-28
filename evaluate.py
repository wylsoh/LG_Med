import argparse
import os

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa
from utils.visualize import save_eval_visuals
import utils.config as config


def get_parser():
    parser = argparse.ArgumentParser(
        description='Language-guide Medical Image Segmentation')
    parser.add_argument('--config',
                        default='./config/training.yaml',
                        type=str,
                        help='config file')
    parser.add_argument('--ckpt',
                        default='./save_model/medseg.ckpt',
                        type=str,
                        help='checkpoint path')
    parser.add_argument('--save_vis',
                        dest='save_vis',
                        action='store_true',
                        help='save prediction masks and GT comparison figures')
    parser.add_argument('--no_save_vis',
                        dest='save_vis',
                        action='store_false',
                        help='disable visualization saving')
    parser.set_defaults(save_vis=True)
    parser.add_argument('--vis_dir',
                        default='./eval_vis',
                        type=str,
                        help='directory to save visualization results')
    parser.add_argument('--vis_num',
                        default=-1,
                        type=int,
                        help='number of samples to visualize (-1 = all)')

    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    cfg.ckpt = args.ckpt
    cfg.save_vis = args.save_vis
    cfg.vis_dir = args.vis_dir
    cfg.vis_num = args.vis_num
    return cfg


def _image_paths(ds, idx, image_size):
    """Resolve original image / GT paths and stem for sample idx."""
    name = ds.image_list[idx]  # e.g. mask_xxx.png
    stem = os.path.splitext(name.replace('mask_', '', 1))[0]
    image_path = os.path.join(ds.root_path, 'Images', name.replace('mask_', '', 1))
    gt_path = os.path.join(ds.root_path, 'GTs', name)
    caption = ds.caption_list[idx] if hasattr(ds, 'caption_list') else None
    return image_path, gt_path, stem, caption, image_size


@torch.no_grad()
def save_visualizations(model, ds, dl, vis_dir, vis_num, image_size, device):
    os.makedirs(vis_dir, exist_ok=True)
    model.eval()
    saved = 0
    sample_idx = 0

    for batch in dl:
        x, y = batch
        # move batch to device (Lightning module may already be on GPU)
        if isinstance(x, (list, tuple)):
            image, text = x
            image = image.to(device)
            text = {k: v.to(device) for k, v in text.items()}
            x = [image, text]
        else:
            x = x.to(device)
        y = y.to(device)

        preds = model(x)
        # preds: B,1,H,W in [0,1]
        pred_bin = (preds > 0.5).float()
        bsz = pred_bin.shape[0]

        for i in range(bsz):
            if vis_num >= 0 and saved >= vis_num:
                print(f'[vis] saved {saved} samples -> {vis_dir}')
                return saved

            image_path, _, stem, caption, size = _image_paths(ds, sample_idx, image_size)
            gt_np = y[i].detach().cpu().numpy()
            pred_np = pred_bin[i].detach().cpu().numpy()

            save_eval_visuals(
                image_path=image_path,
                gt_mask=gt_np,
                pred_mask=pred_np,
                out_dir=vis_dir,
                stem=stem,
                image_size=tuple(size),
                caption=caption,
            )
            saved += 1
            sample_idx += 1

        if vis_num >= 0 and saved >= vis_num:
            break

    print(f'[vis] saved {saved} samples -> {vis_dir}')
    print(f'      preds:        {os.path.join(vis_dir, "preds")}')
    print(f'      comparisons: {os.path.join(vis_dir, "comparisons")}')
    return saved


if __name__ == '__main__':

    args = get_parser()

    # load model
    model = LanGuideMedSegWrapper(args)

    checkpoint = torch.load(args.ckpt, map_location='cpu')["state_dict"]
    model.load_state_dict(checkpoint, strict=True)

    # dataloader
    ds_test = QaTa(csv_path=args.test_csv_path,
                   root_path=args.test_root_path,
                   tokenizer=args.bert_type,
                   image_size=args.image_size,
                   mode='test')
    dl_test = DataLoader(ds_test, batch_size=args.valid_batch_size, shuffle=False, num_workers=8)

    # metrics on test set
    trainer = pl.Trainer(accelerator='gpu', devices=1)
    model.eval()
    trainer.test(model, dl_test)

    # segmentation instance images + GT comparison figures
    if args.save_vis:
        device = next(model.parameters()).device
        if str(device) == 'cpu' and torch.cuda.is_available():
            model = model.cuda()
            device = next(model.parameters()).device
        save_visualizations(
            model=model,
            ds=ds_test,
            dl=dl_test,
            vis_dir=args.vis_dir,
            vis_num=args.vis_num,
            image_size=args.image_size,
            device=device,
        )
