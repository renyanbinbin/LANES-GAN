import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=str, default="8097")
parser.add_argument("--train", action='store_true')
parser.add_argument("--predict", action='store_true')
# ⭐ 新增：让 script.py 能够识别 --dataroot 参数
parser.add_argument("--dataroot", type=str, default="../test_dataset",
                    help="用于训练或预测的数据集根目录。默认是 ../test_dataset。")
# ⭐ 新增：添加 --which_epoch 参数到 script.py，以便在 predict 模式下也能灵活指定
parser.add_argument("--which_epoch", type=int, default=200,
                    help="指定预测时要加载的模型 epoch 数。")

opt = parser.parse_args()

if opt.train:
    # 注意：这里的 --dataroot 也是硬编码的，如果需要通过命令行控制训练集的 dataroot，
    # 也要像 predict 部分一样修改
    os.system(f"python train.py \
       --dataroot {opt.dataroot if opt.dataroot != '../test_dataset' else '../final_dataset'} \
       --no_dropout \
       --name enlightening \
       --model single \
       --dataset_mode unaligned \
       --which_model_netG sid_unet_resize \
        --which_model_netD no_norm_4 \
        --patchD \
        --patch_vgg \
        --patchD_3 5 \
        --n_layers_D 5 \
        --n_layers_patchD 4 \
       --fineSize 320 \
        --patchSize 32 \
       --skip 1 \
       --batchSize 32 \
        --self_attention \
       --use_norm 1 \
       --use_wgan 0 \
        --use_ragan \
        --hybrid_loss \
        --times_residual \
       --instance_norm 0 \
       --vgg 1 \
        --vgg_choose relu5_1 \
       --gpu_ids 0,1,2 \
       --display_port={opt.port}")

elif opt.predict:
    for i in range(1): # 循环次数似乎是固定的1次，如果不需要循环，可以去掉for
            # ⭐ 修改：使用 f-string 动态插入 opt.dataroot 和 opt.which_epoch
            os.system(f"python predict.py \
               --dataroot {opt.dataroot} \
               --name enlightening \
               --model single \
               --which_direction AtoB \
               --no_dropout \
               --dataset_mode unaligned \
               --which_model_netG sid_unet_resize \
               --skip 1 \
               --use_norm 1 \
               --use_wgan 0 \
                --self_attention \
                --times_residual \
               --instance_norm 0 --resize_or_crop='no'\
               --which_epoch {opt.which_epoch}") # 使用 opt.which_epoch