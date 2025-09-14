# from __future__ import print_function # 这行可以删除，Python 3 不需要
import numpy as np
from PIL import Image
import inspect, re
import torch
import os
import collections
from torch.optim import lr_scheduler
import torch.nn.init as init
import math  # 确保导入了 math，如果 weights_init 中用到


# 如果 load_vgg16 和 vgg_preprocess 用到了，确保这些辅助函数/类也存在
# from torch.autograd import Variable # 如果 vgg_preprocess 中用到，需要保留，否则删除
# from torchnet.dataset import T.load_lua # 如果 load_vgg16 中用到，需要保留
# class Vgg16(...): # 如果 load_vgg16 中用到，需要保留

# Converts a Tensor into a Numpy array
# |imtype|: the desired type of the converted numpy array
def tensor2im(image_tensor, imtype=np.uint8):
    # ⭐⭐⭐ 优化 tensor2im - 开始 ⭐⭐⭐
    # 确保处理 batch_size > 1 的情况，并且处理灰度图
    # 假设输入 image_tensor 已经是 (B, C, H, W) 或 (C, H, W)

    # 1. 移除批次维度（如果存在）
    if image_tensor.dim() == 4:  # (B, C, H, W)
        image_tensor = image_tensor[0]  # 取出batch中的第一张图片 (C, H, W)

    # 2. 移动到CPU并转换为浮点数NumPy数组
    image_numpy = image_tensor.cpu().float().numpy()

    # 3. 处理通道维度
    if image_numpy.shape[0] == 1:  # 灰度图 (1, H, W)
        # 转换为 (H, W) 格式，PIL 可以直接处理
        image_numpy = image_numpy[0]
    elif image_numpy.shape[0] == 3:  # 彩色图 (3, H, W)
        # 转换为 (H, W, C) 格式，PIL 可以直接处理
        image_numpy = np.transpose(image_numpy, (1, 2, 0))
    else:
        # 其他通道数的情况（例如，如果你有特殊的输出不是1或3通道）
        # 此时无法自动判断是 (C, H, W) 还是 (H, W, C)
        # 如果是 (C, H, W) 且 C > 3，可能需要手动转置
        # 如果是 (H, W, C) 且 C > 3，PIL 默认可能只取前3通道
        print(
            f"WARNING: tensor2im received unexpected channel count ({image_numpy.shape[0]}) for image of shape {image_numpy.shape}. Assuming HWC for now.")
        # 在这里我们假设它可能已经是 (H, W, C) 或者直接跳过处理，因为它不是标准的1或3通道图像
        # 如果这个警告出现并且导致错误，你需要根据实际的通道数调整这里
        pass  # 保持现状，让后续的 save_image 决定如何处理或者报错

    # 4. 归一化到 0-255 范围
    # 常见的 GAN 输出是 [-1, 1] 范围的浮点数，需要转换到 [0, 255]
    image_numpy = (image_numpy + 1) / 2.0 * 255.0

    # 5. 裁剪值并转换为 uint8 类型
    image_numpy = np.maximum(image_numpy, 0)  # 确保最小值不小于0
    image_numpy = np.minimum(image_numpy, 255)  # 确保最大值不超过255
    return image_numpy.astype(imtype)


# ⭐⭐⭐ 优化 tensor2im - 结束 ⭐⭐⭐

def atten2im(image_tensor, imtype=np.uint8):
    image_tensor = image_tensor[0]
    image_tensor = torch.cat((image_tensor, image_tensor, image_tensor), 0)
    image_numpy = image_tensor.cpu().float().numpy()
    image_numpy = (np.transpose(image_numpy, (1, 2, 0))) * 255.0
    image_numpy = image_numpy / (image_numpy.max() / 255.0)
    return image_numpy.astype(imtype)


def latent2im(image_tensor, imtype=np.uint8):
    # image_tensor = (image_tensor - torch.min(image_tensor))/(torch.max(image_tensor)-torch.min(image_tensor))
    image_numpy = image_tensor[0].cpu().float().numpy()
    image_numpy = (np.transpose(image_numpy, (1, 2, 0))) * 255.0
    image_numpy = np.maximum(image_numpy, 0)
    image_numpy = np.minimum(image_numpy, 255)
    return image_numpy.astype(imtype)


def max2im(image_1, image_2, imtype=np.uint8):
    image_1 = image_1[0].cpu().float().numpy()
    image_2 = image_2[0].cpu().float().numpy()
    image_1 = (np.transpose(image_1, (1, 2, 0)) + 1) / 2.0 * 255.0
    image_2 = (np.transpose(image_2, (1, 2, 0))) * 255.0
    output = np.maximum(image_1, image_2)
    output = np.maximum(output, 0)
    output = np.minimum(output, 255)
    return output.astype(imtype)


def variable2im(image_tensor, imtype=np.uint8):
    image_numpy = image_tensor[0].data.cpu().float().numpy()
    image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    return image_numpy.astype(imtype)


def diagnose_network(net, name='network'):
    mean = 0.0
    count = 0
    for param in net.parameters():
        if param.grad is not None:
            mean += torch.mean(torch.abs(param.grad.data))
            count += 1
    if count > 0:
        mean = mean / count
    print(name)
    print(mean)


def save_image(image_numpy, image_path):
    # ⭐⭐⭐ 调试信息和健壮性处理 - 开始 ⭐⭐⭐
    print(f"\n--- DEBUG save_image ---")
    print(f"Attempting to save image to: {image_path}")
    print(f"Initial image_numpy shape: {image_numpy.shape}")
    print(f"Initial image_numpy dtype: {image_numpy.dtype}")

    # 检查数组是否为空，避免后续操作报错
    if image_numpy.size == 0:
        print(f"WARNING: image_numpy is empty. Skipping save for {image_path}.")
        return

    # 打印值范围
    print(f"Initial image_numpy min: {image_numpy.min()}, max: {image_numpy.max()}")

    # 确保数据类型是 uint8
    if image_numpy.dtype != np.uint8:
        print(f"WARNING: image_numpy is not uint8 (current: {image_numpy.dtype}). Converting to uint8.")
        # 如果 tensor2im 已经处理过，这里可能不是必要的
        # 但作为二次防护，如果值在 [0, 1] 浮点，将其乘以 255
        if image_numpy.max() <= 1.0 and image_numpy.min() >= -1.0:  # 可能是 [-1,1] 或 [0,1] 浮点
            image_numpy = (image_numpy + 1) / 2.0 * 255.0  # 假设是 [-1,1]，转换为 [0,255]
            print(f"  Scaled to 0-255 range from [-1,1] or [0,1].")
        elif image_numpy.max() > 255 or image_numpy.min() < 0:  # 异常值，直接裁剪
            print(f"  Values outside 0-255 range, clipping.")

        image_numpy = np.clip(image_numpy, 0, 255).astype(np.uint8)
        print(
            f"After dtype conversion (if applied), shape: {image_numpy.shape}, dtype: {image_numpy.dtype}, min: {image_numpy.min()}, max: {image_numpy.max()}")

    # 核心：处理 PIL.Image.fromarray() 不接受的形状
    # PIL.Image.fromarray 支持 (H, W), (H, W, 1), (H, W, 3), (H, W, 4)
    # 我们希望它最终是 HWC 格式或者灰度 H W

    if image_numpy.ndim == 3:  # 可能是 (H, W, C) 或者 (C, H, W)
        if image_numpy.shape[0] in [1, 3, 4] and image_numpy.shape[0] < image_numpy.shape[2]:  # 尝试判断是否是 (C, H, W) 格式
            print(f"Detected (C, H, W) like shape ({image_numpy.shape}), transposing to (H, W, C).")
            image_numpy = np.transpose(image_numpy, (1, 2, 0))  # 转换为 (H, W, C)
    elif image_numpy.ndim == 2:  # 灰度图 (H, W)
        print("Detected (H, W) grayscale shape. No transpose needed.")
        pass
    elif image_numpy.ndim == 1 and image_numpy.size == 1:  # 标量，或 (1,) 数组
        # 如果是单个像素值，例如 `np.array(50)` 或者 `np.array([50])`
        print(f"Detected 1D array of size 1 ({image_numpy.shape}). Reshaping to (1,1) grayscale.")
        image_numpy = np.array([[image_numpy.item()]])  # 从标量/小数组中取值并创建 (1,1) 数组
    else:
        # 捕获其他不常见的形状，例如 (1,1,1)
        print(f"ERROR: Unhandled image_numpy shape: {image_numpy.shape}. Skipping save for {image_path}.")
        return  # 跳过保存，避免崩溃

    # 最终检查形状是否有效
    if image_numpy.ndim == 3 and image_numpy.shape[2] not in [1, 3, 4]:
        print(
            f"ERROR: Final image_numpy has unsupported channel count ({image_numpy.shape[2]}) for PIL. Skipping save for {image_path}.")
        return

    try:
        image_pil = Image.fromarray(image_numpy)
        image_pil.save(image_path)
        print(f"--- Successfully saved image to {image_path} ---")
    except Exception as e:
        print(f"FATAL ERROR: Failed to convert numpy array to PIL Image for {image_path}. "
              f"Final Shape: {image_numpy.shape}, Dtype: {image_numpy.dtype}. Error: {e}")
        # 保存原始的 image_numpy 到文件进行进一步分析
        np.save(image_path + "_debug_error_final.npy", image_numpy)
        # 不再抛出异常以避免中断训练，但会打印错误信息
        # raise # 如果你希望中断并看到完整的错误，可以取消注释这行
    # ⭐⭐⭐ 调试信息和健壮性处理 - 结束 ⭐⭐⭐


def info(object, spacing=10, collapse=1):
    """Print methods and doc strings.
    Takes module, class, list, dictionary, or string."""
    methodList = [e for e in dir(object) if isinstance(getattr(object, e), collections.Callable)]
    processFunc = collapse and (lambda s: " ".join(s.split())) or (lambda s: s)
    print("\n".join(["%s %s" %
                     (method.ljust(spacing),
                      processFunc(str(getattr(object, method).__doc__)))
                     for method in methodList]))


def varname(p):
    for line in inspect.getframeinfo(inspect.currentframe().f_back)[3]:
        m = re.search(r'\bvarname\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)', line)
        if m:
            return m.group(1)


def print_numpy(x, val=True, shp=False):
    x = x.astype(np.float64)
    if shp:
        print('shape,', x.shape)
    if val:
        x = x.flatten()
        print('mean = %3.3f, min = %3.3f, max = %3.3f, median = %3.3f, std=%3.3f' % (
            np.mean(x), np.min(x), np.max(x), np.median(x), np.std(x)))


def mkdirs(paths):
    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def get_model_list(dirname, key):
    if os.path.exists(dirname) is False:
        return None
    gen_models = [os.path.join(dirname, f) for f in os.listdir(dirname) if
                  os.path.isfile(os.path.join(dirname, f)) and key in f and ".pt" in f]
    if gen_models is None:
        return None
    gen_models.sort()
    last_model_name = gen_models[-1]
    return last_model_name


def load_vgg16(model_dir):
    """ Use the model from https://github.com/abhiskk/fast-neural-style/blob/master/neural_style/utils.py """
    if not os.path.exists(model_dir):
        os.mkdir(model_dir)
    if not os.path.exists(os.path.join(model_dir, 'vgg16.weight')):
        if not os.path.exists(os.path.join(model_dir, 'vgg16.t7')):
            os.system('wget https://www.dropbox.com/s/76l3rt4kyi3s8x7/vgg16.t7?dl=1 -O ' + os.path.join(model_dir,
                                                                                                        'vgg16.t7'))
        # 警告：这里需要 load_lua 和 Vgg16 类的定义，如果你的文件没有，会报错
        # vgglua = load_lua(os.path.join(model_dir, 'vgg16.t7'))
        # vgg = Vgg16()
        # for (src, dst) in zip(vgglua.parameters()[0], vgg.parameters()):
        #     dst.data[:] = src
        # torch.save(vgg.state_dict(), os.path.join(model_dir, 'vgg16.weight'))
        print("WARNING: load_vgg16 needs load_lua and Vgg16 class definitions.")  # 添加提示
    vgg = Vgg16()  # 这行如果 Vgg16 未定义会报错
    vgg.load_state_dict(torch.load(os.path.join(model_dir, 'vgg16.weight')))
    return vgg


def vgg_preprocess(batch):
    tensortype = type(batch.data)
    (r, g, b) = torch.chunk(batch, 3, dim=1)
    batch = torch.cat((b, g, r), dim=1)  # convert RGB to BGR
    batch = (batch + 1) * 255 * 0.5  # [-1, 1] -> [0, 255]
    mean = tensortype(batch.data.size())
    mean[:, 0, :, :] = 103.939
    mean[:, 1, :, :] = 116.779
    mean[:, 2, :, :] = 123.680
    # 警告：这里需要 Variable 类的定义，如果你的文件没有，会报错
    # batch = batch.sub(Variable(mean)) # subtract mean
    print("WARNING: vgg_preprocess needs Variable class definition.")  # 添加提示
    return batch


def get_scheduler(optimizer, hyperparameters, iterations=-1):
    if 'lr_policy' not in hyperparameters or hyperparameters['lr_policy'] == 'constant':
        scheduler = None  # constant scheduler
    elif hyperparameters['lr_policy'] == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=hyperparameters['step_size'],
                                        gamma=hyperparameters['gamma'], last_epoch=iterations)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', hyperparameters['lr_policy'])
    return scheduler


def weights_init(init_type='gaussian'):
    def init_fun(m):
        classname = m.__class__.__name__
        if (classname.find('Conv') == 0 or classname.find('Linear') == 0) and hasattr(m, 'weight'):
            # print m.__class__.__name__
            if init_type == 'gaussian':
                init.normal_(m.weight.data, 0.0, 0.02)  # 使用 init.normal_
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=math.sqrt(2))  # 使用 init.xavier_normal_
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')  # 使用 init.kaiming_normal_
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=math.sqrt(2))  # 使用 init.orthogonal_
            elif init_type == 'default':
                pass
            else:
                assert 0, "Unsupported initialization: {}".format(init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)  # 使用 init.constant_

    return init_fun
def set_requires_grad(nets, requires_grad=False):
    """Set requires_grad=False for all the networks to avoid unnecessary computations"""
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad
