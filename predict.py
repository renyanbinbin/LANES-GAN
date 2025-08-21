import time
import os
from options.test_options import TestOptions
from data.data_loader import CreateDataLoader
from models.models import create_model
from util.visualizer import Visualizer
# from pdb import set_trace as st # 调试工具，通常在最终代码中移除或注释掉
from util import html
import torch # 导入 torch 模块，用于检查 CUDA 可用性


# ⭐ 关键修改：将所有主程序逻辑放入此 if __name__ == '__main__': 块
if __name__ == '__main__':
    opt = TestOptions().parse()
    opt.nThreads = 1   # test code only supports nThreads = 1
    opt.batchSize = 1  # test code only supports batchSize = 1
    opt.serial_batches = True  # no shuffle
    opt.no_flip = True  # no flip

    # ⭐ 新增: 禁用 Visdom 的 display 功能
    # 将 display_id 设置为 0，告诉 Visualizer 不要尝试连接 Visdom 服务器
    opt.display_id = 0

    # ⭐ 优化: 检查 CUDA 可用性并设置 GPU
    if len(opt.gpu_ids) > 0:
        if torch.cuda.is_available():
            # 确保使用第一个可用的 GPU，或者你指定的 GPU ID
            torch.cuda.set_device(opt.gpu_ids[0])
            torch.backends.cudnn.benchmark = True # 开启此项通常能提高 GPU 性能
        else:
            print("警告：未检测到 CUDA 可用，将使用 CPU 运行。")
            opt.gpu_ids = [] # 清空 gpu_ids，确保模型在 CPU 上运行
    else:
        print("未指定 GPU ID，将使用 CPU 运行。")


    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    model = create_model(opt)
    visualizer = Visualizer(opt) # 传入修改后的 opt，它现在包含了 display_id=0

    # create website
    # 注意: 你原始代码这里是 "./ablation/"，我保留了。如果你想生成在项目根目录的 results/ 下，
    # 需要将 "./ablation/" 改为 opt.results_dir
    web_dir = os.path.join("./ablation/", opt.name, '%s_%s' % (opt.phase, opt.which_epoch))
    webpage = html.HTML(web_dir, 'Experiment = %s, Phase = %s, Epoch = %s' % \
                       (opt.name, opt.phase, opt.which_epoch))

    # test
    print(len(dataset))
    for i, data in enumerate(dataset):
        # 如果你希望限制处理的图片数量，可以在这里添加一个条件，例如：
        # if i >= opt.how_many: # 假设 opt 里面有 how_many 参数
        #     break
        model.set_input(data)
        visuals = model.predict()
        img_path = model.get_image_paths()
        print('process image... %s' % img_path)
        visualizer.save_images(webpage, visuals, img_path)

    webpage.save()