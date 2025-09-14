import time
from options.train_options import TrainOptions
from data.data_loader import CreateDataLoader
from models.models import create_model
from util.visualizer import Visualizer

def get_config(config):
    import yaml
    with open(config, 'r') as stream:
        return yaml.safe_load(stream) # 保持这个原始的 yaml.load()，因为你提到这个版本可以跑通

opt = TrainOptions().parse()
config = get_config(opt.config) # 保持这一行不变，因为你提到这个版本可以跑通
data_loader = CreateDataLoader(opt)
dataset = data_loader.load_data()

dataset_size = len(data_loader)
print('#training images = %d' % dataset_size)

# ===== DEBUG: 确认数据集路径 =====
print("DEBUG: opt.dataroot =", opt.dataroot)
for i, data in enumerate(dataset):
    print("DEBUG: loaded A_path =", data['A_paths'][0])
    print("DEBUG: loaded B_path =", data['B_paths'][0])
    break  # 只打印第一条样本


dataset_size = len(data_loader)
print('#training images = %d' % dataset_size)

model = create_model(opt)
print("DEBUG: model.netG_A =", getattr(model, 'netG_A', None))
print("DEBUG: model.netD_A =", getattr(model, 'netD_A', None))


visualizer = Visualizer(opt)

total_steps = 0

for epoch in range(1, opt.niter + opt.niter_decay + 1):
    epoch_start_time = time.time()
    print("DEBUG: opt.dataroot =", opt.dataroot)

    for i, data in enumerate(dataset):
        iter_start_time = time.time()
        total_steps += opt.batchSize
        epoch_iter = total_steps - dataset_size * (epoch - 1)

        model.set_input(data)
        # model.forward()

        model.optimize_parameters(epoch)

        if total_steps % opt.display_freq == 0:
            visualizer.display_current_results(model.get_current_visuals(), epoch)

        if total_steps % opt.print_freq == 0:
            errors = model.get_current_errors()
            print('DEBUG: current errors =', errors)

            t = (time.time() - iter_start_time) / opt.batchSize

            visualizer.print_current_errors(epoch, epoch_iter, errors, t)

            print('DEBUG: plot_data before plot_current_errors')
            print('X:', visualizer.plot_data.get('X'))
            print('legend:', visualizer.plot_data.get('legend'))

            if opt.display_id > 0:
                visualizer.plot_current_errors(epoch, float(epoch_iter)/dataset_size, opt, errors)

        if total_steps % opt.save_latest_freq == 0:
            print('saving the latest model (epoch %d, total_steps %d)' %
                  (epoch, total_steps))
            model.save('latest')

    if epoch % opt.save_epoch_freq == 0:
        print('saving the model at the end of epoch %d, iters %d' %
              (epoch, total_steps))
        model.save('latest')
        model.save(epoch)

    print('End of epoch %d / %d \t Time Taken: %d sec' %
          (epoch, opt.niter + opt.niter_decay, time.time() - epoch_start_time))

    if opt.new_lr:
        if epoch == opt.niter:
            model.update_learning_rate()
        elif epoch == (opt.niter + 20):
            model.update_learning_rate()
        elif epoch == (opt.niter + 70):
            model.update_learning_rate()
        elif epoch == (opt.niter + 90):
            model.update_learning_rate()
            model.update_learning_rate()
            model.update_learning_rate()
            model.update_learning_rate()
    else:
        if epoch > opt.niter:
            model.update_learning_rate()

# ⭐⭐⭐ 唯一需要添加的逻辑：在所有 epoch 训练完成后，调用 visualizer 的 save_environment 方法 ⭐⭐⭐
# 确保这一行在整个训练循环 (for epoch in range(...)) 结束后执行。
model.save('debug')
print("DEBUG: 已尝试保存模型为 debug.pth")
visualizer.save_environment()