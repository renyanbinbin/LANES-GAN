import numpy as np
import os
import ntpath
import time
from . import util
from . import html


class Visualizer():
    def __init__(self, opt):
        # self.opt = opt # 这一行通常是用来保存完整的opt对象，如果其他地方需要访问opt的更多属性，可以取消注释
        self.display_id = opt.display_id
        self.plot_data = {'X': [], 'Y': [], 'legend': []}

        self.use_html = opt.isTrain and not opt.no_html
        self.win_size = opt.display_winsize
        self.name = opt.name
        # 添加对 opt 的引用，方便调试和后续访问
        self.opt = opt  # 确保 opt 被保存下来，以便在 display_current_results 中访问 opt.display_single_pane_ncols

        if self.display_id > 0:
            import visdom
            self.vis = visdom.Visdom(port=opt.display_port)
            self.display_single_pane_ncols = opt.display_single_pane_ncols

        if self.use_html:
            self.web_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web')
            self.img_dir = os.path.join(self.web_dir, 'images')
            print('create web directory %s...' % self.web_dir)
            util.mkdirs([self.web_dir, self.img_dir])
        self.log_name = os.path.join(opt.checkpoints_dir, opt.name, 'loss_log.txt')
        with open(self.log_name, "a") as log_file:
            now = time.strftime("%c")
            log_file.write('================ Training Loss (%s) ================\n' % now)

    # |visuals|: dictionary of images to display or save
    def display_current_results(self, visuals, epoch):
        if self.display_id > 0:  # show images in the browser
            if self.opt.display_single_pane_ncols > 0:  # 使用 self.opt.display_single_pane_ncols
                # 获取第一个图像的高度和宽度，这里假设所有图像都是相同大小的
                # next(iter(visuals.values())).shape[:2] 对 (H, W) 或 (H, W, C) 都适用
                h, w = next(iter(visuals.values())).shape[:2]
                table_css = """<style>
    table {border-collapse: separate; border-spacing:4px; white-space:nowrap; text-align:center}
    table td {width: %dpx; height: %dpx; padding: 4px; outline: 4px solid black}
</style>""" % (w, h)
                ncols = self.opt.display_single_pane_ncols  # 使用 self.opt.display_single_pane_ncols
                title = self.name
                label_html = ''
                label_html_row = ''
                nrows = int(np.ceil(len(visuals.items()) / ncols))
                images = []  # This list will hold (C, H, W) tensors for visdom.images
                idx = 0
                for label, image_numpy in visuals.items():
                    label_html_row += '<td>%s</td>' % label

                    # ⭐⭐⭐ 核心修改开始 ⭐⭐⭐
                    # 根据 image_numpy 的维度选择合适的处理方式
                    display_image = None
                    if image_numpy.ndim == 2:  # 如果是灰度图 (H, W)
                        # Visdom 的 images 函数期望 (N, C, H, W) 或 (N, H, W)。
                        # 将其扩展为 (1, H, W) 形式，Visdom 处理效果更好
                        display_image = np.expand_dims(image_numpy, axis=0)  # 变为 (1, H, W)
                        print(
                            f"DEBUG VISDOM (ncols>0): Displaying grayscale image '{label}'. Shape before visdom: {display_image.shape}")
                    elif image_numpy.ndim == 3:  # 如果是彩色图 (H, W, C)
                        # Visdom 期望 (C, H, W)，所以需要转置
                        display_image = image_numpy.transpose([2, 0, 1])  # 变为 (C, H, W)
                        print(
                            f"DEBUG VISDOM (ncols>0): Displaying color image '{label}'. Shape before visdom: {display_image.shape}")
                    else:
                        # 捕获其他不应该出现的维度，并跳过显示
                        print(
                            f"WARNING VISDOM (ncols>0): Image '{label}' has unexpected shape {image_numpy.shape} ({image_numpy.ndim} dimensions). Skipping Visdom display.")
                        # 为了不影响 images 列表长度，我们添加一个空白图像
                        display_image = np.zeros((3, h, w), dtype=np.uint8)  # 创建一个黑色占位符
                        label_html_row = label_html_row.replace(f'<td>{label}</td>', f'<td>{label} (SKIP)</td>')  # 修改标签

                    images.append(display_image)
                    # ⭐⭐⭐ 核心修改结束 ⭐⭐⭐

                    idx += 1
                    if idx % ncols == 0:
                        label_html += '<tr>%s</tr>' % label_html_row
                        label_html_row = ''

                # 处理末尾不足 ncols 的空白图像
                # 注意：这里 white_image 也要兼容维度，但是我们已经通过 display_image 处理了
                # 这里只需要补齐 images 列表
                if images and images[0] is not None:  # 确保 images 列表不为空且第一个图像有效
                    # 获取第一个有效图像的维度作为填充参考
                    first_img_shape = images[0].shape
                    # 创建一个白色的占位图，与第一个有效图像的维度保持一致
                    white_image_placeholder = np.ones(first_img_shape, dtype=np.uint8) * 255

                    while idx % ncols != 0:
                        images.append(white_image_placeholder)  # 填充白色占位符
                        label_html_row += '<td></td>'
                        idx += 1

                    if label_html_row != '':
                        label_html += '<tr>%s</tr>' % label_html_row

                    # pane col = image row
                    self.vis.images(np.stack(images, axis=0), nrow=ncols, win=self.display_id + 1,
                                    # 将列表堆叠成 (N, C, H, W)
                                    padding=2, opts=dict(title=title + ' images'))
                    label_html = '<table>%s</table>' % label_html
                    self.vis.text(table_css + label_html, win=self.display_id + 2,
                                  opts=dict(title=title + ' labels'))
                else:
                    print("WARNING VISDOM (ncols>0): No valid images to display after processing.")

            else:  # display_single_pane_ncols 为 0，表示每个图像单独显示一个 pane
                idx = 1
                for label, image_numpy in visuals.items():
                    # ⭐⭐⭐ 核心修改开始 (第二个地方) ⭐⭐⭐
                    display_image = None
                    if image_numpy.ndim == 2:  # 如果是灰度图 (H, W)
                        display_image = np.expand_dims(image_numpy, axis=0)  # 变为 (1, H, W)
                        print(
                            f"DEBUG VISDOM (ncols=0): Displaying grayscale image '{label}'. Shape before visdom: {display_image.shape}")
                    elif image_numpy.ndim == 3:  # 如果是彩色图 (H, W, C)
                        display_image = image_numpy.transpose([2, 0, 1])  # 变为 (C, H, W)
                        print(
                            f"DEBUG VISDOM (ncols=0): Displaying color image '{label}'. Shape before visdom: {display_image.shape}")
                    else:
                        print(
                            f"WARNING VISDOM (ncols=0): Image '{label}' has unexpected shape {image_numpy.shape} ({image_numpy.ndim} dimensions). Skipping Visdom display.")
                        idx += 1  # 依然递增 idx 确保 win 不重复
                        continue  # 跳过无法处理的图像

                    self.vis.image(display_image, opts=dict(title=label),
                                   win=self.display_id + idx)
                    idx += 1
                    # ⭐⭐⭐ 核心修改结束 (第二个地方) ⭐⭐⭐

        if self.use_html:  # save images to a html file
            # 在这里，我们不再需要对 image_numpy 进行 transpose，
            # 因为 util.save_image 已经处理了 numpy 数组到 PIL 的转换
            for label, image_numpy in visuals.items():
                img_path = os.path.join(self.img_dir, 'epoch%.3d_%s.png' % (epoch, label))
                util.save_image(image_numpy, img_path)  # util.save_image 已经处理好了

            # update website
            webpage = html.HTML(self.web_dir, 'Experiment name = %s' % self.name, reflesh=1)
            for n in range(epoch, 0, -1):
                webpage.add_header('epoch [%d]' % n)
                ims = []
                txts = []
                links = []

                for label, image_numpy in visuals.items():  # 注意这里是再次遍历 visuals.items()
                    # 这里不再需要 image_numpy，只需要图片文件名
                    img_path = 'epoch%.3d_%s.png' % (n, label)
                    ims.append(img_path)
                    txts.append(label)
                    links.append(img_path)
                webpage.add_images(ims, txts, links, width=self.win_size)
            webpage.save()

    # errors: dictionary of error labels and values
    def plot_current_errors(self, epoch, counter_ratio, opt, errors):
        # 如果 legend 没初始化，就用 errors 的 key 来初始化
        if len(self.plot_data['legend']) == 0:
            self.plot_data['legend'] = list(errors.keys())

        self.plot_data['X'].append(epoch + counter_ratio)
        self.plot_data['Y'].append([errors[k] for k in self.plot_data['legend']])

        if hasattr(self, 'vis'):  # 确保 visdom 存在
            self.vis.line(
                X=np.stack([np.array(self.plot_data['X'])] * len(self.plot_data['legend']), 1),
                Y=np.array(self.plot_data['Y']),
                opts={
                    'title': self.name + ' loss over time',
                    'legend': self.plot_data['legend'],
                    'xlabel': 'epoch',
                    'ylabel': 'loss'},
                win=self.display_id)

    # errors: same format as |errors| of plotCurrentErrors
    def print_current_errors(self, epoch, i, errors, t):
        message = '(epoch: %d, iters: %d, time: %.3f) ' % (epoch, i, t)
        for k, v in errors.items():
            message += '%s: %.3f ' % (k, v)

        print(message)
        with open(self.log_name, "a") as log_file:
            log_file.write('%s\n' % message)

    # ⭐⭐ 新增方法：保存 Visdom 环境 ⭐⭐
    def save_environment(self):
        # 只有在 Visdom 客户端被初始化且 display_id > 0 的情况下才尝试保存
        if hasattr(self, 'vis') and self.display_id > 0:
            try:
                # 使用 self.name 来保存环境，这个名称会在 Visdom 目录下生成同名的 JSON 文件
                self.vis.save([self.name])  # ✅ 修改为 self.name
                print(
                    f"Visdom environment '{self.name}' saved successfully to ~/.visdom/{self.name}.json")  # ✅ 修改为 self.name
            except Exception as e:
                # 为了更健壮，捕获异常时也确保使用正确的属性名来打印错误信息
                print(
                    f"Error saving Visdom environment '{self.name if hasattr(self, 'name') else 'unknown_env'}': {e}")  # ✅ 修改为 self.name (或更健壮的写法)
        else:
            print("Visdom client not initialized, skipping environment save.")

    # save image to the disk
    # 这个 save_images 函数是用来生成网页中的图片的，它接收 webpage 对象，而不是直接保存到 img_dir
    # 它的名字与上面的 display_current_results 中的 self.save_images 冲突了。
    # display_current_results 里面调用的是 self.save_images(self.web_dir+'/images', images, label_html, epoch, ncols)
    # 这是一个自定义的 save_images，而不是文件末尾的 save_images_demo
    # 所以，我暂时不修改文件末尾的这两个 save_images，假设它们是其他地方调用的。
    # 这里的 save_images 似乎是旧代码，或用于其他目的，因为在 display_current_results 中没有看到对应的调用。
    # 如果你确定这个 save_images (webpage, visuals, image_path) 是被调用的，告诉我具体在哪里。
    def save_images(self, webpage, visuals, image_path):
        image_dir = webpage.get_image_dir()
        short_path = ntpath.basename(image_path[0])
        name = os.path.splitext(short_path)[0]

        webpage.add_header(name)
        ims = []
        txts = []
        links = []

        for label, image_numpy in visuals.items():
            image_name = '%s_%s.png' % (name, label)
            save_path = os.path.join(image_dir, image_name)
            # 这里调用 util.save_image，它已经修改过了，所以不需要额外处理 image_numpy
            util.save_image(image_numpy, save_path)

            ims.append(image_name)
            txts.append(label)
            links.append(image_name)
        webpage.add_images(ims, txts, links, width=self.win_size)

    def save_images_demo(self, webpage, visuals, image_path):
        image_dir = webpage.get_image_dir()
        short_path = ntpath.basename(image_path[0])
        name = os.path.splitext(short_path)[0]

        webpage.add_header(name)
        ims = []
        txts = []
        links = []

        for label, image_numpy in visuals.items():
            image_name = '%s.jpg' % (name)
            save_path = os.path.join(image_dir, image_name)
            # 这里调用 util.save_image，它已经修改过了，所以不需要额外处理 image_numpy
            util.save_image(image_numpy, save_path)

            ims.append(image_name)
            txts.append(label)
            links.append(image_name)
        webpage.add_images(ims, txts, links, width=self.win_size)