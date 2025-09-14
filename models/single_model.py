import torch
from torch import nn
import os
from collections import OrderedDict
from torch.autograd import Variable
import util.util as util
import itertools
import random
from . import networks
from .base_model import BaseModel
from util.image_pool import ImagePool
import sys
import torch.nn.functional as F
import matplotlib.pyplot as plt



class SingleGANModel(BaseModel):
    def name(self):
        return 'SingleGANModel'

    def initialize(self, opt):
        super(SingleGANModel, self).initialize(opt)

        nb = opt.batchSize
        size = opt.fineSize
        self.opt = opt
        self.loss_names = ['G_A', 'D_A']
        if opt.vgg > 0:
            print("调试VGG loss initialization block is being executed.")
            self.loss_names.append('vgg')
        self.visual_names = ['input_A', 'fake_B', 'real_B']
        self.model_names = []

        self.input_A = torch.empty(nb, opt.input_nc, size, size, device=self.device, dtype=torch.float32)
        self.input_B = torch.empty(nb, opt.output_nc, size, size, device=self.device, dtype=torch.float32)
        self.input_img = torch.empty(nb, opt.input_nc, size, size, device=self.device, dtype=torch.float32)

        # 只有当 lambda_NTD 大于 0 时才初始化 NTD 相关模块
        if getattr(self.opt, 'lambda_NTD', 0) > 0:
            print("Initializing NTD modules...")
            self.loss_names.append('NTD')
            self.input_IR = torch.empty(nb, 1, size, size, device=self.device, dtype=torch.float32)

            # 定义 IR encoder
            self.ir_encoder = networks.IREncoder()
            if len(self.gpu_ids) > 0:
                self.ir_encoder.cuda()

            # 核心修改: 增加 UNet 特征图的通道调整层
            self.conv4_channel_adjust = nn.Conv2d(256, 512, kernel_size=1)
            self.conv3_channel_adjust = nn.Conv2d(128, 512, kernel_size=1)

            # 定义 NTD 模块，其输入通道数现在都调整为512
            self.ntd_module_conv4 = networks.NTD(num_channels_dark=512, num_channels_ir=512)
            self.ntd_module_conv3 = networks.NTD(num_channels_dark=512, num_channels_ir=512)
            if len(self.gpu_ids) > 0:
                self.conv4_channel_adjust.cuda()
                self.conv3_channel_adjust.cuda()
                self.ntd_module_conv4.cuda()
                self.ntd_module_conv3.cuda()

            self.criterionGram = networks.GramLoss()
            self.criterionTV = networks.TVLoss()

        if opt.vgg > 0:
            self.vgg_loss = networks.PerceptualLoss(opt).cuda()
            self.vgg = networks.load_vgg16("./model", self.gpu_ids)
            self.vgg.eval()
            for param in self.vgg.parameters():
                param.requires_grad = False
            if getattr(self.opt, 'IN_vgg', False):
                self.vgg_patch_loss = networks.PerceptualLoss(opt).cuda()
        elif opt.fcn > 0:
            self.fcn_loss = networks.SemanticLoss(opt).cuda()
            self.fcn = networks.load_fcn("./model")
            self.fcn.eval()
            for param in self.fcn.parameters():
                param.requires_grad = False

        skip = True if opt.skip > 0 else False
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc,
                                        opt.ngf, opt.which_model_netG, opt.norm, not opt.no_dropout, self.gpu_ids,
                                        skip=skip, opt=opt)

        if self.isTrain:
            use_sigmoid = opt.no_lsgan
            self.netD_A = networks.define_D(opt.output_nc, opt.ndf,
                                            opt.which_model_netD,
                                            opt.n_layers_D, opt.norm, use_sigmoid, self.gpu_ids, False)
            if self.opt.patchD:
                self.model_names.append('D_P')
                self.netD_P = networks.define_D(opt.input_nc, opt.ndf,
                                                opt.which_model_netD,
                                                opt.n_layers_patchD, opt.norm, use_sigmoid, self.gpu_ids, True)

        if not self.isTrain or opt.continue_train:
            which_epoch = opt.which_epoch
            self.load_network(self.netG_A, 'G_A', which_epoch)
            if self.isTrain:
                self.load_network(self.netD_A, 'D_A', which_epoch)
                if self.opt.patchD:
                    self.load_network(self.netD_P, 'D_P', which_epoch)

        if self.isTrain:
            self.old_lr = opt.lr
            self.fake_B_pool = ImagePool(opt.pool_size)
            if opt.use_wgan:
                self.criterionGAN = networks.DiscLossWGANGP()
            else:
                self.criterionGAN = networks.GANLoss(use_lsgan=not opt.no_lsgan, tensor=self.Tensor)
            if opt.use_mse:
                self.criterionCycle = torch.nn.MSELoss()
            else:
                self.criterionCycle = torch.nn.L1Loss()
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionIdt = torch.nn.L1Loss()

            # 根据是否启用 NTD 来决定优化器的参数
            if getattr(self.opt, 'lambda_NTD', 0) > 0:
                self.optimizer_G = torch.optim.Adam(itertools.chain(self.netG_A.parameters(),
                                                                    self.conv4_channel_adjust.parameters(),
                                                                    self.conv3_channel_adjust.parameters(),
                                                                    self.ntd_module_conv4.parameters(),
                                                                    self.ntd_module_conv3.parameters()),
                                                    lr=opt.lr, betas=(opt.beta1, 0.999))
            else:
                self.optimizer_G = torch.optim.Adam(self.netG_A.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))

            self.optimizer_D_A = torch.optim.Adam(self.netD_A.parameters(), lr=opt.lr * 0.2, betas=(opt.beta1, 0.999))
            if self.opt.patchD:
                self.optimizer_D_P = torch.optim.Adam(self.netD_P.parameters(), lr=opt.lr * 0.2,
                                                      betas=(opt.beta1, 0.999))

        print('---------- Networks initialized -------------')
        networks.print_network(self.netG_A)
        if getattr(self.opt, 'lambda_NTD', 0) > 0:
            networks.print_network(self.ir_encoder)
            networks.print_network(self.ntd_module_conv4)
            networks.print_network(self.ntd_module_conv3)
        if self.isTrain:
            networks.print_network(self.netD_A)
            if self.opt.patchD:
                networks.print_network(self.netD_P)
        if opt.isTrain:
            self.netG_A.train()
        else:
            self.netG_A.eval()
        print('-----------------------------------------------')

    def save(self, label):
        self.save_network(self.netG_A, 'G_A', label, self.gpu_ids)
        self.save_network(self.netD_A, 'D_A', label, self.gpu_ids)
        if self.opt.patchD:
            self.save_network(self.netD_P, 'D_P', label, self.gpu_ids)
            self.save_network(self.netD_P, 'D_P', label, self.gpu_ids)
    def set_input(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        input_A = input['A' if AtoB else 'B']
        input_B = input['B' if AtoB else 'A']

        self.input_A.resize_(input_A.size()).copy_(input_A)
        self.input_B.resize_(input_B.size()).copy_(input_B)

        if hasattr(self, 'input_IR'):
            input_ir = input['IR']
            if input_ir.shape[1] == 3:
                input_ir = 0.299 * input_ir[:, 0, :, :] + 0.587 * input_ir[:, 1, :, :] + 0.114 * input_ir[:, 2, :, :]
                input_ir = input_ir.unsqueeze(1)
            self.input_IR.resize_(input_ir.size()).copy_(input_ir)
        else:
            # 如果没有 NTD 模块，确保 IR 输入不会被处理
            pass

        self.image_paths = input['A_paths' if AtoB else 'B_paths']

        self.input = OrderedDict()
        self.input['real_A'] = self.input_A
        self.input['real_B'] = self.input_B
        if hasattr(self, 'input_IR'):
            self.input['ir'] = self.input_IR

    def forward(self):
        self.real_A = self.input_A
        self.real_B = self.input_B

        processed_input_for_gen = self.real_A
        if self.opt.noise > 0:
            self.noise = torch.randn_like(processed_input_for_gen) * (self.opt.noise / 255.0)
            processed_input_for_gen = processed_input_for_gen + self.noise
        if self.opt.input_linear:
            processed_input_for_gen = (processed_input_for_gen - torch.min(processed_input_for_gen)) / (
                    torch.max(processed_input_for_gen) - torch.min(processed_input_for_gen) + 1e-6)

        # 始终执行 netG_A 的前向传播，因为它是基础模型
        self.fake_B, ntd_feat_maps = self.netG_A.forward(processed_input_for_gen)
        self.conv4, self.conv3 = ntd_feat_maps

        # 仅在启用 NTD 时才进行前向传播
        if getattr(self.opt, 'lambda_NTD', 0) > 0:
            self.real_IR = self.input_IR
            self.ir_feat = self.ir_encoder(self.real_IR)

            # 调整 UNet 特征图的通道数
            self.adjusted_conv4 = self.conv4_channel_adjust(self.conv4)
            self.adjusted_conv3 = self.conv3_channel_adjust(self.conv3)

            # 确保 ir_feat 的空间尺寸与 UNet 中间特征图匹配
            self.ir_feat_4 = F.interpolate(self.ir_feat, size=self.adjusted_conv4.shape[2:], mode='bilinear',
                                           align_corners=False)
            self.ir_feat_3 = F.interpolate(self.ir_feat, size=self.adjusted_conv3.shape[2:], mode='bilinear',
                                           align_corners=False)

            # NTD 模块的前向传播，使用尺寸和通道数都匹配的特征
            self.T_conv4, self.N_conv4, self.mask_conv4 = self.ntd_module_conv4(dark_feat=self.adjusted_conv4,
                                                                                ir_feat=self.ir_feat_4)
            self.T_conv3, self.N_conv3, self.mask_conv3 = self.ntd_module_conv3(dark_feat=self.adjusted_conv3,
                                                                                ir_feat=self.ir_feat_3)

        if self.opt.patchD:
            w = self.real_A.size(3)
            h = self.real_A.size(2)
            w_offset = random.randint(0, max(0, w - self.opt.patchSize - 1))
            h_offset = random.randint(0, max(0, h - self.opt.patchSize - 1))
            self.fake_patch = self.fake_B[:, :, h_offset:h_offset + self.opt.patchSize,
                              w_offset:w_offset + self.opt.patchSize]
            self.real_patch = self.real_B[:, :, h_offset:h_offset + self.opt.patchSize,
                              w_offset:w_offset + self.opt.patchSize]
            self.input_patch = self.real_A[:, :, h_offset:h_offset + self.opt.patchSize,
                               w_offset:w_offset + self.opt.patchSize]
        if self.opt.patchD_3 > 0:
            self.fake_patch_1 = []
            self.real_patch_1 = []
            self.input_patch_1 = []
            w = self.real_A.size(3)
            h = self.real_A.size(2)
            for i in range(self.opt.patchD_3):
                w_offset_1 = random.randint(0, max(0, w - self.opt.patchSize - 1))
                h_offset_1 = random.randint(0, max(0, h - self.opt.patchSize - 1))
                self.fake_patch_1.append(self.fake_B[:, :, h_offset_1:h_offset_1 + self.opt.patchSize,
                                         w_offset_1:w_offset_1 + self.opt.patchSize])
                self.real_patch_1.append(self.real_B[:, :, h_offset_1:h_offset_1 + self.opt.patchSize,
                                         w_offset_1:w_offset_1 + self.opt.patchSize])
                self.input_patch_1.append(self.real_A[:, :, h_offset_1:h_offset_1 + self.opt.patchSize,
                                          w_offset_1:w_offset_1 + self.opt.patchSize])

    def get_current_errors(self):
        errors = OrderedDict()
        if hasattr(self, 'loss_G_A'):
            errors['G_A'] = self.loss_G_A.item()
        if hasattr(self, 'loss_D_A'):
            errors['D_A'] = self.loss_D_A.item()
        if self.opt.patchD and hasattr(self, 'loss_D_P'):
            errors['D_P'] = self.loss_D_P.item()
        if self.opt.vgg > 0 and hasattr(self, 'loss_vgg'):
            errors['vgg'] = self.loss_vgg.item()
        if hasattr(self, 'loss_NTD'):
            errors['NTD'] = self.loss_NTD_value
        return errors

    def get_current_visuals(self):
        visuals = OrderedDict()
        if hasattr(self, 'input_A') and self.input_A is not None:
            visuals['real_A'] = util.tensor2im(self.input_A.detach())
        if hasattr(self, 'input_IR') and self.input_IR is not None:
            visuals['ir'] = util.tensor2im(self.input_IR.detach())
        if hasattr(self, 'input_B') and self.input_B is not None:
            visuals['real_B'] = util.tensor2im(self.input_B.detach())
        if hasattr(self, 'fake_B') and self.fake_B is not None:
            visuals['fake_B'] = util.tensor2im(self.fake_B.detach())

        if getattr(self.opt, 'lambda_NTD', 0) > 0 and hasattr(self, 'T_conv4'):
            # 纹理图可视化 (以 conv4 为例)
            T_conv4_vis = self.T_conv4[0, :, :, :].mean(dim=0, keepdim=True)
            T_conv4_vis = (T_conv4_vis - T_conv4_vis.min()) / (T_conv4_vis.max() - T_conv4_vis.min())
            visuals['T_conv4'] = util.tensor2im(T_conv4_vis.detach())

            # 噪声图可视化 (以 conv4 为例)
            N_conv4_vis = self.N_conv4[0, :, :, :].mean(dim=0, keepdim=True)
            N_conv4_vis = (N_conv4_vis - N_conv4_vis.min()) / (N_conv4_vis.max() - N_conv4_vis.min())
            visuals['N_conv4'] = util.tensor2im(N_conv4_vis.detach())
        return visuals



    def backward_G(self, epoch):
        pred_fake = self.netD_A.forward(self.fake_B)
        if self.opt.use_wgan:
            self.loss_G_A = -pred_fake.mean()
        elif self.opt.use_ragan:
            pred_real = self.netD_A.forward(self.real_B)
            self.loss_G_A = (self.criterionGAN(pred_real - torch.mean(pred_fake), False) + \
                             self.criterionGAN(pred_fake - torch.mean(pred_real), True)) / 2
        else:
            self.loss_G_A = self.criterionGAN(pred_fake, True)

        self.loss_G = self.loss_G_A

        loss_G_A_patch = 0
        if self.opt.patchD:
            pred_fake_patch = self.netD_P.forward(self.fake_patch)
            if self.opt.hybrid_loss:
                loss_G_A_patch += self.criterionGAN(pred_fake_patch, True)
            else:
                pred_real_patch = self.netD_P.forward(self.real_patch)
                loss_G_A_patch += (self.criterionGAN(pred_real_patch - torch.mean(pred_fake_patch), False) + \
                                   self.criterionGAN(pred_fake_patch - torch.mean(pred_real_patch), True)) / 2
        if self.opt.patchD_3 > 0:
            for i in range(self.opt.patchD_3):
                pred_fake_patch_1 = self.netD_P.forward(self.fake_patch_1[i])
                if self.opt.hybrid_loss:
                    loss_G_A_patch += self.criterionGAN(pred_fake_patch_1, True)
                else:
                    pred_real_patch_1 = self.netD_P.forward(self.real_patch_1[i])
                    loss_G_A_patch += (self.criterionGAN(pred_real_patch_1 - torch.mean(pred_fake_patch_1), False) + \
                                       self.criterionGAN(pred_fake_patch_1 - torch.mean(pred_real_patch_1), True)) / 2
            if not self.opt.D_P_times2:
                self.loss_G_A += loss_G_A_patch / float(self.opt.patchD_3 + 1)
            else:
                self.loss_G_A += loss_G_A_patch / float(self.opt.patchD_3 + 1) * 2
        else:
            if not self.opt.D_P_times2:
                self.loss_G_A += loss_G_A_patch
            else:
                self.loss_G_A += loss_G_A_patch * 2

        # 仅当 opt.lambda_NTD > 0 时才计算 NTD 损失
        if getattr(self.opt, 'lambda_NTD', 0) > 0 and hasattr(self, 'T_conv4'):
            self.loss_NTD = torch.tensor(0.0, device=self.device)
            # 损失计算现在使用通道数匹配的张量
            self.loss_NTD += self.criterionGram(self.T_conv4, self.ir_feat_4) * float(
                getattr(self.opt, 'lambda_gram', 1.0))
            self.loss_NTD += self.criterionTV(self.N_conv4) * float(getattr(self.opt, 'lambda_tv', 1.0))
            # 重建损失也要使用通道数匹配的 adjusted_conv4
            self.loss_NTD += F.l1_loss(self.T_conv4 + self.N_conv4, self.adjusted_conv4) * float(
                getattr(self.opt, 'lambda_recon', 1.0))



            def gradient(x):
                gx = x[:, :, :, 1:] - x[:, :, :, :-1]
                gy = x[:, :, 1:, :] - x[:, :, :-1, :]
                return gx, gy

            gx_t, gy_t = gradient(self.T_conv4)
            # 梯度损失也要使用通道数匹配的 adjusted_conv4
            gx_f, gy_f = gradient(self.adjusted_conv4)
            self.loss_NTD += (F.l1_loss(gx_t, gx_f) + F.l1_loss(gy_t, gy_f)) * float(
                getattr(self.opt, 'lambda_grad', 1.0))

            def spectrum_flat_loss(x):
                fft = torch.fft.fft2(x, norm='ortho')
                mag = torch.abs(fft)
                return torch.var(mag)

            self.loss_NTD += spectrum_flat_loss(self.N_conv4) * float(getattr(self.opt, 'lambda_flat', 1.0))
            hard_mask_4 = (self.mask_conv4 > 0.5).float()
            self.loss_NTD += F.l1_loss(self.mask_conv4, hard_mask_4) * float(getattr(self.opt, 'lambda_mask', 1.0))

            # 损失计算现在使用通道数匹配的张量
            self.loss_NTD += self.criterionGram(self.T_conv3, self.ir_feat_3) * float(
                getattr(self.opt, 'lambda_gram', 1.0))
            self.loss_NTD += self.criterionTV(self.N_conv3) * float(getattr(self.opt, 'lambda_tv', 1.0))
            # 重建损失也要使用通道数匹配的 adjusted_conv3
            self.loss_NTD += F.l1_loss(self.T_conv3 + self.N_conv3, self.adjusted_conv3) * float(
                getattr(self.opt, 'lambda_recon', 1.0))
            gx_t, gy_t = gradient(self.T_conv3)
            # 梯度损失也要使用通道数匹配的 adjusted_conv3
            gx_f, gy_f = gradient(self.adjusted_conv3)
            self.loss_NTD += (F.l1_loss(gx_t, gx_f) + F.l1_loss(gy_t, gy_f)) * float(
                getattr(self.opt, 'lambda_grad', 1.0))
            self.loss_NTD += spectrum_flat_loss(self.N_conv3) * float(getattr(self.opt, 'lambda_flat', 1.0))
            hard_mask_3 = (self.mask_conv3 > 0.5).float()
            self.loss_NTD += F.l1_loss(self.mask_conv3, hard_mask_3) * float(getattr(self.opt, 'lambda_mask', 1.0))

            self.loss_NTD = self.loss_NTD * float(self.opt.lambda_NTD)
            self.loss_G += self.loss_NTD
            self.loss_NTD_value = self.loss_NTD.item()

        if self.opt.vgg > 0:
            self.loss_vgg = self.vgg_loss.compute_vgg_loss(self.vgg, self.fake_B, self.real_A) * self.opt.vgg
            print(f"调试VGG loss is being calculated: {self.loss_vgg.item()}")
            if getattr(self.opt, 'patch_vgg', False):
                loss_vgg_patch = self.vgg_loss.compute_vgg_loss(self.vgg, self.fake_patch,
                                                                self.input_patch) * self.opt.vgg
                if self.opt.patchD_3 > 0:
                    for i in range(self.opt.patchD_3):
                        loss_vgg_patch += self.vgg_loss.compute_vgg_loss(self.vgg, self.fake_patch_1[i],
                                                                         self.input_patch_1[i]) * self.opt.vgg
                    self.loss_vgg += loss_vgg_patch / float(self.opt.patchD_3 + 1)
                else:
                    self.loss_vgg += loss_vgg_patch

            self.loss_G += self.loss_vgg

        self.loss_G.backward()

    def backward_D_A(self):
        fake_B = self.fake_B_pool.query(self.fake_B.detach())
        pred_fake = self.netD_A(fake_B)
        self.loss_D_A_fake = self.criterionGAN(pred_fake, False)
        pred_real = self.netD_A(self.real_B)
        self.loss_D_A_real = self.criterionGAN(pred_real, True)
        self.loss_D_A = (self.loss_D_A_fake + self.loss_D_A_real) * 0.5
        self.loss_D_A.backward()

    def backward_D_P(self):
        fake_patch = self.fake_patch.detach()
        pred_fake_patch = self.netD_P(fake_patch)
        self.loss_D_P_fake = self.criterionGAN(pred_fake_patch, False)
        real_patch = self.real_patch
        pred_real_patch = self.netD_P(real_patch)
        self.loss_D_P_real = self.criterionGAN(pred_real_patch, True)
        self.loss_D_P = (self.loss_D_P_fake + self.loss_D_P_real) * 0.5
        self.loss_D_P.backward()

    def optimize_parameters(self, epoch):
        self.forward()

        util.set_requires_grad(self.netD_A, True)
        self.optimizer_D_A.zero_grad()
        self.backward_D_A()
        self.optimizer_D_A.step()

        if self.opt.patchD:
            util.set_requires_grad(self.netD_P, True)
            self.optimizer_D_P.zero_grad()
            self.backward_D_P()
            self.optimizer_D_P.step()

        util.set_requires_grad(self.netD_A, False)
        if self.opt.patchD:
            util.set_requires_grad(self.netD_P, False)
        self.optimizer_G.zero_grad()
        self.backward_G(epoch)
        self.optimizer_G.step()

    def get_current_losses(self):
        errors = OrderedDict()
        errors['G_A'] = self.loss_G_A.item()
        if self.isTrain:
            errors['D_A'] = self.loss_D_A.item()
            if self.opt.patchD:
                errors['D_P'] = self.loss_D_P.item()
        if self.opt.vgg > 0:
            errors['vgg'] = self.loss_vgg.item() if hasattr(self, 'loss_vgg') else 0.0

        if hasattr(self, 'loss_NTD'):
            errors['NTD'] = self.loss_NTD_value
        return errors
