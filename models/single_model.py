import numpy as np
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


class SingleGANModel(BaseModel):
    def name(self):
        return 'SingleGANModel'

    def initialize(self, opt):
        super(SingleGANModel, self).initialize(opt)
        nb = opt.batchSize
        size = opt.fineSize
        self.opt = opt
        self.input_A = torch.empty(nb, opt.input_nc, size, size, device=self.device, dtype=torch.float32)
        self.input_B = torch.empty(nb, opt.output_nc, size, size, device=self.device, dtype=torch.float32)
        self.input_img = torch.empty(nb, opt.input_nc, size, size, device=self.device, dtype=torch.float32)
        self.input_A_gray = torch.empty(nb, 1, size, size, device=self.device, dtype=torch.float32)

        if opt.vgg > 0:
            self.vgg_loss = networks.PerceptualLoss(opt)
            if self.opt.IN_vgg:
                self.vgg_patch_loss = networks.PerceptualLoss(opt)
                self.vgg_patch_loss.cuda()
            self.vgg_loss.cuda()
            self.vgg = networks.load_vgg16("./model", self.gpu_ids)
            self.vgg.eval()
            for param in self.vgg.parameters():
                param.requires_grad = False
        elif opt.fcn > 0:
            self.fcn_loss = networks.SemanticLoss(opt)
            self.fcn_loss.cuda()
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

            # --- 新增: NTD 损失函数实例化 ---
            if self.opt.lambda_NTD > 0:
                self.criterionNTD = torch.nn.L1Loss()
            # ---------------------------------

            self.optimizer_G = torch.optim.Adam(self.netG_A.parameters(),
                                                lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D_A = torch.optim.Adam(self.netD_A.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            if self.opt.patchD:
                self.optimizer_D_P = torch.optim.Adam(self.netD_P.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))

        print('---------- Networks initialized -------------')
        networks.print_network(self.netG_A)
        if self.isTrain:
            networks.print_network(self.netD_A)
            if self.opt.patchD:
                networks.print_network(self.netD_P)
        if opt.isTrain:
            self.netG_A.train()
        else:
            self.netG_A.eval()
        print('-----------------------------------------------')

    def set_input(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.input_A = input['A' if AtoB else 'B']
        self.input_B = input['B' if AtoB else 'A']

        # 统一命名：使用input_img或real_img，保持一致性
        self.real_img = input['input_img']  # 新增
        self.input_img = self.real_img  # 保持向后兼容

        self.input_A_gray = input['A_gray']
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

        # 将数据转移到GPU
        self.real_A = self.input_A.to(self.device)
        self.real_B = self.input_B.to(self.device)
        self.real_A_gray = self.input_A_gray.to(self.device)
        self.real_img = self.real_img.to(self.device)  # 确保统一

    def test(self):
        with torch.no_grad():
            self.real_A = self.input_A
            self.real_A_gray = self.input_A_gray
            self.real_img = self.input_img
            if self.opt.noise > 0:
                self.noise = torch.randn_like(self.real_A) * (self.opt.noise / 255.0)
                self.real_A = self.real_A + self.noise
            if self.opt.input_linear:
                self.real_A = (self.real_A - torch.min(self.real_A)) / (
                        torch.max(self.real_A) - torch.min(self.real_A) + 1e-6)
            # --- 修改: 接收 NTD 模块的输出 ---
            self.fake_B, self.ntd_outputs = self.netG_A.forward(self.real_A, self.real_A_gray)
            # --------------------------------
            self.real_B = self.input_B

    def predict(self):
        with torch.no_grad():
            self.real_A = self.input_A
            self.real_A_gray = self.input_A_gray
            self.real_img = self.input_img
            if self.opt.noise > 0:
                self.noise = torch.randn_like(self.real_A) * (self.opt.noise / 255.0)
                self.real_A = self.real_A + self.noise
            if self.opt.input_linear:
                self.real_A = (self.real_A - torch.min(self.real_A)) / (
                        torch.max(self.real_A) - torch.min(self.real_A) + 1e-6)
            # --- 修改: 接收 NTD 模块的输出 ---
            self.fake_B, self.ntd_outputs = self.netG_A.forward(self.real_A, self.real_A_gray)
            # --------------------------------
            real_A_vis = util.tensor2im(self.real_A.data)
            fake_B_vis = util.tensor2im(self.fake_B.data)
            real_A_gray_vis = util.atten2im(self.real_A_gray.data)
            return OrderedDict([('real_A', real_A_vis), ('fake_B', fake_B_vis), ('A_gray', real_A_gray_vis)])

    def backward_D_basic(self, netD, real, fake, use_ragan):
        pred_real = netD.forward(real)
        pred_fake = netD.forward(fake.detach())
        if self.opt.use_wgan:
            loss_D_real = pred_real.mean()
            loss_D_fake = pred_fake.mean()
            loss_D = loss_D_fake - loss_D_real + self.criterionGAN.calc_gradient_penalty(netD,
                                                                                         real.data, fake.data)
        elif self.opt.use_ragan and use_ragan:
            loss_D = (self.criterionGAN(pred_real - torch.mean(pred_fake), True) +
                      self.criterionGAN(pred_fake - torch.mean(pred_real), False)) / 2
        else:
            loss_D_real = self.criterionGAN(pred_real, True)
            loss_D_fake = self.criterionGAN(pred_fake, False)
            loss_D = (loss_D_real + loss_D_fake) * 0.5
        return loss_D

    def backward_D_A(self):
        fake_B = self.fake_B_pool.query(self.fake_B)
        self.loss_D_A = self.backward_D_basic(self.netD_A, self.real_B, fake_B, True)
        self.loss_D_A.backward()

    def backward_D_P(self):
        if self.opt.hybrid_loss:
            loss_D_P = self.backward_D_basic(self.netD_P, self.real_patch, self.fake_patch, False)
            if self.opt.patchD_3 > 0:
                for i in range(self.opt.patchD_3):
                    loss_D_P += self.backward_D_basic(self.netD_P, self.real_patch_1[i], self.fake_patch_1[i], False)
                self.loss_D_P = loss_D_P / float(self.opt.patchD_3 + 1)
            else:
                self.loss_D_P = loss_D_P
        else:
            loss_D_P = self.backward_D_basic(self.netD_P, self.real_patch, self.fake_patch, True)
            if self.opt.patchD_3 > 0:
                for i in range(self.opt.patchD_3):
                    loss_D_P += self.backward_D_basic(self.netD_P, self.real_patch_1[i], self.fake_patch_1[i], True)
                self.loss_D_P = loss_D_P / float(self.opt.patchD_3 + 1)
            else:
                self.loss_D_P = loss_D_P
        if self.opt.D_P_times2:
            self.loss_D_P = self.loss_D_P * 2
        self.loss_D_P.backward()

    def _extract_patches(self, img, patch_size=None):
        """从输入图像中提取随机patch"""
        if patch_size is None:
            patch_size = self.opt.patchSize

        # 获取随机位置
        _, _, h, w = img.size()
        x = random.randint(0, w - patch_size)
        y = random.randint(0, h - patch_size)

        # 提取patch
        return img[:, :, y:y + patch_size, x:x + patch_size]

    def forward(self):
        # 使用统一的属性名称
        self.real_A = self.input_A
        self.real_B = self.input_B
        self.real_A_gray = self.input_A_gray
        self.real_img = self.input_img  # 确保存在

        # 处理输入图像
        processed_input = self.real_img  # 现在real_img已正确定义
        if self.opt.noise > 0:
            processed_input = processed_input + torch.randn_like(processed_input) * (self.opt.noise / 255.0)

        # 线性归一化处理
        if self.opt.input_linear:
            processed_input = (processed_input - torch.min(processed_input)) / \
                              (torch.max(processed_input) - torch.min(processed_input) + 1e-6)

        # 生成器前向传播
        self.fake_B, self.ntd_outputs = self.netG_A(processed_input, self.real_A_gray)

        # 添加patch discriminator所需的数据
        if self.opt.patchD:
            # 从真实和生成图像中提取patch
            self.real_patch = self._extract_patches(self.real_B)
            self.fake_patch = self._extract_patches(self.fake_B)
            self.input_patch = self._extract_patches(self.real_A)

            if self.opt.patchD_3 > 0:
                self.real_patch_1 = []
                self.fake_patch_1 = []
                self.input_patch_1 = []
                for _ in range(self.opt.patchD_3):
                    self.real_patch_1.append(self._extract_patches(self.real_B))
                    self.fake_patch_1.append(self._extract_patches(self.fake_B))
                    self.input_patch_1.append(self._extract_patches(self.real_A))

    def backward_G(self, epoch):
        pred_fake = self.netD_A.forward(self.fake_B)
        if self.opt.use_wgan:
            self.loss_G_A = -pred_fake.mean()
        elif self.opt.use_ragan:
            pred_real = self.netD_A.forward(self.real_B)
            self.loss_G_A = (self.criterionGAN(pred_real - torch.mean(pred_fake), False) +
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
                loss_G_A_patch += (self.criterionGAN(pred_real_patch - torch.mean(pred_fake_patch), False) +
                                   self.criterionGAN(pred_fake_patch - torch.mean(pred_real_patch), True)) / 2
        if self.opt.patchD_3 > 0:
            for i in range(self.opt.patchD_3):
                pred_fake_patch_1 = self.netD_P.forward(self.fake_patch_1[i])
                if self.opt.hybrid_loss:
                    loss_G_A_patch += self.criterionGAN(pred_fake_patch_1, True)
                else:
                    pred_real_patch_1 = self.netD_P.forward(self.real_patch_1[i])
                    loss_G_A_patch += (self.criterionGAN(pred_real_patch_1 - torch.mean(pred_fake_patch_1), False) +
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

        if epoch < 0:
            vgg_w = 0
        else:
            vgg_w = 1

        if self.opt.vgg > 0:
            self.loss_vgg_b = self.vgg_loss.compute_vgg_loss(self.vgg, self.fake_B, self.real_A) * self.opt.vgg
            if self.opt.patch_vgg:
                if not self.opt.IN_vgg:
                    loss_vgg_patch = self.vgg_loss.compute_vgg_loss(self.vgg, self.fake_patch,
                                                                    self.input_patch) * self.opt.vgg
                else:
                    loss_vgg_patch = self.vgg_patch_loss.compute_vgg_loss(self.vgg, self.fake_patch,
                                                                          self.input_patch) * self.opt.vgg
                if self.opt.patchD_3 > 0:
                    for i in range(self.opt.patchD_3):
                        if not self.opt.IN_vgg:
                            loss_vgg_patch += self.vgg_loss.compute_vgg_loss(self.vgg, self.fake_patch_1[i],
                                                                             self.input_patch_1[i]) * self.opt.vgg
                        else:
                            loss_vgg_patch += self.vgg_patch_loss.compute_vgg_loss(self.vgg, self.fake_patch_1[i],
                                                                                   self.input_patch_1[i]) * self.opt.vgg
                    self.loss_vgg_b += loss_vgg_patch / float(self.opt.patchD_3 + 1)
                else:
                    self.loss_vgg_b += loss_vgg_patch
            self.loss_G += self.loss_vgg_b * vgg_w
        elif self.opt.fcn > 0:
            self.loss_fcn_b = self.fcn_loss.compute_fcn_loss(self.fcn, self.fake_B, self.real_A) * self.opt.fcn
            if self.opt.patchD:
                loss_fcn_patch = self.fcn_loss.compute_vgg_loss(self.fcn, self.fake_patch,
                                                                self.input_patch) * self.opt.fcn
                if self.opt.patchD_3 > 0:
                    for i in range(self.opt.patchD_3):
                        loss_fcn_patch += self.fcn_loss.compute_vgg_loss(self.fcn, self.fake_patch_1[i],
                                                                         self.input_patch_1[i]) * self.opt.fcn
                    self.loss_fcn_b += loss_fcn_patch / float(self.opt.patchD_3 + 1)
                else:
                    self.loss_fcn_b += loss_fcn_patch
            self.loss_G += self.loss_fcn_b * vgg_w

        # --- 新增: NTD 模块损失计算 ---
        if self.opt.lambda_NTD > 0 and hasattr(self, 'ntd_outputs') and self.ntd_outputs:
            self.loss_NTD = 0.0

            # L_NT (Texture Loss): 鼓励生成器保留纹理特征
            # L_NL (Noise Loss): 鼓励生成器抑制噪声特征
            # L_Mask (Mask Loss): 鼓励掩码区分纹理和噪声
            # 注意: 这里的 self.real_A_gray 是 IR 特征，作为纹理的真实标签

            # 纹理保留损失: 鼓励 T_feat 与 IR 特征图相似
            if 'T_L3' in self.ntd_outputs:
                T_L3 = self.ntd_outputs['T_L3']
                ir_feat_guide_L3 = F.interpolate(self.real_A_gray, size=T_L3.shape[2:], mode='bilinear',
                                                 align_corners=False)
                self.loss_NTD += self.criterionNTD(T_L3, ir_feat_guide_L3.expand(-1, T_L3.shape[1], -1, -1))

            if 'T_L4' in self.ntd_outputs:
                T_L4 = self.ntd_outputs['T_L4']
                ir_feat_guide_L4 = F.interpolate(self.real_A_gray, size=T_L4.shape[2:], mode='bilinear',
                                                 align_corners=False)
                self.loss_NTD += self.criterionNTD(T_L4, ir_feat_guide_L4.expand(-1, T_L4.shape[1], -1, -1))

            # 噪声抑制损失: 鼓励 N_feat 接近零
            if 'N_L3' in self.ntd_outputs:
                N_L3 = self.ntd_outputs['N_L3']
                self.loss_NTD += self.criterionNTD(N_L3, torch.zeros_like(N_L3))

            if 'N_L4' in self.ntd_outputs:
                N_L4 = self.ntd_outputs['N_L4']
                self.loss_NTD += self.criterionNTD(N_L4, torch.zeros_like(N_L4))

            # 掩码损失: 鼓励 mask 接近 0 或 1，以清晰地分离纹理和噪声
            if 'mask_L3' in self.ntd_outputs:
                mask_L3 = self.ntd_outputs['mask_L3']
                self.loss_NTD += self.criterionNTD(mask_L3, (mask_L3 > 0.5).float())

            if 'mask_L4' in self.ntd_outputs:
                mask_L4 = self.ntd_outputs['mask_L4']
                self.loss_NTD += self.criterionNTD(mask_L4, (mask_L4 > 0.5).float())

            self.loss_NTD *= self.opt.lambda_NTD
            self.loss_G += self.loss_NTD

        # --- 移除旧的 noise_dark 损失 ---
        if self.opt.lambda_noise_dark > 0:
            # 这里的逻辑被NTD的损失取代，所以我们将其移除或注释掉
            pass
        # ---------------------------------

        self.loss_G.backward()

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def optimize_parameters(self, epoch):
        self.forward()
        self.set_requires_grad([self.netD_A], False)
        if self.opt.patchD:
            self.set_requires_grad([self.netD_P], False)
        self.optimizer_G.zero_grad()
        self.backward_G(epoch)
        self.optimizer_G.step()
        self.set_requires_grad([self.netD_A], True)
        self.optimizer_D_A.zero_grad()
        self.backward_D_A()
        self.optimizer_D_A.step()
        if self.opt.patchD:
            self.set_requires_grad([self.netD_P], True)
            self.optimizer_D_P.zero_grad()
            self.backward_D_P()
            self.optimizer_D_P.step()

    def get_current_errors(self, epoch):
        D_A = self.loss_D_A.item()
        D_P = self.loss_D_P.item() if self.opt.patchD else 0
        G_A = self.loss_G_A.item()
        errors = OrderedDict([('D_A', D_A), ('G_A', G_A), ("D_P", D_P)])

        if self.opt.vgg > 0:
            vgg = self.loss_vgg_b.item() / self.opt.vgg if self.opt.vgg > 0 else 0
            errors['vgg'] = vgg
        elif self.opt.fcn > 0:
            fcn = self.loss_fcn_b.item() / self.opt.fcn if self.opt.fcn > 0 else 0
            errors['fcn'] = fcn

        # --- 新增: 报告 NTD 损失 ---
        if hasattr(self, 'loss_NTD'):
            errors['NTD'] = self.loss_NTD.item()
        # -------------------------
        return errors

    def get_current_visuals(self):
        real_A = util.tensor2im(self.real_A.data)
        fake_B = util.tensor2im(self.fake_B.data)
        real_B = util.tensor2im(self.real_B.data)
        real_img_vis = util.tensor2im(self.input_img.data)
        real_A_gray_vis = util.tensor2im(self.input_A_gray.data)
        return_dict = OrderedDict([('real_A_processed', real_A), ('fake_B', fake_B), ('real_B', real_B),
                                   ('real_input_img', real_img_vis), ('real_A_gray', real_A_gray_vis)])

        if self.opt.patchD:
            fake_patch = util.tensor2im(self.fake_patch.data)
            real_patch = util.tensor2im(self.real_patch.data)
            return_dict['fake_patch'] = fake_patch
            return_dict['real_patch'] = real_patch
            if self.opt.patch_vgg:
                input_patch = util.tensor2im(self.input_patch.data)
                return_dict['input_patch'] = input_patch
        if self.opt.self_attention:
            self_attention = util.atten2im(self.real_A_gray.data)
            return_dict['self_attention'] = self_attention
        else:
            pass

        # --- 新增: 可视化 NTD 模块的输出 ---
        if hasattr(self, 'ntd_outputs') and self.ntd_outputs:
            for key, value in self.ntd_outputs.items():
                if value.dim() == 4 and value.shape[0] > 0:
                    value_to_process = value[0].detach().cpu()
                    # 确保是单通道或三通道，方便可视化
                    if value_to_process.shape[0] == 1:
                        value_processed_for_vis = value_to_process.repeat(3, 1, 1)
                    elif value_to_process.shape[0] == 3:
                        value_processed_for_vis = value_to_process
                    elif value_to_process.shape[0] > 3:
                        # 对于多通道特征图，只取前3个通道进行可视化
                        value_processed_for_vis = value_to_process[:3, :, :]
                    else:
                        continue  # 跳过无法可视化的张量

                    # 归一化到 [-1, 1] 范围
                    min_val = value_processed_for_vis.min()
                    max_val = value_processed_for_vis.max()
                    if (max_val - min_val) > 1e-6:
                        value_normalized = (value_processed_for_vis - min_val) / (max_val - min_val)
                        value_for_tensor2im = (value_normalized * 2) - 1
                    else:
                        value_for_tensor2im = torch.full_like(value_processed_for_vis, -1.0)

                    return_dict[f'ntd_output_{key}'] = util.tensor2im(value_for_tensor2im.unsqueeze(0))
        # -------------------------------------
        return return_dict

    def save(self, label):
        self.save_network(self.netG_A, 'G_A', label, self.gpu_ids)
        self.save_network(self.netD_A, 'D_A', label, self.gpu_ids)
        if self.opt.patchD:
            self.save_network(self.netD_P, 'D_P', label, self.gpu_ids)

    def update_learning_rate(self):
        if self.opt.new_lr:
            lr = self.old_lr / 2
        else:
            lrd = self.opt.lr / self.opt.niter_decay
            lr = self.old_lr - lrd
        for param_group in self.optimizer_D_A.param_groups:
            param_group['lr'] = lr
        if self.opt.patchD:
            for param_group in self.optimizer_D_P.param_groups:
                param_group['lr'] = lr
        for param_group in self.optimizer_G.param_groups:
            param_group['lr'] = lr

        print('update learning rate: %f -> %f' % (self.old_lr, lr))
        self.old_lr = lr