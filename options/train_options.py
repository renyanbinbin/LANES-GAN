# options/train_options.py

from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self):  # 修正：initialize 方法不接收 parser 参数
        BaseOptions.initialize(self)  # 修正：直接调用基类的 initialize 方法
        self.parser.add_argument('--display_freq', type=int, default=30,
                                 help='frequency of showing training results on screen')
        self.parser.add_argument('--print_freq', type=int, default=100,
                                 help='frequency of showing training results on console')
        self.parser.add_argument('--save_latest_freq', type=int, default=5000,
                                 help='frequency of saving the latest results')
        self.parser.add_argument('--save_epoch_freq', type=int, default=5,
                                 help='frequency of saving checkpoints at the end of epochs')
        self.parser.add_argument('--continue_train', action='store_true',
                                 help='continue training: load the latest model')
        self.parser.add_argument('--phase', type=str, default='train', help='train, val, test, etc')
        self.parser.add_argument('--which_epoch', type=str, default='latest',
                                 help='which epoch to load? set to latest to use latest cached model')
        self.parser.add_argument('--niter', type=int, default=100, help='# of iter at starting learning rate')
        self.parser.add_argument('--niter_decay', type=int, default=100,
                                 help='# of iter to linearly decay learning rate to zero')
        self.parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of adam')
        self.parser.add_argument('--lr', type=float, default=0.0001, help='initial learning rate for adam')
        self.parser.add_argument('--no_lsgan', action='store_true',
                                 help='do *not* use least square GAN, if false, use vanilla GAN')
        self.parser.add_argument('--pool_size', type=int, default=50,
                                 help='the size of image buffer that stores previously generated images')
        self.parser.add_argument('--no_html', action='store_true',
                                 help='do not save intermediate training results to [opt.checkpoints_dir]/[opt.name]/web/')
        self.parser.add_argument('--config', type=str, default='configs/unit_gta2city_folder.yaml',
                                 help='Path to the config file.')
        self.parser.add_argument('--lambda_NTD', type=float, default=0.0,
                                 help='weight for the NTD loss, set to >0 to enable NTD module')

        # 新增 NTD 相关的损失权重
        self.parser.add_argument('--lambda_gram', type=float, default=1.0, help='Gram Loss 的权重')
        self.parser.add_argument('--lambda_tv', type=float, default=0.1, help='TV Loss 的权重')
        self.parser.add_argument('--lambda_recon', type=float, default=1.0, help='重建一致性损失 (T+N=Input) 的权重')
        self.parser.add_argument('--lambda_grad', type=float, default=1.0, help='梯度匹配损失的权重')
        self.parser.add_argument('--lambda_flat', type=float, default=0.1, help='噪声谱平坦损失的权重')
        self.parser.add_argument('--lambda_mask', type=float, default=1.0, help='掩码二值化损失的权重')

        # ⭐ NEW: 添加 lambda_noise_dark 参数
        self.parser.add_argument('--lambda_noise_dark', type=float, default=0.0,
                                 help='weight for dark area noise penalty (set to 0 to disable)')


        self.isTrain = True
        # 注意：这里不需要 return parser，因为 BaseOptions.initialize 也没有返回 parser
        # 而是直接修改了 self.parser