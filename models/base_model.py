import os
import torch


class BaseModel():
    def name(self):
        return 'BaseModel'

    def initialize(self, opt):
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain

        # ⭐⭐⭐ START OF MODIFICATION ⭐⭐⭐
        # Define self.device based on whether GPUs are available and specified
        if len(self.gpu_ids) > 0 and torch.cuda.is_available():
            self.device = torch.device(f'cuda:{self.gpu_ids[0]}')  # Use the first specified GPU
            self.Tensor = torch.cuda.FloatTensor
        else:
            self.device = torch.device('cpu')
            self.Tensor = torch.Tensor
        # ⭐⭐⭐ END OF MODIFICATION ⭐⭐⭐

        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)

    def set_input(self, input):
        self.input = input

    def forward(self):
        pass

    # used in test time, no backprop
    def test(self):
        pass

    def get_image_paths(self):
        pass

    def optimize_parameters(self):
        pass

    def get_current_visuals(self):
        return self.input

    def get_current_errors(self):
        return {}

    def save(self, label):
        pass

    # helper saving function that can be used by subclasses
    def save_network(self, network, network_label, epoch_label, gpu_ids):
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)
        save_path = os.path.join(self.save_dir, save_filename)
        # Ensure model is on CPU before saving state_dict
        torch.save(network.cpu().state_dict(), save_path)
        # Move model back to original device if it was on GPU
        if len(gpu_ids) and torch.cuda.is_available():
            network.to(self.device)  # Use self.device to move it back

    # helper loading function that can be used by subclasses
    def load_network(self, network, network_label, epoch_label):
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)
        save_path = os.path.join(self.save_dir, save_filename)
        # Load state_dict to CPU first, then move network to self.device
        state_dict = torch.load(save_path, map_location=self.device)
        network.load_state_dict(state_dict)
        network.to(self.device)  # Ensure the network is on the correct device after loading

    def update_learning_rate(self):  # Added self here, as it's a method
        pass