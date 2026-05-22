import torch
import torch.nn as nn
from torch.nn import init
from torch.nn import functional as F
import math
import perturbation

class CTRNN(nn.Module):
    def __init__(self, input_size, hidden_size, dt=None, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.tau = 100
        if dt is None:
            alpha = 1
        else:
            alpha = dt / self.tau
        self.alpha = alpha

        self.input2h = nn.Linear(input_size, hidden_size)
        self.h2h = nn.Linear(hidden_size, hidden_size)

    def init_hidden(self, input_shape):
        batch_size = input_shape[1]
        return torch.zeros(batch_size, self.hidden_size)

    def recurrence(self, input, hidden, extra_input=None):

                total_input = self.input2h(input) + self.h2h(hidden)
                if extra_input is not None:
                    total_input = total_input + extra_input
                h_new = hidden * (1 - self.alpha) + torch.tanh(total_input) * self.alpha
                return h_new

    def forward(self, input, hidden=None):
        """Propogate input through the network."""
        
        # If hidden activity is not provided, initialize it
        if hidden is None:
            hidden = self.init_hidden(input.shape).to(input.device)

        # Loop through time
        output = []
        steps = range(input.size(0))
        for i in steps:
            hidden = self.recurrence(input[i], hidden)
            output.append(hidden)

        # Stack together output from all time steps
        output = torch.stack(output, dim=0)  # (seq_len, batch, hidden_size)
        return output, hidden


class RNNNet(nn.Module):
    """Recurrent network model.

    Parameters:
        input_size: int, input size
        hidden_size: int, hidden size
        output_size: int, output size
    
    Inputs:
        x: tensor of shape (Seq Len, Batch, Input size)

    Outputs:
        out: tensor of shape (Seq Len, Batch, Output size)
        rnn_output: tensor of shape (Seq Len, Batch, Hidden size)
    """
    def __init__(self, input_size, hidden_size, output_size, **kwargs):
        super().__init__()

        # Continuous time RNN
        self.rnn = CTRNN(input_size, hidden_size, **kwargs)
        
        # Add an output layer
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        rnn_output, _ = self.rnn(x)
        out = self.fc(rnn_output)
        return out, rnn_output
    
def create_sparse_mask(out_features, in_features, sparsity=0.5):
    mask = torch.rand(out_features, in_features)
    mask = (mask > sparsity).float()
    return nn.Parameter(mask, requires_grad=False)


class MultiRegionRNN(nn.Module):
    def __init__(self, lip_size, pfc_size, output_size=3, dt=None):
        super().__init__()
        self.lip_size = lip_size
        self.pfc_size = pfc_size

        # Regions
        self.lip_l = CTRNN(input_size=2, hidden_size=lip_size, dt=dt)
        self.lip_r = CTRNN(input_size=2, hidden_size=lip_size, dt=dt)
        self.pfc = CTRNN(input_size=1, hidden_size=pfc_size, dt=dt)

        mask_pl = create_sparse_mask(pfc_size, lip_size, sparsity=0.7)
        mask_pr = torch.flip(mask_pl, dims=[1]) 

        # Cross-region couplings 
        self.W_lr = nn.Linear(lip_size, lip_size)
        self.W_lr_mask = create_sparse_mask(lip_size, lip_size, sparsity=0.7)

        self.W_rl = nn.Linear(lip_size, lip_size)
        self.W_rl_mask = create_sparse_mask(lip_size, lip_size, sparsity=0.7)

        self.W_lp = nn.Linear(pfc_size, lip_size)   # p → l
        self.W_lp_mask = create_sparse_mask(lip_size, pfc_size, sparsity=0.7)

        self.W_pl = nn.Linear(lip_size, pfc_size)   # l → p
        self.W_pl_mask = create_sparse_mask(pfc_size, lip_size, sparsity=0.7)

        self.W_rp = nn.Linear(pfc_size, lip_size)   # p → r
        self.W_rp_mask = create_sparse_mask(lip_size, pfc_size, sparsity=0.7)

        self.W_pr = nn.Linear(lip_size, pfc_size)   # r → p
        self.W_pr_mask = create_sparse_mask(pfc_size, lip_size, sparsity=0.7)

        # Output decoder 
        self.fc_out = nn.Linear(pfc_size, output_size)
        self.fc_out_l = nn.Linear(lip_size, output_size)
        self.fc_out_r = nn.Linear(lip_size, output_size)

    def forward(self, input, hidden=None, perturb_specs=None):
        seq_len, batch_size, _ = input.shape  # Extract batch size
        device = input.device
        if hidden is None:
            h_l = self.lip_l.init_hidden(input.shape).to(input.device)
            h_r = self.lip_r.init_hidden(input.shape).to(input.device)
            h_p = self.pfc.init_hidden(input.shape).to(input.device)
        else:
            h_l, h_r, h_p = hidden
        
        outputs_pfc = []
        outputs_lip_l = []
        outputs_lip_r = []
        h_l_seq, h_r_seq, h_p_seq = [], [], []

        for i in range(input.shape[0]):
            input_l =  input[i, :, [0,1]]
            input_r = input[i, :, [0,2]]
            input_pfc = input[i, :, [0]]
            
            h_l = self.lip_l.recurrence(input_l,
                                        h_l,
                                        extra_input=F.linear(h_r, self.W_lr.weight * self.W_lr_mask, self.W_lr.bias) + 
                                                    F.linear(h_p, self.W_lp.weight * self.W_lp_mask, self.W_lp.bias))
            h_r = self.lip_r.recurrence(input_r,
                                        h_r,
                                        extra_input=F.linear(h_l, self.W_rl.weight * self.W_rl_mask, self.W_rl.bias) +
                                                    F.linear(h_p, self.W_rp.weight * self.W_rp_mask, self.W_rp.bias))
                                        
            input_from_l = F.linear(h_l, self.W_pl.weight * self.W_pl_mask, self.W_pl.bias)
            input_from_r = F.linear(h_r, self.W_pr.weight * self.W_pr_mask, self.W_pr.bias)

            h_p = self.pfc.recurrence(input_pfc,
                                    h_p,
                                extra_input=input_from_l + input_from_r)
            
            h_l = perturbation._apply_perturb(h_l, i, perturb_specs, region="lip_l")
            h_r = perturbation._apply_perturb(h_r, i, perturb_specs, region="lip_r")
            h_p = perturbation._apply_perturb(h_p, i, perturb_specs, region="pfc")
            outputs_pfc.append(self.fc_out(h_p))
            outputs_lip_l.append(self.fc_out_l(h_l))
            outputs_lip_r.append(self.fc_out_r(h_r))
            h_l_seq.append(h_l)
            h_r_seq.append(h_r)
            h_p_seq.append(h_p)
        
        output_lip_l = torch.stack(outputs_lip_l, dim=0)
        output_lip_r = torch.stack(outputs_lip_r, dim=0)
        output_pfc = torch.stack(outputs_pfc, dim=0)
        h_l_seq = torch.stack(h_l_seq, dim=0)
        h_r_seq = torch.stack(h_r_seq, dim=0)
        h_p_seq = torch.stack(h_p_seq, dim=0)
        return (output_lip_l, output_lip_r, output_pfc), (h_l_seq, h_r_seq, h_p_seq)
    
class SimpleRNNDecision(nn.Module):
    """
    Standard Elman RNN (tanh).
    forward(x) where x: (Seq, Batch, Input) -> (out, rnn_output)
    out: (Seq, Batch, Output)  logits per step
    rnn_output: (Seq, Batch, Hidden)
    """
    def __init__(self, input_size, hidden_size, output_size=3, **kwargs):
        super().__init__()
        # self.rnn = nn.RNN(
        #     input_size=input_size,
        #     hidden_size=hidden_size,
        #     num_layers=1,
        #     nonlinearity="tanh",
        #     bias=True,
        # )
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=False
        )
        self.fc = nn.Linear(hidden_size, output_size)

        # sensible init
        for name, p in self.rnn.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(p, gain=0.9)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(p, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(p)
        nn.init.xavier_uniform_(self.fc.weight, gain=1.0)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        rnn_output, _ = self.rnn(x)     # (Seq, Batch, Hidden)
        out = self.fc(rnn_output)       # (Seq, Batch, Output) logits
        return out, rnn_output
