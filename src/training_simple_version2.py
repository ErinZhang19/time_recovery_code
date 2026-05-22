import torch
import torch.nn as nn
from torch.nn import init
from torch.nn import functional as F
import torch.optim as optim
import time
import config
import os 

def train_model(net, dataset, n_steps, lr=0.001, output_size=3, alpha=0.3):
    # Use Adam optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(reduction='none')

    running_loss = 0
    running_acc = 0
    start_time = time.time()
    loss_history = []
    # Loop over training batches
    print('Training network...')
    for i in range(n_steps):
        # Generate input and target, convert to pytorch tensor
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).type(torch.float)
        labels = torch.from_numpy(labels.flatten()).type(torch.long)
        mask = torch.from_numpy(mask).float()

        # boiler plate pytorch training:
        optimizer.zero_grad()   # zero the gradient buffers

        # (out_lip_l, out_lip_r, out_pfc), _ = net(inputs)
        logits, _ = net(inputs)   # logits: (S,B,C)    # CHANGED

        # S, B, _ = logits.shape
        # Flatten for loss computation
        mask = mask.view(-1)
        # m_last = torch.zeros_like(mask).view(S, B)
        # m_last[-1] = 1.0
        # mask = m_last.view(-1)

        def masked_loss_fn(output):
            # output: (S,B,C) -> (S*B,C)
            output = output.view(-1, output_size)
            loss = criterion(output, labels)
            return (loss * mask).sum() / mask.sum()

        # Change the output
        # loss_pfc = masked_loss_fn(out_pfc)
        # total_loss = loss_pfc
        total_loss = masked_loss_fn(logits) 

        total_loss.backward()    
        optimizer.step()

        loss_history.append(total_loss.item())
        # just some debug print see what are marked
        if i % 500 == 0:
            # print to debug
            with torch.no_grad():
                S,B,_ = logits.shape
                m = mask.view(S,B)

                # the points being monitered
                print("mask.sum =", m.sum().item())

                # the label of distribution at decison time
                y = labels.view(S,B)
                sel_y = y[m>0]
                print("labels_under_mask:",
                    torch.bincount(sel_y, minlength=3).tolist())

                # current prediction distribution at decision time
                p = logits.view(S,B,-1).softmax(-1)[m>0]
                pred = p.argmax(-1)
                print("pred_under_mask:",
                    torch.bincount(pred, minlength=3).tolist()
                  
                  )
        # Compute the running loss every 100 steps
        running_loss += total_loss.item()
        if i % 100 == 99:
            running_loss /= 100
            print('Step {}, Loss {:0.4f}, Time {:0.1f}s'.format(
                i+1, running_loss, time.time() - start_time))
            running_loss = 0
        
    # plot
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.figure(figsize=(7,4))
    plt.plot(loss_history, label="Train Loss")
    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title("Loss Curve GRU")
    plt.grid(True)
    plt.legend()

    save_path = "loss_curve_GRU.png"
    plt.savefig(save_path)
    print(f"Loss curve saved to {save_path}")
    return net

# def train_model(net, dataset, n_steps, lr=0.002, output_size=3, alpha=0.3):
#     # Use Adam optimizer
#     optimizer = optim.Adam(net.parameters(), lr=lr)
#     criterion_bce = nn.BCEWithLogitsLoss(reduction='none')

#     running_loss = 0
#     running_acc = 0
#     start_time = time.time()
#     device = next(net.parameters()).device
#     # Loop over training batches
#     print('Training network...')
#     for i in range(n_steps):
#         # Generate input and target, convert to pytorch tensor
#         inputs, labels, mask = dataset()
#         inputs = torch.from_numpy(inputs).float().to(device)     # (S,B,In)
#         labels = torch.from_numpy(labels).long().to(device)      # (S,B) in {0,1}
#         mask = torch.from_numpy(mask).float().to(device)         # (S,B)
#         labels = (labels - 1).clamp_(0, 1)  

#         # boiler plate pytorch training:
#         optimizer.zero_grad()   # zero the gradient buffers

#         # (out_lip_l, out_lip_r, out_pfc), _ = net(inputs)
#         logits, _ = net(inputs)   # logits: (S,B,C)    # CHANGED

#         # S, B, _ = logits.shape
#         # Flatten for loss computation
#         mask = mask.view(-1)
#         # m_last = torch.zeros_like(mask).view(S, B)
#         # m_last[-1] = 1.0
#         # mask = m_last.view(-1)

#         # def masked_loss_fn(output):
#         #     # output: (S,B,C) -> (S*B,C)
#         #     output = output.view(-1, output_size)
#         #     loss = criterion(output, labels)
#         #     return (loss * mask).sum() / mask.sum()

#         # # --- CHANGED: 不再分别算 PFC/LIP 的 loss，只对唯一输出口算一次 ---
#         # # loss_pfc = masked_loss_fn(out_pfc)
#         # # total_loss = loss_pfc
#         # total_loss = masked_loss_fn(logits)   # CHANGED
#         S,B,_ = logits.shape
#         m = mask.view(S,B)
#         y = labels.view(S,B)

#         if output_size == 1:
#             # BCE: logits (S,B,1), y in {0,1}
#             if y.dim() == 2: y = y.unsqueeze(-1)         # (S,B,1)
#             m1 = m.unsqueeze(-1)                         # (S,B,1)
#             loss_per = criterion_bce(logits, y.float())  # (S,B,1)
#             total_loss = (loss_per * m1).sum() / m1.sum().clamp_min(1.0)
#         else:
#             # CE: logits (S,B,C), y (S,B) in {0..C-1}
#             out2 = logits.view(S*B, -1)
#             y2 = y.view(S*B).long()
#             m2 = m.view(S*B)
#             loss_per = criterion_ce(out2, y2)            # (S*B,)
#             total_loss = (loss_per * m2).sum() / m2.sum().clamp_min(1.0)

#         total_loss.backward()
#         torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)    
#         optimizer.step()

#         if i % 500 == 0:
#             with torch.no_grad():
#                 S, B, _ = logits.shape
#                 m = mask.view(S, B)

#                 # a) mask 中被监督的点
#                 print("mask.sum =", m.sum().item())

#                 # b) 标签分布（两类）
#                 y = labels.view(S, B)
#                 sel_y = y[m > 0]
#                 print("labels_under_mask:", torch.bincount(sel_y.long(), minlength=2).tolist())

#                 # c) 预测分布（两类），BCE 用 sigmoid>0.5
#                 probs = torch.sigmoid(logits.view(S, B))      # squeeze 最后一维
#                 pred = (probs > 0.5).long()
#                 sel_pred = pred[m > 0]
#                 print("pred_under_mask:", torch.bincount(sel_pred.view(-1), minlength=2).tolist())

#                 # d) 额外数值 sanity check
#                 print("probs_mean/std under mask:", float(probs[m>0].mean()), float(probs[m>0].std()))
                  
#         # Compute the running loss every 100 steps
#         running_loss += total_loss.item()
#         if i % 100 == 99:
#             running_loss /= 100
#             print('Step {}, Loss {:0.4f}, Time {:0.1f}s'.format(
#                 i+1, running_loss, time.time() - start_time))
#             running_loss = 0
#     return net