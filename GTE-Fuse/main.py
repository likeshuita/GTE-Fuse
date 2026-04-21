import copy
import baselines
import torch
import numpy as np
import pandas as pd
import functions as fn
from torch.utils.data import DataLoader
from tqdm import tqdm
import models
import learner
from models import GTEFuse

use_cuda = True
device = torch.device("cuda:0" if use_cuda and torch.cuda.is_available() else "cpu")
fn.set_seed(seed=2023, flag=True)

model_name = 'GTEFuse'
seq_l = 12
pre_l = 3
print(pre_l)

bs = 512
p_epoch = 200
n_epoch = 1000

law_list = np.array([-1.48, -0.74])
is_train = True
mode = 'completed'
is_pre_train = True


occ, prc, adj, col, dis, cap, time, inf = fn.read_dataset()
print(occ.shape)
print(adj.shape)

adj_dense = torch.Tensor(adj)
adj_dense_cuda = adj_dense.to(device)
adj_sparse = adj_dense.to_sparse_coo().to(device)

train_occupancy, valid_occupancy, test_occupancy = fn.division(
    occ, train_rate=0.6, valid_rate=0.2, test_rate=0.2
)
train_price, valid_price, test_price = fn.division(
    prc, train_rate=0.6, valid_rate=0.2, test_rate=0.2
)

train_dataset = fn.CreateDataset(train_occupancy, train_price, seq_l, pre_l, device, adj_dense)
train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, drop_last=True)

valid_dataset = fn.CreateDataset(valid_occupancy, valid_price, seq_l, pre_l, device, adj_dense)
valid_loader = DataLoader(valid_dataset, batch_size=len(valid_occupancy), shuffle=False)

test_dataset = fn.CreateDataset(test_occupancy, test_price, seq_l, pre_l, device, adj_dense)
test_loader = DataLoader(test_dataset, batch_size=len(test_occupancy), shuffle=False)

model = GTEFuse(a_sparse=adj_sparse).to(device)

optimizer = torch.optim.Adam(model.parameters(), weight_decay=0.00001)
loss_function = torch.nn.MSELoss()

valid_loss = 100

ckpt_path = f'./checkpoints/{model_name}_{pre_l}_bs{bs}_{mode}.pt'

if is_train:
    model.train()

    if is_pre_train:
        if mode == 'simplified':
            model = learner.fast_learning(
                law_list, model, model_name, p_epoch, bs,
                train_occupancy, train_price, seq_l, pre_l, device, adj_dense
            )
        elif mode == 'completed':
            model = learner.physics_informed_meta_learning(
                law_list, model, model_name, p_epoch, bs,
                train_occupancy, train_price, seq_l, pre_l, device, adj_dense
            )
        else:
            print("Mode error, skip the pre-training process.")

    for epoch in tqdm(range(n_epoch), desc='Fine-tuning'):
        for j, data in enumerate(train_loader):
            model.train()
            occupancy, price, label = data

            optimizer.zero_grad()
            predict, _ = model(occupancy, price)

            loss = loss_function(predict, label)
            loss.backward()
            optimizer.step()

        model.eval()
        for j, data in enumerate(valid_loader):
            occupancy, price, label = data
            predict, _ = model(occupancy, price)

            loss = loss_function(predict, label)
            if loss.item() < valid_loss:
                valid_loss = loss.item()
                torch.save(model, ckpt_path)
model = torch.load(ckpt_path, weights_only=False)
model.eval()

predict_list = []
label_list = []

for j, data in enumerate(test_loader):
    occupancy, price, label = data

    with torch.no_grad():
        predict, _ = model(occupancy, price)

        predict_list.append(predict.cpu().numpy())
        label_list.append(label.cpu().numpy())

predict_list = np.vstack(predict_list)
label_list   = np.vstack(label_list)
metrics = fn.metrics(
    test_pre=predict_list[1:, :],
    test_real=label_list[1:, :]
)

print("测试结果:", metrics)
result_df = pd.DataFrame([metrics])
csv_path = f'./results/{model_name}_{pre_l}_bs{bs}_result.csv'
result_df.to_csv(csv_path, encoding='gbk', index=False)
print(f"\n实验完成，结果已保存至：{csv_path}")
print(result_df.to_string(index=False))