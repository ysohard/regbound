'''
=================================================
coding:utf-8
@Time:      2025/5/6 10:58
@File:      DBConformer_LOSO.py
@Author:    Ziwei Wang
@Function: Leave-One-Subject-Out (LOSO) scenario
=================================================
'''
import math
import numpy as np
import argparse
import os
import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import torch.utils.data as Data
from utils.network import backbone_net, backbone_net_deep, backbone_net_shallow, backbone_net_ifnet, \
    backbone_net_fbcnet, backbone_net_adfcnn, backbone_net_conformer, backbone_net_fbmsnet, backbone_net_dbconformer
from utils.LogRecord import LogRecord
from utils.dataloader import read_mi_combine_tar
from utils.utils import fix_random_seed, cal_acc_comb
import gc
import warnings
warnings.filterwarnings('ignore')

DATA_ROOT = os.getenv('DBCONFORMER_DATA_ROOT', REPO_ROOT)


DATASET_CONFIGS = {
    'BNCI2014001': ('MI', 9, 22, 2, 1001, 250, 144),
    'BNCI2014002': ('MI', 14, 15, 2, 2561, 512, 100),
    'BNCI2014004': ('MI', 9, 3, 2, 1126, 250, 120),
    'BNCI2015001': ('MI', 12, 13, 2, 2561, 512, 200),
    'BNCI2014001-4': ('MI', 9, 22, 4, 1001, 250, 288),
    'MI1-7': ('MI', 7, 59, 2, 750, 250, 200),
    'MI1': ('MI', 5, 59, 2, 750, 250, 200),
    'Zhou2016': ('MI', 4, 14, 2, 1251, 250, -1),
    'Zhou2016_3': ('MI', 4, 14, 3, 1251, 250, -1),
}


def parse_csv(value):
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_int_csv(value):
    return [int(item.strip()) for item in value.split(',') if item.strip()]


def conformer_feature_dim(time_sample_num, emb_size=40):
    patch_count = math.floor((time_sample_num - 99) / 15) + 1
    return emb_size * patch_count


def ensure_dataset_files(data_name, data_root):
    if data_name in {'MI1', 'MI1-7'}:
        return
    data_dir = os.path.join(data_root, 'data', 'BNCI2014001' if data_name == 'BNCI2014001-4' else data_name)
    x_path = os.path.join(data_dir, 'X.npy')
    y_path = os.path.join(data_dir, 'labels.npy')
    if os.path.exists(x_path) and os.path.exists(y_path):
        return

    os.makedirs(data_dir, exist_ok=True)
    from utils.utils import dataset_to_file

    run_cwd = os.getcwd()
    try:
        os.chdir(data_root)
        print(f'[prepare] {data_name}: creating {x_path} and {y_path} via MOABB')
        dataset_to_file('BNCI2014001' if data_name == 'BNCI2014001-4' else data_name, True)
    finally:
        os.chdir(run_cwd)


def build_args(data_name, backbone, cli_args):
    if data_name not in DATASET_CONFIGS:
        raise ValueError(f'Unsupported dataset: {data_name}')
    paradigm, N, chn, class_num, time_sample_num, sample_rate, trial_num = DATASET_CONFIGS[data_name]
    F1, D, F2 = 4, 2, 8
    weight = 1

    args = argparse.Namespace(trial_num=trial_num,
                              time_sample_num=time_sample_num, sample_rate=sample_rate,
                              N=N, chn=chn, class_num=class_num, paradigm=paradigm, data_name=data_name,
                              F1=F1, D=D, F2=F2, weight=weight)

    args.backbone = backbone
    args.method = args.backbone + '_' + data_name
    args.gate_flag = False
    args.posemb_flag = True
    args.chn_atten_flag = True
    args.branch = 'all'
    args.emb_size = 40
    args.spa_dim = 16
    args.transformer_depth_tem = 2 if data_name in {'BNCI2014001', 'BNCI2014004'} else 6
    args.transformer_depth_chn = 2 if data_name in {'BNCI2014001', 'BNCI2014004'} else 6
    args.patch_size = 128 if data_name in {'BNCI2015001', 'BNCI2014002'} else 125
    args.feature_deep_dim = conformer_feature_dim(time_sample_num, emb_size=40)
    args.nBands = 2 if chn % 2 == 0 or data_name == 'BNCI2015001' else 1
    args.in_chans = 1
    args.embed_dims = 64
    args.dropout_rate = 0.25
    args.align = False
    args.dropoutRate = 0.25
    args.lr = cli_args.lr
    args.batch_size = cli_args.batch_size
    args.max_epoch = cli_args.max_epoch
    args.data_env = 'gpu' if torch.cuda.is_available() and cli_args.gpu_id is not None else 'local'
    args.device = torch.device('cuda' if args.data_env == 'gpu' else 'cpu')
    if args.data_env == 'gpu':
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cli_args.gpu_id)
    args.data_root = os.path.abspath(cli_args.data_root)
    args.local_dir = os.path.join(args.data_root, 'data', str(data_name)) + '/'
    args.result_dir = cli_args.log_dir
    return args


# -------- Zero-shot LOSO helpers (no target-online adaptation) --------
def data_loader_zeroshot(Xs=None, Ys=None, Xt=None, Yt=None, args=None):
    dset_loaders = {}
    train_bs = args.batch_size

    Xs, Ys = torch.from_numpy(Xs).to(torch.float32), torch.from_numpy(Ys.reshape(-1, )).to(torch.long)
    Xt, Yt = torch.from_numpy(Xt).to(torch.float32), torch.from_numpy(Yt.reshape(-1, )).to(torch.long)
    if 'EEGNet' in args.backbone or 'deep' in args.backbone or 'shallow' in args.backbone:
        Xs = Xs.unsqueeze_(3)
        Xs = Xs.permute(0, 3, 1, 2)
        Xt = Xt.unsqueeze_(3)
        Xt = Xt.permute(0, 3, 1, 2)

    if args.data_env != 'local':
        Xs, Ys, Xt, Yt = Xs.to(args.device), Ys.to(args.device), Xt.to(args.device), Yt.to(args.device)

    data_src = Data.TensorDataset(Xs, Ys)
    data_tar = Data.TensorDataset(Xt, Yt)

    dset_loaders["source"] = Data.DataLoader(data_src, batch_size=train_bs, shuffle=True, drop_last=True)
    dset_loaders["target"] = Data.DataLoader(data_tar, batch_size=train_bs, shuffle=True, drop_last=True)
    dset_loaders["Source"] = Data.DataLoader(data_src, batch_size=train_bs * 3, shuffle=False, drop_last=False)
    dset_loaders["Target"] = Data.DataLoader(data_tar, batch_size=train_bs * 3, shuffle=False, drop_last=False)

    return dset_loaders


def train_target(args):
    run_cwd = os.getcwd()
    try:
        if args.data_root:
            os.chdir(args.data_root)
        X_src, y_src, X_tar, y_tar = read_mi_combine_tar(args)
    finally:
        os.chdir(run_cwd)
    args.chn = X_src.shape[1]
    args.time_sample_num = X_src.shape[2]
    if args.backbone == 'Conformer':
        args.feature_deep_dim = conformer_feature_dim(args.time_sample_num, emb_size=40)
    if args.backbone == 'FBCNet':
        args.nBands = 2 if args.chn % 2 == 0 or args.data_name == 'BNCI2015001' else 1
    print('X_src, y_src, X_tar, y_tar:', X_src.shape, y_src.shape, X_tar.shape, y_tar.shape)
    dset_loaders = data_loader_zeroshot(X_src, y_src, X_tar, y_tar, args)
    # network selection
    if args.backbone == 'EEGNet':
        netF, netC = backbone_net(args, return_type='xy')
    elif args.backbone == 'deep':
        netF, netC = backbone_net_deep(args, return_type='xy')
    elif args.backbone == 'shallow':
        netF, netC = backbone_net_shallow(args, return_type='xy')
    elif args.backbone == 'IFNet':
        netF, netC = backbone_net_ifnet(args, return_type='xy')
    elif args.backbone == 'FBCNet':
        netF = backbone_net_fbcnet(args, return_type='xy')
    elif args.backbone == 'ADFCNN':
        netF, netC = backbone_net_adfcnn(args, return_type='xy')
    elif args.backbone == 'Conformer':
        netF = backbone_net_conformer(args, return_type='xy')
    elif args.backbone == 'FBMSNet':
        netF, netC = backbone_net_fbmsnet(args, return_type='xy')
    elif args.backbone == 'DBConformer':
        netF = backbone_net_dbconformer(args)
    if args.backbone == 'FBCNet' or args.backbone == 'Conformer' or args.backbone == 'DBConformer':
        netF = netF.to(args.device)
        base_network = netF
        optimizer_f = optim.Adam(netF.parameters(), lr=args.lr)
    else:
        netF, netC = netF.to(args.device), netC.to(args.device)
        base_network = nn.Sequential(netF, netC)
        optimizer_f = optim.Adam(netF.parameters(), lr=args.lr)
        optimizer_c = optim.Adam(netC.parameters(), lr=args.lr)
    if args.class_num == 2:
        class_weight = torch.tensor([1., args.weight], dtype=torch.float32, device=args.device)  # class imbalance
        criterion = nn.CrossEntropyLoss(weight=class_weight)
    else:
        criterion = nn.CrossEntropyLoss()
    max_iter = args.max_epoch * len(dset_loaders["source"])
    interval_iter = max_iter // args.max_epoch
    args.max_iter = max_iter
    iter_num = 0
    base_network.train()
    while iter_num < max_iter:
        try:
            inputs_source, labels_source = next(iter_source)
        except:
            iter_source = iter(dset_loaders["source"])
            inputs_source, labels_source = next(iter_source)
        if inputs_source.size(0) == 1:
            continue
        iter_num += 1
        if 'ADFCNN' in args.backbone or 'Conformer' in args.backbone or args.backbone == 'DBConformer':
            inputs_source = inputs_source.unsqueeze_(3)
            inputs_source = inputs_source.permute(0, 3, 1, 2)
        features_source, outputs_source = base_network(inputs_source)
        classifier_loss = criterion(outputs_source, labels_source)
        optimizer_f.zero_grad()
        if args.backbone != 'FBCNet' and args.backbone != 'Conformer' and args.backbone != 'DBConformer':
            optimizer_c.zero_grad()
        classifier_loss.backward()
        optimizer_f.step()
        if args.backbone != 'FBCNet' and args.backbone != 'Conformer' and args.backbone != 'DBConformer':
            optimizer_c.step()
        if iter_num % interval_iter == 0 or iter_num == max_iter:
            # Fair zero-shot model selection: do NOT score the target during
            # training (no test-set peeking, no implicit best-epoch selection).
            # Log the source training loss for progress only. The target is
            # evaluated once after training at the fixed final epoch -- a
            # pre-committed operating point, identical for every backbone.
            log_str = 'Task: {}, Iter:{}/{}; Train Loss = {:.4f}'.format(args.task_str, int(iter_num // len(dset_loaders["source"])), int(max_iter // len(dset_loaders["source"])), classifier_loss.item())
            args.log.record(log_str)
    base_network.eval()
    acc_t_te, _ = cal_acc_comb(dset_loaders["Target"], base_network, args=args)  # strict zero-shot, final epoch only
    print('Test Acc = {:.2f}%'.format(acc_t_te))
    print('saving model...')
    if not os.path.exists('./runs/' + str(args.data_name) + '/'):
        os.makedirs('./runs/' + str(args.data_name) + '/')
    if args.align:
        torch.save(base_network.state_dict(),
                   './runs/' + str(args.data_name) + '/' + str(args.backbone) + '_S' + str(args.idt) + '_seed' + str(args.SEED) + '.ckpt')
    else:
        torch.save(base_network.state_dict(),
                   './runs/' + str(args.data_name) + '/' + str(args.backbone) + '_S' + str(args.idt) + '_seed' + str(args.SEED) + '_noEA' + '.ckpt')
    gc.collect()
    if args.data_env != 'local':
        torch.cuda.empty_cache()
    return acc_t_te


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run strict zero-shot LOSO MI baselines.')
    parser.add_argument('legacy_gpu_id', nargs='?', default=None, help='Optional legacy positional CUDA device id.')
    parser.add_argument('--datasets', default='BNCI2014001,BNCI2014002,BNCI2014004,BNCI2015001')
    parser.add_argument('--backbones', default='EEGNet,shallow,deep,FBCNet,Conformer,DBConformer')
    parser.add_argument('--seeds', default='1,2,3,4,5')
    parser.add_argument('--subjects', default=None, help='Optional comma-separated subject ids for smoke tests.')
    parser.add_argument('--max-epoch', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--gpu-id', default=None)
    parser.add_argument('--data-root', default=DATA_ROOT)
    parser.add_argument('--log-dir', default='./logs/')
    parser.add_argument('--no-prepare-data', action='store_true')
    cli_args = parser.parse_args()
    if cli_args.gpu_id is None and cli_args.legacy_gpu_id is not None:
        cli_args.gpu_id = cli_args.legacy_gpu_id

    cpu_num = 8
    torch.set_num_threads(cpu_num)
    data_name_list = parse_csv(cli_args.datasets)
    backbone_list = parse_csv(cli_args.backbones)
    seed_list = parse_int_csv(cli_args.seeds)
    subject_list = parse_int_csv(cli_args.subjects) if cli_args.subjects else None
    dct = pd.DataFrame(columns=['dataset', 'avg', 'std', 's0', 's1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 's12', 's13'])
    skip_data_names = {'MI1', 'MI1-7'}
    summary_rows = []

    for data_name in data_name_list:
        if data_name in skip_data_names:
            print(f'[skip] {data_name} is unavailable for moabb download now, skip for now.')
            continue
        if not cli_args.no_prepare_data:
            ensure_dataset_files(data_name, os.path.abspath(cli_args.data_root))

        for backbone in backbone_list:
            args = build_args(data_name, backbone, cli_args)
            total_acc = []
            run_subjects = subject_list if subject_list is not None else list(range(args.N))
            for s in seed_list:
                args.SEED = s
                fix_random_seed(args.SEED)
                torch.backends.cudnn.deterministic = True
                args.data = data_name
                print(args.data)
                print(args.method)
                print(args.SEED)
                print(args)
                my_log = LogRecord(args)
                my_log.log_init()
                my_log.record('=' * 50 + '\n' + os.path.basename(__file__) + '\n' + '=' * 50)
                sub_acc_all = np.full(args.N, np.nan)
                for idt in run_subjects:
                    args.idt = idt
                    source_str = 'Except_S' + str(idt)
                    target_str = 'S' + str(idt)
                    args.task_str = source_str + '_2_' + target_str
                    info_str = '\n========================== Transfer to ' + target_str + ' =========================='
                    print(info_str)
                    my_log.record(info_str)
                    args.log = my_log
                    sub_acc_all[idt] = train_target(args)
                print('Sub acc: ', np.round(sub_acc_all, 3))
                print('Avg acc: ', np.round(np.nanmean(sub_acc_all), 3))
                total_acc.append(sub_acc_all)
                acc_sub_str = str(np.round(sub_acc_all, 3).tolist())
                acc_mean_str = str(np.round(np.nanmean(sub_acc_all), 3).tolist())
                args.log.record("\n==========================================")
                args.log.record(acc_sub_str)
                args.log.record(acc_mean_str)
            args.log.record('\n' + '#' * 20 + 'final results' + '#' * 20)
            print(str(total_acc))
            args.log.record(str(total_acc))
            subject_mean = np.round(np.nanmean(total_acc, axis=0), 5)
            seed_means = np.nanmean(total_acc, axis=1)
            total_mean = np.round(np.nanmean(seed_means), 5)
            total_std = np.round(np.nanstd(seed_means), 5)
            print(subject_mean)
            print(args.method)
            print(total_mean)
            print(total_std)
            args.log.record(str(subject_mean))
            args.log.record(str(total_mean))
            args.log.record(str(total_std))

            row = {'dataset': data_name, 'backbone': backbone, 'avg': total_mean, 'std': total_std}
            for idx, value in enumerate(subject_mean):
                row[f's{idx}'] = value
            summary_rows.append(row)
            os.makedirs('results', exist_ok=True)
            pd.DataFrame(summary_rows).to_csv('results/loso_zeroshot_summary.csv', index=False)
