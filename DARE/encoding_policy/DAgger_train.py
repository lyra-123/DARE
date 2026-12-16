import os
import torch.nn as nn
import numpy as np
import torch
import torch.optim as optim
from replay_memory import ReplayMemory
from utils import load_one_trace, get_seq_chunks_list_by_h5, load_trace, load_h5_file, get_chunk_data_map, get_sorted_config_list, load_deg_h5_as_chunk_map
import env
import pandas as pd
import logging
from network import ImitationNet
from Expert import ExpertDP

RANDOM_SEED = 28
LEARNING_RATE = 1e-3
S_INFO = 4
D_INFO = 128
C = 64
S_LEN = 8
A_DIM = 125

USE_CUDA = torch.cuda.is_available()
dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
dlongtype = torch.cuda.LongTensor if torch.cuda.is_available() else torch.LongTensor

SUMMARY_DIR = 'Results/'
LOG_FILE = 'Results/log'

ALL_BW, ALL_NAME = load_trace('/home/dell/lyra/CASVA/train_trace/')
# ALL_BW, ALL_NAME = load_one_trace('/home/dell/lyra/CASVA/test_trace/4G/',0)

h5_files = ['/home/dell/lyra/ILCAS/h5_file/sample_cpa/desc/DETRAC_desc.h5',
            '/home/dell/lyra/ILCAS/h5_file/sample_cpa/desc/DSEC_desc.h5',
            '/home/dell/lyra/ILCAS/h5_file/sample_cpa/desc/LMOT_desc.h5',
            '/home/dell/lyra/ILCAS/h5_file/sample_cpa/desc/D²-City_desc.h5']

encoding_files = ['/home/dell/lyra/ILCAS/coding_time/sample-cpa/coding_time_DETRAC.csv',
                  '/home/dell/lyra/ILCAS/coding_time/sample-cpa/coding_time_DSEC.csv',
                  '/home/dell/lyra/ILCAS/coding_time/sample-cpa/coding_time_LMOT.csv',
                  '/home/dell/lyra/ILCAS/coding_time/sample-cpa/coding_time_D²-City.csv']

deg_files = ['/home/dell/lyra/Can/deg_feats/DETRAC_layer1.h5',
             '/home/dell/lyra/Can/deg_feats/DSEC_layer1.h5',
             '/home/dell/lyra/Can/deg_feats/LMOT_layer1.h5',
             '/home/dell/lyra/Can/deg_feats/D²-City_layer1.h5']

CLUSTER_FILE='../decision_tree/results/labels_to_cluster/2/session_cluster_labels.csv'

FRAMES = {
    0: [12, 16, 25, 37, 50],
    1: [10, 13, 20, 30, 40]
}

CLUSTER_ID = 0
OUTPUT_DIR = "Results/IL"
NAME = f"IL_{CLUSTER_ID}"

def train_IL():
    if not os.path.exists(LOG_FILE):
        os.makedirs(LOG_FILE)
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    logging.basicConfig(filename=LOG_FILE + f'/log_central_{NAME}', filemode='w', level=logging.INFO)

    with open(LOG_FILE + f'/log_test_{NAME}', 'w') as test_log_file:
        torch.manual_seed(RANDOM_SEED)
        model_IL = ImitationNet(C=C, k=S_LEN).type(dtype)
        model_IL.eval()
        optimizer_IL = optim.Adam(model_IL.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

        epoch = 0
        batch_size = 32
        criterion = nn.CrossEntropyLoss()

        SEQ_TOTAL = 0
        dataset_map = [10, 15, 21]
        merged_data_map_train = {}
        merged_data_map_val = {}
        merged_deg_map_train = {}
        merged_deg_map_val = {}
        seq_train_start = 0
        seq_val_start = 0
        val_all_chunks = []
        train_all_chunks = []
        train_config_list = []
        val_config_list = []
        cluster_labels=pd.read_csv(CLUSTER_FILE)
        cluster_seq_ids={}

        for idx, h5_path in enumerate(h5_files):
            dataset_name = os.path.basename(h5_path).replace('_desc.h5', '')
            try:
                seq_chunks_list = get_seq_chunks_list_by_h5(h5_path)

                if dataset_name == 'DETRAC':
                    sum_seq = 14
                    train_num = 10
                    max_seq = 14
                elif dataset_name == 'DSEC':
                    sum_seq = 8
                    train_num = 5
                    max_seq = 8
                elif dataset_name == 'LMOT':
                    sum_seq = 9
                    train_num = 6
                    max_seq = 9
                else:
                    sum_seq = 55
                    train_num = 40
                    max_seq = 106

                SEQ_TOTAL += train_num
                start_idx = max_seq - sum_seq
                dataset_labels=cluster_labels[cluster_labels['dataset']==dataset_name]
                for row in dataset_labels.itertuples():
                    seq=int(row.seq)
                    cluster_id=int(row.cluster_id)
                    if start_idx<=seq<start_idx+train_num:
                        seq_id=seq-start_idx+seq_train_start
                        cluster_seq_ids.setdefault(cluster_id,[]).append(seq_id)

                val_chunks = seq_chunks_list[start_idx + train_num:max_seq]
                train_chunks = seq_chunks_list[start_idx:start_idx + train_num]
                val_all_chunks.extend(val_chunks)
                train_all_chunks.extend(train_chunks)

                all_config_list = get_sorted_config_list(h5_path, seq_min=start_idx, seq_max=max_seq - 1)
                train_config_list.extend(all_config_list[:train_num])
                val_config_list.extend(all_config_list[train_num:])

                tmp_df = load_h5_file(h5_path, seq_min=start_idx, seq_max=max_seq - 1)

                data_map = get_chunk_data_map(tmp_df, seq_min=start_idx, seq_max=start_idx + train_num - 1, seq_start=seq_train_start)
                merged_data_map_train.update(data_map)
                print(f"train_{dataset_name}: chunks num {train_all_chunks}")
                print(f"train_{dataset_name}: seq范围 [{seq_train_start}, {seq_train_start + train_num - 1}]，共 {len(data_map)} 条。")

                data_map = get_chunk_data_map(tmp_df, seq_min=start_idx + train_num, seq_max=max_seq - 1, seq_start=seq_val_start)
                merged_data_map_val.update(data_map)
                print(f"val_{dataset_name}: chunks num {val_all_chunks}")
                print(f"val_{dataset_name}: seq范围 [{seq_val_start}, {seq_val_start + (max_seq - train_num - 1)}]，共 {len(data_map)} 条。")

                deg_h5_path = deg_files[idx]
                deg_train, deg_val, _, _ = load_deg_h5_as_chunk_map(deg_h5_path, seq_train_start=seq_train_start, seq_val_start=seq_val_start, train_num=train_num)
                merged_deg_map_train.update(deg_train)
                merged_deg_map_val.update(deg_val)

                seq_train_start += train_num
                seq_val_start += (max_seq - train_num)

            except Exception as e:
                print(f"读取 {dataset_name} 时出错: {e}")
                raise

        all_datasets_times = []
        for file in encoding_files:
            df = pd.read_csv(file)
            time_values = df.iloc[:, 3].tolist()
            if len(time_values) != A_DIM:
                raise ValueError(f"{file}: expected {A_DIM} encoding configurations, got {len(time_values)}")
            all_datasets_times.append(time_values)

        memory = ReplayMemory(70)
        expert = ExpertDP()
        rng = np.random.default_rng(RANDOM_SEED)

        while True:
            model_IL.eval()
            trace_idx = rng.integers(len(ALL_BW))
            net_env = env.Environment(ALL_BW[trace_idx],merged_data_map_train)

            state = torch.zeros((S_INFO,S_LEN))
            p1_state = torch.zeros((C,S_LEN+1))
            diff_state = torch.zeros((C,S_LEN+1))

            for seq_id in cluster_seq_ids[CLUSTER_ID]:
                current_video_id=int(np.searchsorted(dataset_map,seq_id,side='right'))
                # if current_video_id < 3 and seq_id == dataset_map[current_video_id]:
                #     current_video_id += 1

                if current_video_id == 0 or current_video_id == 3:
                    net_env.FRAME = FRAMES[0]
                else:
                    net_env.FRAME = FRAMES[1]

                video_encoding_time = all_datasets_times[current_video_id]
                net_env.SEQ_CHUNKS = train_all_chunks[seq_id]
                net_env.SEQ_ID = seq_id
                net_env.video_chunk_counter = 0
                seq_config = train_config_list[seq_id]

                states = []
                p1_states = []
                diff_states = []
                exp_actions = []
                seq_ids = []
                chunk_ids = []

                end_of_video = False

                while not end_of_video:
                    states.append(state.unsqueeze(0))

                    deg_feat = merged_deg_map_train[(net_env.SEQ_ID, net_env.video_chunk_counter)]
                    assert deg_feat.shape[0] == D_INFO

                    p1_feat = deg_feat[:C]
                    diff_feat = deg_feat[C:]

                    p1_state = np.roll(p1_state, -1, axis=1)
                    p1_state[:, -1] = p1_feat
                    p1_state = torch.from_numpy(p1_state)

                    diff_state = np.roll(diff_state, -1, axis=1)
                    diff_state[:, -1] = diff_feat
                    diff_state = torch.from_numpy(diff_state)

                    p1_states.append(p1_state.unsqueeze(0))
                    diff_states.append(diff_state.unsqueeze(0))

                    with torch.no_grad():
                        qp_logits, s_logits, r_logits = model_IL(state.unsqueeze(0).type(dtype), p1_state.unsqueeze(0).type(dtype), diff_state.unsqueeze(0).type(dtype))

                        qp_prob = torch.softmax(qp_logits, dim=-1)
                        s_prob = torch.softmax(s_logits, dim=-1)
                        r_prob = torch.softmax(r_logits, dim=-1)

                        qp = int(qp_prob.multinomial(num_samples=1).item())
                        s = int(s_prob.multinomial(num_samples=1).item())
                        r = int(r_prob.multinomial(num_samples=1).item())

                    knob = qp * 25 + s * 5 + r

                    expert_action, _ = expert.solve(net_env, seq_config[net_env.video_chunk_counter], video_encoding_time)

                    exp_actions.append(torch.tensor([expert_action]))
                    seq_ids.append(torch.tensor([net_env.SEQ_ID]))
                    chunk_ids.append(torch.tensor([net_env.video_chunk_counter]))

                    encot_t = video_encoding_time[knob]
                    bw, latency, _, size, f1, end_of_video = net_env.get_video_chunk(qp, s, r, encot_t)

                    state = np.roll(state, -1, axis=1)
                    state[0, -1] = bw
                    state[1, -1] = qp
                    state[2, -1] = s
                    state[3, -1] = r
                    state = torch.from_numpy(state)

                video = {
                    'states': torch.cat(states, dim=0),
                    'p1_states': torch.cat(p1_states, dim=0),
                    'diff_states': torch.cat(diff_states, dim=0),
                    'exp_actions': torch.cat(exp_actions, dim=0),
                    'seq_ids': torch.cat(seq_ids, dim=0),
                    'chunk_ids': torch.cat(chunk_ids, dim=0)
                }

                memory.push_video(video)

            model_IL.train()
            optimizer_IL.zero_grad()

            videos = memory.memory
            total_chunks = sum(video['exp_actions'].size(0) for video in videos)
            if total_chunks == 0:
                raise ValueError("No training chunks available")

            total_loss = 0.0

            for video in videos:
                num_chunks = video['exp_actions'].size(0)
                for i in range(0,num_chunks,batch_size):
                    states = video['states'][i:i+batch_size].type(dtype)
                    p1_states = video['p1_states'][i:i+batch_size].type(dtype)
                    diff_states = video['diff_states'][i:i+batch_size].type(dtype)
                    exp_actions = video['exp_actions'][i:i+batch_size].long().to(states.device)

                    exp_qp = exp_actions // 25
                    remainder = exp_actions % 25
                    exp_s = remainder // 5
                    exp_r = remainder % 5

                    qp_logits,s_logits,r_logits = model_IL(states,p1_states,diff_states)

                    loss_qp = criterion(qp_logits,exp_qp)
                    loss_s = criterion(s_logits,exp_s)
                    loss_r = criterion(r_logits,exp_r)
                    loss = (loss_qp+loss_s+loss_r)/3

                    loss = loss*exp_actions.size(0)/total_chunks
                    loss.backward()
                    total_loss += loss.item()

            optimizer_IL.step()
            epoch += 1
            memory.clear()

            print(f"Epoch: {epoch}, Loss: {total_loss:.6f}")
            logging.info(f"Epoch: {epoch}, Loss: {total_loss:.6f}")

            if epoch % 10 == 0:
                model_path = f'{OUTPUT_DIR}/{NAME}_{epoch}.pth'
                torch.save(model_IL.state_dict(), model_path)

            if epoch >= 200:
                model_path = f'{OUTPUT_DIR}/{CLUSTER_ID}.model'
                torch.save(model_IL.state_dict(),model_path)
                break

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    train_IL()
