import pandas as pd
import math
import numpy as np
import csv
from utils import C_R

RANDOM_SEED = 28
Length = 2
RTT = 0.08
INFER_T = 0.0025

class Environment:
    def __init__(
        self,
        cooked_bw,
        seq_chunk_data,
        start,
        seq_chunks,
        seq_id,
        random_seed=RANDOM_SEED,
    ):
        # np.random.seed(random_seed)

        # self.df = pd.read_hdf(h5_file, 'encoding_data')
        self.SEQ_CHUNKS = seq_chunks
        self.FRAME = []
        self.seq_id = seq_id
        self.video_chunk_counter = 0
        self.cooked_bw = np.asarray(cooked_bw,dtype=float)
        self.seq_chunk_data = seq_chunk_data
        #  start point of the trace
        self.start = start
        self.video_start_shoot = self.start - 2  # 用来计算传输延迟
        self.last_end = 0

        self.F1 = []
        self.lag = []
        self.lag_1 = []  # encode
        self.lag_2 = []  # camera wait
        self.lag_3 = []  # trans (+RTT)
        self.lag_4 = []  # server wait
        self.lag_5 = []  # inferance
        self.bw = []
        self.bw_use = []

    def get_video_chunk(self, qp, s, r, encode_t):
        cfg_id = qp * 25 + s * 5 + r
        video_chunk_size, video_chunk_acc, video_chunk_bit = self.seq_chunk_data[(self.seq_id, self.video_chunk_counter, cfg_id)]
        self.bw_use.append(video_chunk_bit / 1000)

        end = self.start + encode_t
        self.lag_1.append(encode_t)
        self.lag_2.append(self.start - self.video_start_shoot - Length)
        bw = 0
        latency = 0
        v_s = video_chunk_size
        while True:
            if math.ceil(end) == end:
                if end + 1 >= len(self.cooked_bw):
                    real_bw = self.cooked_bw[int(end + 1) % len(self.cooked_bw)]
                else:
                    real_bw = self.cooked_bw[int(end + 1)]
                duration = 1

            else:
                if math.ceil(end) >= len(self.cooked_bw):
                    real_bw = self.cooked_bw[math.ceil(end) % len(self.cooked_bw)]
                else:
                    real_bw = self.cooked_bw[math.ceil(end)]
                duration = math.ceil(end) - end

            if video_chunk_size - real_bw * 1000 * duration >= 0:
                video_chunk_size = video_chunk_size - real_bw * 1000 * duration
                end += duration
            else:
                end += video_chunk_size / (real_bw * 1000)
                video_chunk_size = 0

            if video_chunk_size == 0:
                latency = end + RTT - self.video_start_shoot - Length
                self.lag_3.append(end - encode_t - self.start + RTT)
                bw = v_s / (self.lag_3[-1])
                bw = bw/1000
                self.bw.append(bw)
                self.start = end + RTT
                break

        arrival = end + RTT
        server_wait = max(self.last_end - arrival, 0)
        infer_t = self.FRAME[s] * INFER_T
        self.last_end = arrival + server_wait + infer_t

        latency += server_wait + infer_t
        self.lag.append(latency)
        self.lag_4.append(server_wait)
        self.lag_5.append(infer_t)
        # f = self.df.loc[(self.seq_id, self.video_chunk_counter, qp, s, r), 'Accuracy']
        f = video_chunk_acc
        self.F1.append(f)

        self.video_chunk_counter += 1
        self.video_start_shoot += Length
        end_of_video = False

        if self.start < self.video_start_shoot + Length:
            self.start = self.video_start_shoot + Length

        buffer_size = max(self.start - self.video_start_shoot - Length, 0)

        if self.video_chunk_counter >= self.SEQ_CHUNKS:
            end_of_video = True

        return bw/125, latency, buffer_size, v_s/1000000, f, end_of_video
