import math
import numpy as np

A_DIM = 125
Length = 2

class ExpertDP:
    def get_capacity(self,net_env):
        start = net_env.start
        end = start + Length * net_env.SEQ_CHUNKS
        capacity = 0.0

        for t in range(math.floor(start),math.ceil(end)):
            duration = min(end,t+1)-max(start,t)
            real_bw = net_env.cooked_bw[(t+1)%len(net_env.cooked_bw)]
            if not np.isfinite(real_bw) or real_bw < 0:
                raise ValueError("Invalid throughput sample")
            capacity += real_bw * duration

        return int(capacity*1000)

    def prepare(self,net_env):
        self.seq_id = net_env.SEQ_ID
        self.K = int(net_env.SEQ_CHUNKS)

        if self.K <= 0 or net_env.video_chunk_counter != 0:
            raise ValueError("Invalid initial SEQ state")

        self.capacity = self.get_capacity(net_env)
        self.sizes = []
        self.acc = []
        self.options = []

        for chunk_id in range(self.K):
            sizes = []
            acc = []

            for cfg_id in range(A_DIM):
                video_chunk_size,video_chunk_acc,video_chunk_bit = net_env.seq_chunk_data[
                    (self.seq_id,chunk_id,cfg_id)]

                if not np.isfinite(video_chunk_size) or video_chunk_size < 0 or int(video_chunk_size) != video_chunk_size:
                    raise ValueError(f"Invalid chunk size: {self.seq_id},{chunk_id},{cfg_id}")
                if not 0 <= video_chunk_acc <= 1:
                    raise ValueError(f"Invalid accuracy: {self.seq_id},{chunk_id},{cfg_id}")

                sizes.append(int(video_chunk_size))
                acc.append(float(video_chunk_acc))

            self.sizes.append(sizes)
            self.acc.append(acc)

            # Remove dominated encoding configurations
            options = []
            for cfg_id in sorted(range(A_DIM),key=lambda a:(sizes[a],-acc[a],a)):
                if not options or acc[cfg_id] > acc[options[-1]]:
                    options.append(cfg_id)

            self.options.append(options)

        self.minimum = [0] * (self.K+1)
        self.best_size = [0] * (self.K+1)

        for j in reversed(range(self.K)):
            self.minimum[j] = self.minimum[j+1]+self.sizes[j][self.options[j][0]]
            self.best_size[j] = self.best_size[j+1]+self.sizes[j][self.options[j][-1]]

        if self.capacity < self.minimum[0]:
            raise ValueError(f"SEQ {self.seq_id}: insufficient network capacity")

        self.frontiers = None
        return self.capacity

    def _build(self):
        self.frontiers = [None] * self.K
        suffix = [(0,0.0)]

        for j in reversed(range(self.K)):
            limit = self.capacity-(self.minimum[0]-self.minimum[j])
            candidates = {}

            for cfg_id in self.options[j]:
                video_chunk_size = self.sizes[j][cfg_id]
                video_chunk_acc = self.acc[j][cfg_id]

                for cost,value in suffix:
                    total_size = video_chunk_size+cost

                    if total_size > limit:
                        break

                    total_acc = video_chunk_acc+value

                    if total_size not in candidates or total_acc > candidates[total_size][0]:
                        candidates[total_size] = (total_acc,cfg_id)

            # Remove dominated DP states
            suffix = []
            actions = []

            for total_size in sorted(candidates):
                total_acc,cfg_id = candidates[total_size]

                if not suffix or total_acc > suffix[-1][1]:
                    suffix.append((total_size,total_acc))
                    actions.append(cfg_id)

            costs = np.asarray([size for size,_ in suffix],dtype=np.int64)
            self.frontiers[j] = (costs,actions)

    def solve(self,chunk_id,remaining):
        j = chunk_id

        if not 0 <= j < self.K:
            raise ValueError("Invalid chunk index")

        if remaining > self.capacity-(self.minimum[0]-self.minimum[j]):
            raise ValueError("Invalid remaining capacity")

        if remaining < self.minimum[j]:
            raise ValueError(f"SEQ {self.seq_id}, CHUNK {j}: insufficient remaining capacity")

        if remaining >= self.best_size[j]:
            cfg_id = self.options[j][-1]
        else:
            if self.frontiers is None:
                self._build()

            costs,actions = self.frontiers[j]
            idx = np.searchsorted(costs,remaining,side='right')-1
            cfg_id = actions[idx]

        f = self.acc[j][cfg_id]
        return cfg_id,f

    def solve_seq(self,net_env):
        remaining = self.prepare(net_env)
        cfg_ids = []
        f = []

        for chunk_id in range(self.K):
            cfg_id,video_chunk_acc = self.solve(chunk_id,remaining)
            cfg_ids.append(cfg_id)
            f.append(video_chunk_acc)
            remaining -= self.sizes[chunk_id][cfg_id]

        return np.asarray(cfg_ids,dtype=np.int64),np.asarray(f)

    def feasible(self,chunk_id,remaining):
        return np.array([size+self.minimum[chunk_id+1]<=remaining
                         for size in self.sizes[chunk_id]])
