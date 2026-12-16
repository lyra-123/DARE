import os
import pickle
import numpy as np

class DecisionTreeApplier:
    def __init__(self,tree_path):
        if not os.path.exists(tree_path):
            raise FileNotFoundError(f"Decision tree model not found: {tree_path}")
        with open(tree_path,"rb") as f:
            model=pickle.load(f)
        self.tree=model["tree"]
        self.feature_dim=model["feature_dim"]
        self.n_clusters=model["n_clusters"]

    def predict(self,feature):
        feature=np.asarray(feature,dtype=np.float32).reshape(-1)
        if len(feature)!=self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {len(feature)}")
        node=self.tree
        while not node["is_leaf"]:
            if feature[node["feature_id"]]<node["threshold"]:
                node=node["left"]
            else:
                node=node["right"]
        model_id=node["cluster_id"]
        return int(model_id)

def load_tree(tree_path):
    return DecisionTreeApplier(tree_path)

if __name__=="__main__":
    TREE_PATH="results/labels_to_cluster/2/tree_model.pkl"
    example_feature=np.random.uniform(-1,1,128)
    tree=DecisionTreeApplier(TREE_PATH)
    model_id=tree.predict(example_feature)
    print(model_id)
