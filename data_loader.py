# ============================================================
#  src/data_loader.py
#  Loads the NSL-KDD / CICIDS dataset or generates a
#  realistic synthetic dataset if the real file is absent.
# ============================================================

import pandas as pd
import numpy as np
import os

# ── Column names for NSL-KDD dataset ────────────────────────
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level"
]

def load_dataset(filepath: str = None) -> pd.DataFrame:
    """
    Load the cybersecurity dataset.
    Priority:
      1. User-provided filepath
      2. data/KDDTrain+.txt  (NSL-KDD)
      3. data/CICIDS2017.csv
      4. Synthetic dataset (fallback – always works)
    """

    # ── Try real files first ─────────────────────────────────
    search_paths = []
    if filepath:
        search_paths.append(filepath)
    search_paths += [
        "data/KDDTrain+.txt",
        "data/KDDTrain+_20Percent.txt",
        "data/CICIDS2017.csv",
    ]

    for path in search_paths:
        if os.path.exists(path):
            print(f"  Loading real dataset from: {path}")
            if path.endswith(".txt"):
                df = pd.read_csv(path, header=None, names=NSL_KDD_COLUMNS)
                # Map label: normal → 0, anything else → 1
                df["Attack_Label"] = (df["label"].str.strip().str.lower() != "normal").astype(int)
                df.drop(columns=["label", "difficulty_level"], inplace=True)
            else:
                df = pd.read_csv(path)
            print(f"  Loaded {len(df):,} rows from {path}")
            return df

    # ── Fallback: generate synthetic dataset ─────────────────
    print("  Real dataset not found → generating synthetic dataset...")
    return _generate_synthetic_dataset()


def _generate_synthetic_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic synthetic network traffic dataset that
    closely mimics NSL-KDD / CICIDS distributions.
    Attack types: DoS, Probe, R2L, U2R, Normal
    """
    rng = np.random.RandomState(seed)

    attack_types = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    # Realistic class imbalance (Normal is majority)
    weights      = [0.55, 0.22, 0.12, 0.07, 0.04]
    labels_str   = rng.choice(attack_types, size=n_samples, p=weights)
    labels_bin   = (labels_str != "Normal").astype(int)

    def _feature_block(mask, loc_normal, loc_attack, scale):
        arr = np.where(
            mask,
            rng.normal(loc_attack, scale, n_samples),
            rng.normal(loc_normal, scale, n_samples),
        )
        return np.clip(arr, 0, None)

    attack_mask = labels_bin.astype(bool)

    data = {
        # Connection features
        "duration"           : _feature_block(attack_mask, 10,  200,  50),
        "src_bytes"          : _feature_block(attack_mask, 500, 50000, 5000),
        "dst_bytes"          : _feature_block(attack_mask, 300, 1000,  800),
        "land"               : rng.randint(0, 2, n_samples),
        "wrong_fragment"     : _feature_block(attack_mask, 0,  3,    1),
        "urgent"             : _feature_block(attack_mask, 0,  2,    1),

        # Content features
        "hot"                : _feature_block(attack_mask, 1,  10,   3),
        "num_failed_logins"  : _feature_block(attack_mask, 0,  5,    2),
        "logged_in"          : rng.randint(0, 2, n_samples),
        "num_compromised"    : _feature_block(attack_mask, 0,  3,    1),
        "root_shell"         : rng.randint(0, 2, n_samples),
        "su_attempted"       : rng.randint(0, 2, n_samples),
        "num_root"           : _feature_block(attack_mask, 0,  4,    2),
        "num_file_creations" : _feature_block(attack_mask, 0,  3,    1),
        "num_shells"         : rng.randint(0, 2, n_samples),
        "num_access_files"   : _feature_block(attack_mask, 0,  5,    2),
        "is_guest_login"     : rng.randint(0, 2, n_samples),

        # Traffic features
        "count"              : _feature_block(attack_mask, 50, 500,  100),
        "srv_count"          : _feature_block(attack_mask, 30, 300,   80),
        "serror_rate"        : np.clip(_feature_block(attack_mask, 0.05, 0.7, 0.2), 0, 1),
        "rerror_rate"        : np.clip(_feature_block(attack_mask, 0.02, 0.5, 0.2), 0, 1),
        "same_srv_rate"      : np.clip(_feature_block(attack_mask, 0.8, 0.3, 0.2), 0, 1),
        "diff_srv_rate"      : np.clip(_feature_block(attack_mask, 0.1, 0.5, 0.2), 0, 1),
        "dst_host_count"     : _feature_block(attack_mask, 100, 255,  50),
        "dst_host_srv_count" : _feature_block(attack_mask, 80,  200,  60),
        "dst_host_serror_rate": np.clip(_feature_block(attack_mask, 0.05, 0.6, 0.2), 0, 1),
        "packet_size"        : _feature_block(attack_mask, 512, 1500, 300),
        "request_frequency"  : _feature_block(attack_mask, 20,  250,  80),
        "connection_duration": _feature_block(attack_mask, 15,  300,  80),

        # Labels
        "Attack_Type"  : labels_str,
        "Attack_Label" : labels_bin,
    }

    df = pd.DataFrame(data)
    df = df.round(4)

    # Save synthetic data so user can inspect it
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/synthetic_network_traffic.csv", index=False)
    print(f"  Synthetic dataset saved → data/synthetic_network_traffic.csv")
    print(f"  Rows: {len(df):,} | Normal: {(labels_bin==0).sum():,} | Attack: {(labels_bin==1).sum():,}")

    return df
