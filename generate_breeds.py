# make_breeds_splits.py
import os
import json
import glob
import pathlib
import random
import collections
import networkx as nx

INFO_DIR = "imagenet_class_hierarchy/modified"  # 세 파일 위치
IMAGENET_1K_WNIDS = None  # 필요 시 dataset_class_info.json에서 읽음
RNG_SEED = 0

# ---- 1) 계층 로드 ----
with open(f"{INFO_DIR}/class_hierarchy.txt") as f:
    edges = [tuple(line.strip().split()) for line in f if line.strip()]
G = nx.DiGraph()
G.add_edges_from(edges)

# 노드 이름(디버깅/로그용)
name = {}
with open(f"{INFO_DIR}/node_names.txt", encoding="utf-8") as f:
    for line in f:
        wnid, nm = line.strip().split("\t", 1)
        name[wnid] = nm

# ImageNet 1K leaf 목록 (리프만 취급)
with open(f"{INFO_DIR}/dataset_class_info.json") as f:
    cls_info = json.load(f)
IMAGENET_1K_WNIDS = set([it[1] for it in cls_info])  # [(idx, wnid, human_name), ...]

# 편의 함수: 어떤 노드 u의 "후손 중 1K 리프" 집합
def leaves_under(u):
    desc = nx.descendants(G, u)
    leaves = [v for v in desc if G.out_degree(v) == 0 and v in IMAGENET_1K_WNIDS]
    return leaves

# 특정 ancestor 서브트리에서 "depth == level" 인 노드(슈퍼클래스) 뽑기
def nodes_at_level(ancestor, level):
    # BFS로 ancestor 기준 depth 계산
    depths = {ancestor: 0}
    q = collections.deque([ancestor])
    while q:
        x = q.popleft()
        for y in G.successors(x):
            if y not in depths:
                depths[y] = depths[x] + 1
                q.append(y)
    return [n for n, d in depths.items() if d == level]

# 슈퍼클래스 후보에서 "후손 리프가 존재"하는 노드만, 그리고
# 원하는 개수(K)에 맞는 level을 자동 탐색
def find_level_for_K(ancestor, K, min_subclasses=1, max_search_level=12):
    for L in range(1, max_search_level + 1):
        cand = []
        for n in nodes_at_level(ancestor, L):
            Lvs = leaves_under(n)
            if len(Lvs) >= min_subclasses:
                cand.append((n, Lvs))
        if len(cand) == K:
            return L, cand
    return None, None

# 서브클래스 split (rand): 각 슈퍼클래스의 리프를 절반씩 나눔(홀수면 앞이 더 많을 수 있음)
def split_rand(leaves_list, seed=0):
    random.seed(seed)
    src, tgt = [], []
    for Lvs in leaves_list:
        L = list(Lvs)
        random.shuffle(L)
        mid = len(L)//2
        src.append(L[:mid])
        tgt.append(L[mid:])
    return src, tgt

def make_task(desc):
    ancestor, K = desc["ancestor"], desc["K"]
    level, cand = find_level_for_K(ancestor, K, min_subclasses=1)
    if cand is None:
        raise RuntimeError(f"Cannot find a level giving exactly {K} superclasses under {ancestor}")
    supernodes = [c[0] for c in cand]
    leaves = [c[1] for c in cand]
    src, tgt = split_rand(leaves, seed=RNG_SEED)
    return supernodes, src, tgt

# --- 정의: 세 벤치마크 ---
TASKS = {
    "Entity13":     {"ancestor": "n00001740", "K": 13},   # entity
    "Living17":     {"ancestor": "n00004258", "K": 17},   # living thing
    "Nonliving26":  {"ancestor": "n00021939", "K": 26},   # artifact (자주 쓰이는 비생물 쪽 큰 가지)
}




if __name__ == "__main__":
    for name_task, spec in TASKS.items():
        S, SRC, TGT = make_task(spec)
        print(f"\n== {name_task} ==")
        for i, (s, src, tgt) in enumerate(zip(S, SRC, TGT)):
            print(f"[{i:02d}] superclass {s}: {name.get(s, s)} | src:{len(src)} tgt:{len(tgt)}")
        # 필요 시 JSON으로 저장
        # json.dump({"superclasses": S, "src": SRC, "tgt": TGT}, open(f"{name_task}.json","w"))
