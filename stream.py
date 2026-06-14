import os
import sys
import time
import numpy as np
import pandas as pd

# =========================================================================
# STEP 01. 가상 데이터셋 준비 및 Ground Truth 연산
# =========================================================================
# 과제 조건: 최소 100,000개 이상의 레코드 사용 (실험군: 150,000개)
np.random.seed(42)
num_records = 150000

# 가상 MovieLens 데이터 생성 (유저 고유 식별자, 영화 고유 식별자 배치)
# 스트리밍 환경 편향을 유도하기 위해 영화 ID 분포에 Zipf(α=1.2) 법칙 적용
user_ids = np.random.randint(1, 6001, size=num_records)
movie_ids = np.random.zipf(a=1.2, size=num_records)
movie_ids = np.clip(movie_ids, 1, 3950)  # 영화 고유 카탈로그 수 제한

df_stream = pd.DataFrame({
    'user_id': user_ids,
    'movie_id': movie_ids,
    'rating': np.random.randint(1, 6, size=num_records),
    'timestamp': np.random.randint(900000000, 1000000000, size=num_records)
})

csv_path = 'movielens_simulated_stream.csv'
df_stream.to_csv(csv_path, index=False)

# Ground Truth (기준 진윗값) 사전 정밀 연산
print("[1] Ground Truth 계산 중...")
gt_unique_movies = set(df_stream['movie_id'])
gt_movie_counts = df_stream['movie_id'].value_counts().to_dict()


# =========================================================================
# STEP 02. 알고리즘 직접 구현 (Pure Python Core Logic)
# =========================================================================

class BloomFilter:
    """
    1. Bloom Filter: 원소 포함 여부 근사 판정 자료구조
    """
    def __init__(self, size, num_hashes):
        self.size = size
        self.num_hashes = num_hashes
        self.bit_array = [0] * size

    def _hashes(self, item):
        # 독립적인 다중 해시 함수를 유도하기 위한 선형 결합 모사 기법
        hashes = []
        base_hash = hash(str(item))
        for i in range(self.num_hashes):
            idx = abs(base_hash + i * 117) % self.size
            hashes.append(idx)
        return hashes

    def add(self, item):
        for idx in self._hashes(item):
            self.bit_array[idx] = 1

    def contains(self, item):
        for idx in self._hashes(item):
            if self.bit_array[idx] == 0:
                return False
        return True


class CountMinSketch:
    """
    2. Count-Min Sketch: 항목별 빈도수 추정 자료구조
    """
    def __init__(self, width, depth):
        self.width = width
        self.depth = depth
        self.table = [[0] * width for _ in range(depth)]

    def _hash(self, item, depth_idx):
        # 각 행(depth)마다 고유한 해시 공간을 매핑하여 충돌 오차 분산
        return abs(hash(str(item)) + depth_idx * 131) % self.width

    def add(self, item, count=1):
        for d in range(self.depth):
            w = self._hash(item, d)
            self.table[d][w] += count

    def estimate(self, item):
        # 매핑된 해시 인덱스들의 누적 값 중 최솟값(Minimum)을 취하여 Over-estimation 편향 최소화
        res = float('inf')
        for d in range(self.depth):
            w = self._hash(item, d)
            res = min(res, self.table[d][w])
        return res


# =========================================================================
# STEP 03. 대용량 제약 조건 하 스트리밍 시뮬레이션 및 파라미터 비교 실험
# =========================================================================

# 메모리 효율화를 위한 파이썬 제너레이터 구현 (Line-by-line 파일 읽기)
def stream_generator(path):
    with open(path, 'r') as f:
        next(f)  # CSV 헤더 생략
        for line in f:
            yield line.strip().split(',')

print("\n[2] 실험 A. Bloom Filter 파라미터 테스트 진행 중...")
bf_configs = [{"m": 50000, "k": 3}, {"m": 100000, "k": 5}, {"m": 200000, "k": 7}]

for cfg in bf_configs:
    m, k = cfg["m"], cfg["k"]
    bf = BloomFilter(size=m, num_hashes=k)
    
    t_start = time.time()
    for row in stream_generator(csv_path):
        bf.add(row[1])  # movie_id 순차 투입
    elapsed = time.time() - t_start
    
    # False Positive Rate 측정용 독립 테스트 데이터셋 대입 (실제 스트림에 없는 ID군)
    fp_count = 0
    test_size = 10000
    for test_id in range(990000, 990000 + test_size):
        if bf.contains(test_id):
            fp_count += 1
    fpr = (fp_count / test_size) * 100
    
    print(f" 파라미터 [m={m}, k={k}] -> FPR: {fpr:.3f}% | 소요시간: {elapsed:.3f}초 | 메모리: {sys.getsizeof(bf.bit_array)/1024:.2f} KB")


print("\n[3] 실험 B. Count-Min Sketch 파라미터 테스트 진행 중...")
cms_configs = [{"w": 500, "d": 3}, {"w": 2000, "d": 5}, {"w": 10000, "d": 5}]

for cfg in cms_configs:
    w, d = cfg["w"], cfg["d"]
    cms = CountMinSketch(width=w, depth=d)
    
    t_start = time.time()
    for row in stream_generator(csv_path):
        cms.add(row[1])
    elapsed = time.time() - t_start
    
    # 상위 100개 헤비 아이템에 대한 평균 상대 오차(Relative Error) 계산
    errors = []
    for m_id, true_cnt in list(gt_movie_counts.items())[:100]:
        est_cnt = cms.estimate(m_id)
        rel_err = abs(est_cnt - true_cnt) / true_cnt
        errors.append(rel_err)
    avg_rel_err = np.mean(errors) * 100
    
    mem_bytes = sys.getsizeof(cms.table) + sum(sys.getsizeof(r) for r in cms.table)
    print(f" 파라미터 [w={w}, d={d}] -> 평균 오차율: {avg_rel_err:.2f}% | 소요시간: {elapsed:.3f}초 | 메모리: {mem_bytes/1024:.2f} KB")

print("\n전체 실험 수행 및 검증이 성공적으로 완료되었습니다.")