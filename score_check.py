import importlib.util
import numpy as np
from sklearn.neighbors import NearestNeighbors

spec = importlib.util.spec_from_file_location('kk1mod', 'kk1.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

X = module.X
user_selected_indices = [0, 1, 2]
liked_set = set(user_selected_indices)
user_vector = np.mean(X[user_selected_indices], axis=0).reshape(1, -1)

nn = NearestNeighbors(n_neighbors=min(80, len(X)), metric='cosine').fit(X)
distances, indices = nn.kneighbors(user_vector, n_neighbors=min(80, len(X)))

similarity_map = {}
for candidate_idx, dist in zip(indices[0], distances[0]):
    candidate_idx = int(candidate_idx)
    sim = max(0.0, 1.0 - float(dist))
    similarity_map[candidate_idx] = max(similarity_map.get(candidate_idx, 0.0), sim)

recs = []
for idx in range(len(X)):
    if idx in liked_set:
        continue
    if idx not in similarity_map:
        continue
    score = 0.7 * similarity_map[idx] + 0.3 * 0.5
    recs.append((idx, score))

recs = sorted(recs, key=lambda item: item[1], reverse=True)[:20]
scores = [s * 100 for _, s in recs]
print('average', round(sum(scores) / len(scores), 2))
print('min', round(min(scores), 2), 'max', round(max(scores), 2))
print('median', round(sorted(scores)[len(scores) // 2], 2))
print('top10', [round(x, 2) for x in scores[:10]])
